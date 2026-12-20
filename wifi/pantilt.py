"""Bounded pan/tilt commands on a fixed-rate control thread.

Tracking gains produce pulse-width speed (us/s), not position per camera frame.
Positions are commanded PWM positions, not measured shaft positions.

Pi setup: dtoverlay=pwm-2chan,pin=12,func=4,pin2=19,func2=2;
install rpi-hardware-pwm. Use a separate servo supply with a shared Pi ground.
"""

from dataclasses import dataclass
from collections import deque
from statistics import median
import math
import threading
import time

# MG996R continuous-rotation pan: pulse offset controls speed, not angle.
PAN_SERVO_MODEL = "MG996R"
PAN_OUTPUT_ENABLED = True
PAN_CONTINUOUS = True
PAN_NEUTRAL_US = 1500.  # Reference for directional pulse widths.
PAN_MAX_OFFSET_US = 200.  # Manual calibration range.
PAN_TRACKING_MAX_OFFSET_US = 120.  # Confirmed working in both directions on this servo.
PAN_PULSE_MIN_US, PAN_PULSE_MAX_US = 1000., 2000.
PAN_MAX_RUN_S = .8  # Cumulative motion-command budget until explicitly rearmed.
PAN_MIN_OFFSET_US = 120.  # Smaller offsets failed the physical bidirectional test.
PAN_TRACK_PULSE_MIN_S = .02
PAN_TRACK_PULSE_MAX_S = .12
PAN_TRACK_SETTLE_S = .12
PAN_MANUAL_MAX_S = .50
PAN_BURST_S = .25
PAN_PAUSE_S = .10
PAN_SPEED_US_S = 300.
PAN_ACCELERATION_US_S2 = 600.

PWM_CHIP = 0
PAN_CH, TILT_CH = 0, 3
PERIOD_US = 20000
CENTER_US = 1500
PAN_CENTER_US, TILT_CENTER_US = 1300, 1400
PAN_MIN, PAN_MAX = PAN_CENTER_US - 250, PAN_CENTER_US + 250
TILT_MIN, TILT_MAX = 1200, 2200 # MAX: 2400


def _clamp(value, low, high):
    return max(low, min(high, value))


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Servo values must be finite")
    return value


@dataclass
class _Axis:
    position: float
    speed_limit: float
    acceleration: float
    velocity: float = 0.0

    def advance(self, desired, dt, low, high, goal=None):
        """Limit speed, acceleration, and remaining stopping distance."""
        low, high = float(low), float(high)
        goal = None if goal is None else _clamp(goal, low, high)
        stop_low, stop_high = low, high
        if goal is not None:
            if goal >= self.position:
                stop_high = goal
            else:
                stop_low = goal
        # Reserve both this tick's travel and v^2/(2a) for braking.
        def safe_speed(distance):
            a_dt = self.acceleration * dt
            return max(0., math.sqrt(a_dt * a_dt + 2 * self.acceleration * max(0., distance)) - a_dt)
        desired = _clamp(desired, -min(self.speed_limit, safe_speed(self.position - stop_low)),
                         min(self.speed_limit, safe_speed(stop_high - self.position)))
        change = self.acceleration * dt
        velocity = self.velocity + _clamp(desired - self.velocity, -change, change)
        position = self.position + velocity * dt
        if goal is not None and (goal - self.position) * (goal - position) <= 0:
            position, velocity = goal, 0.
        if position <= low:
            position, velocity = low, max(0., velocity)
        elif position >= high:
            position, velocity = high, min(0., velocity)
        self.position, self.velocity = position, velocity


class PanTilt:
    def __init__(self, kp_pan=450., kp_tilt=400., kd_pan=80., kd_tilt=70.,
                 deadband=.15, max_step=None, pan_sign=1, tilt_sign=-1,
                 smooth=None, rate_hz=50, derivative_tau=.12, error_tau=.08,
                 pan_speed=PAN_SPEED_US_S, tilt_speed=200., pan_acceleration=PAN_ACCELERATION_US_S2,
                 tilt_acceleration=500., target_timeout=.35, search_timeout=.5,
                 *, pan_enabled=PAN_OUTPUT_ENABLED, pan_continuous=PAN_CONTINUOUS, pan_pulse_tracking=False, tilt_deadband=None, tilt_median_samples=1, tilt_up_gain=1., pwm_factory=None, clock=time.monotonic, start_thread=True):
        # max_step/smooth are accepted for older callers; speed/acceleration
        # limits now replace their frame-dependent behavior.
        values = [rate_hz, pan_speed, tilt_speed, pan_acceleration, tilt_acceleration,
                  target_timeout, search_timeout]
        if any(_finite(value) <= 0 for value in values):
            raise ValueError("Rates, motion limits, and timeouts must be positive")
        if not 0 <= _finite(deadband) < 1 or pan_sign not in (-1, 1) or tilt_sign not in (-1, 1):
            raise ValueError("Invalid deadband or servo direction")
        if any(_finite(value) < 0 for value in (kp_pan, kp_tilt, kd_pan, kd_tilt, derivative_tau, error_tau)):
            raise ValueError("Gains and filter time constants must be nonnegative")
        self.tilt_up_gain=_finite(tilt_up_gain)
        if self.tilt_up_gain<=0:
            raise ValueError("Upward tilt gain must be positive")
        self.pan_enabled=bool(pan_enabled)
        self.pan_continuous=bool(pan_continuous)
        self.pan_pulse_tracking=bool(pan_pulse_tracking)
        self._pan_tracking_pulse_until=None
        self._pan_tracking_settle_until=float('-inf')
        self._pan_tracking_observe_after=float('-inf')
        self.pan_neutral_us=PAN_NEUTRAL_US
        self._pan_limit_reported=False
        self._pan_offset=0.
        self._pan_run_s=0.
        self._pan_burst_s=0.
        self._pan_pause_until=float('-inf')
        self._pan_manual_until=None
        self._pan_manual_offset=0.
        self._pan_account_time=clock()
        self.kp_pan, self.kp_tilt = kp_pan, kp_tilt
        self.kd_pan, self.kd_tilt = kd_pan, kd_tilt
        self.pan_sign, self.tilt_sign = pan_sign, tilt_sign
        if tilt_median_samples not in (1,3,5):
            raise ValueError("Tilt median window must be 1, 3, or 5 samples")
        self._tilt_errors=deque(maxlen=tilt_median_samples)
        self.deadband, self.release_deadband = deadband, min(1., deadband + .08)
        self.tilt_deadband=deadband if tilt_deadband is None else _finite(tilt_deadband)
        if not 0<=self.tilt_deadband<1:
            raise ValueError("Invalid tilt deadband")
        self.tilt_release_deadband=min(1.,self.tilt_deadband+(.08 if tilt_deadband is None else .04))
        self.derivative_tau, self.error_tau = derivative_tau, error_tau
        self.target_timeout, self.search_timeout = target_timeout, search_timeout
        self._clock, self._dt = clock, 1. / rate_hz
        self._pan_axis = _Axis(_clamp(PAN_CENTER_US, PAN_MIN, PAN_MAX), pan_speed, pan_acceleration)
        self._tilt_axis = _Axis(_clamp(TILT_CENTER_US, TILT_MIN, TILT_MAX), tilt_speed, tilt_acceleration)
        self.pan_us, self.tilt_us = (self.pan_neutral_us if self.pan_continuous else self._pan_axis.position), self._tilt_axis.position
        self.pan_target, self.tilt_target = self.pan_us, self.tilt_us
        self._mode = "hold"
        self._measurement_time = None
        self._filtered = [0., 0.]
        self._derivative = [0., 0.]
        self._tracking = [False, False]
        self._search_heartbeat = None
        self._search_direction = 1
        self._search_index = 0
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._stop = threading.Event()
        if pwm_factory is None:
            from rpi_hardware_pwm import HardwarePWM
            pwm_factory = HardwarePWM
        self._pan = pwm_factory(pwm_channel=PAN_CH, hz=50, chip=PWM_CHIP)
        self._tilt = pwm_factory(pwm_channel=TILT_CH, hz=50, chip=PWM_CHIP)
        try:
            if self.pan_enabled and not self.pan_continuous:
                self._pan.start(self._duty(self.pan_us))
            else:
                # A nominal neutral pulse can cause a continuous servo to creep.
                self._pan.stop()
            self._tilt.start(self._duty(self.tilt_us))
        except Exception:
            self._pan.stop()
            self._tilt.stop()
            raise
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._loop, name="PanTilt", daemon=True)
            self._thread.start()

    @staticmethod
    def _duty(us):
        return us / PERIOD_US * 100.

    def _publish(self):
        # All normal command paths pass these final clamps before PWM output.
        self.pan_us = (self.pan_neutral_us+self._pan_offset if self.pan_continuous
                       else _clamp(self._pan_axis.position, PAN_MIN, PAN_MAX))
        self.tilt_us = _clamp(self._tilt_axis.position, TILT_MIN, TILT_MAX)
        self._pan_axis.position, self._tilt_axis.position = self.pan_us, self.tilt_us
        if self.pan_enabled and not self.pan_continuous:
            self._pan.change_duty_cycle(self._duty(self.pan_us))
        self._tilt.change_duty_cycle(self._duty(self.tilt_us))

    def _continuous_pan(self, offset, now):
        """Pulse-width speed control with a hard elapsed-run budget, not angle limits."""
        elapsed=max(0.,now-self._pan_account_time)
        self._pan_account_time=now
        if self._pan_offset:
            self._pan_run_s+=elapsed
            self._pan_burst_s+=elapsed
        offset=_clamp(offset,-PAN_MAX_OFFSET_US,PAN_MAX_OFFSET_US)
        offset=_clamp(self.pan_neutral_us+offset,PAN_PULSE_MIN_US,PAN_PULSE_MAX_US)-self.pan_neutral_us
        if self._pan_run_s>=PAN_MAX_RUN_S:
            if offset and not self._pan_limit_reported:
                print('[PanTilt] Pan motion budget exhausted. Rearm manually or restart to resume pan.')
                self._pan_limit_reported=True
            offset=0.
        elif self._pan_burst_s>=PAN_BURST_S:
            self._pan_pause_until=now+PAN_PAUSE_S
            self._pan_burst_s=0.
            offset=0.
        elif now<self._pan_pause_until:
            offset=0.
        if not offset:self._pan_burst_s=0.
        if offset != self._pan_offset:
            was_moving = bool(self._pan_offset)
            self._pan_offset = offset
            self.pan_us = self.pan_neutral_us + offset
            self.pan_target = self.pan_us
            if self.pan_enabled:
                if not offset:
                    self._pan.stop()
                elif was_moving:
                    self._pan.change_duty_cycle(self._duty(self.pan_us))
                else:
                    self._pan.start(self._duty(self.pan_us))

    def _pulse_tracking_pan(self, offset, now):
        """Apply a bounded correction, then wait for fresh camera feedback."""
        active=self._pan_tracking_pulse_until
        if active is not None:
            reverse=offset*self._pan_offset<0
            if now>=active or not offset or reverse:
                self._continuous_pan(0.,now)
                self._pan_tracking_pulse_until=None
                self._pan_tracking_settle_until=now+PAN_TRACK_SETTLE_S
                self._pan_tracking_observe_after=now
            else:
                self._continuous_pan(offset,now)
            return
        if (not offset or now<self._pan_tracking_settle_until
                or self._measurement_time is None or self._measurement_time<=self._pan_tracking_observe_after):
            self._continuous_pan(0.,now)
            return
        error=abs(self._filtered[0])
        fraction=_clamp((error-self.deadband)/.65,0.,1.)
        duration=PAN_TRACK_PULSE_MIN_S+(PAN_TRACK_PULSE_MAX_S-PAN_TRACK_PULSE_MIN_S)*fraction
        self._pan_tracking_pulse_until=now+duration
        self._continuous_pan(offset,now)

    def set_pan_neutral(self, pulse_us):
        """Set the reference for subsequent continuous-pan motion pulses."""
        pulse=_finite(pulse_us)
        if not 1200<=pulse<=1800:raise ValueError('Neutral must be 1200–1800 us')
        with self._lock:
            self._hold_locked()
            self.pan_neutral_us=pulse
            self.pan_us=self.pan_target=pulse

    def pulse_pan(self, offset, seconds):
        offset,seconds=_finite(offset),_finite(seconds)
        if not self.pan_continuous:raise ValueError('Speed commands require continuous pan')
        if abs(offset)>PAN_MAX_OFFSET_US or not 0<seconds<=PAN_MANUAL_MAX_S:
            raise ValueError('Use offset +/-200 us or less, duration at most 0.5 s')
        if not self.pan_enabled:
            raise ValueError('Pan PWM is disabled')
        with self._lock:
            self._hold_locked()
            # An explicit bench test is a new, bounded user command. Do not
            # silently discard it because a previous test used its budget.
            self._pan_run_s=0.
            self._pan_limit_reported=False
            self._pan_burst_s=0.
            self._pan_pause_until=float('-inf')
            now=self._clock()
            self._mode='pan_speed'
            self._pan_manual_offset=offset
            self._pan_manual_until=now+seconds
            self._continuous_pan(offset,now)

    def rearm_pan(self):
        """Explicit bench action after checking cable clearance; never auto-rearmed."""
        with self._lock:
            self._hold_locked()
            self._pan_run_s=0.
            self._pan_limit_reported=False

    def _loop(self):
        previous = self._clock()
        deadline = previous + self._dt
        try:
            while not self._stop.wait(max(0., deadline - self._clock())):
                now = self._clock()
                # Do not turn scheduler stalls into large steps or catch-up bursts.
                dt = min(max(now - previous, 0.), 2 * self._dt)
                with self._lock:
                    self._tick(now, dt)
                previous = now
                deadline += self._dt
                if deadline <= now:
                    deadline = now + self._dt
        finally:
            if self.pan_enabled and self.pan_continuous:
                self._pan.stop()

    def _hold_locked(self):
        if self.pan_continuous:
            self._continuous_pan(0.,self._clock())
            self._pan_manual_until=None
            self._pan_tracking_pulse_until=None
        self._mode = "hold"
        self._measurement_time = None
        self._tracking[:] = [False, False]
        self._derivative[:] = [0., 0.]
        self._pan_axis.velocity = self._tilt_axis.velocity = 0.
        self.pan_target, self.tilt_target = self.pan_us, self.tilt_us

    def hold(self):
        """Cancel pending commands immediately; retain current commanded position."""
        with self._lock:
            self._hold_locked()

    def update(self, ex, ey, *, timestamp=None):
        """Submit a new camera observation in the host monotonic time base.

        Duplicate observations never refresh freshness. Returns False for stale,
        future, or out-of-order timestamps. No PWM is written on this path.
        """
        ex, ey = _finite(ex), _finite(ey)
        now = self._clock()
        stamp = now if timestamp is None else _finite(timestamp)
        with self._lock:
            if not 0 <= now - stamp <= self.target_timeout:
                return False
            if self._measurement_time is not None and stamp <= self._measurement_time:
                return False
            reset = self._mode != "tracking" or self._measurement_time is None or stamp - self._measurement_time > self.target_timeout
            errors = [_clamp(ex, -1., 1.), _clamp(ey, -1., 1.)]
            if reset:
                self._tilt_errors.clear()
            self._tilt_errors.append(errors[1])
            errors[1]=median(self._tilt_errors)
            if reset:
                self._filtered[:] = errors
                self._derivative[:] = [0., 0.]
                self._tracking[:] = [False, False]
            else:
                dt = stamp - self._measurement_time
                alpha = 1. - math.exp(-dt / self.error_tau) if self.error_tau else 1.
                d_alpha = 1. - math.exp(-dt / self.derivative_tau) if self.derivative_tau else 1.
                for i, error in enumerate(errors):
                    before = self._filtered[i]
                    self._filtered[i] += alpha * (error - before)
                    self._derivative[i] += d_alpha * ((self._filtered[i] - before) / dt - self._derivative[i])
            self._mode, self._measurement_time = "tracking", stamp
            return True

    def _tracking_speed(self, axis, gain, brake, age):
        error, derivative = self._filtered[axis], self._derivative[axis]
        active = self._tracking[axis]
        deadband=self.tilt_deadband if axis==1 else self.deadband
        release=self.tilt_release_deadband if axis==1 else self.release_deadband
        self._tracking[axis] = abs(error) > deadband if active else abs(error) >= release
        if not self._tracking[axis]:
            return 0.
        direction = 1 if error > 0 else -1
        if axis==1 and error<0:
            gain*=self.tilt_up_gain
        approaching = max(0., -direction * derivative)
        # Account for measurement age before commanding another move toward center.
        remaining = max(0., abs(error) - deadband - approaching * age)
        return direction * max(0., gain * remaining - brake * approaching)

    def search(self, *, direction=1, speed=200., tilt_offsets=(0, 150, -150), margin=25.):
        """Refresh an autonomous, bounded search sweep (call while searching).

        Search brakes at each endpoint, reverses when settled, and holds if its
        heartbeat stops. It does not depend on camera-frame integration.
        """
        if self.pan_continuous:
            raise ValueError('Automatic search is disabled for continuous pan without position feedback')
        speed, margin = _finite(speed), _finite(margin)
        offsets = tuple(_finite(value) for value in tilt_offsets)
        if direction not in (-1, 1) or speed <= 0 or not offsets or not 0 <= margin < (PAN_MAX - PAN_MIN) / 2:
            raise ValueError("Invalid search settings")
        with self._lock:
            if self._mode != "search":
                self._search_direction, self._search_index = direction, 0
                self._measurement_time = None
            self._mode = "search"
            self._search_heartbeat = self._clock()
            self._search_speed, self._search_offsets, self._search_margin = speed, offsets, margin

    def _tick(self, now, dt):
        if dt <= 0:
            return
        before = (self.pan_us, self.tilt_us)
        if self.pan_continuous and self._mode=='pan_speed':
            if now>=self._pan_manual_until:self._hold_locked()
            else:self._continuous_pan(self._pan_manual_offset,now)
            return
        if self.pan_continuous and self._mode!='tracking':
            self._continuous_pan(0.,now)
        if self._mode == "tracking":
            age = now - self._measurement_time
            if not 0 <= age <= self.target_timeout:
                self._hold_locked()
                return
            pan_speed = self.pan_sign * self._tracking_speed(0, self.kp_pan, self.kd_pan, age)
            tilt_speed = self.tilt_sign * self._tracking_speed(1, self.kp_tilt, self.kd_tilt, age)
            if self.pan_continuous:
                direction = (pan_speed > 0) - (pan_speed < 0)
                fraction=min(1.,abs(pan_speed)/max(self.kp_pan,1.))
                offset=direction*(PAN_MIN_OFFSET_US+(PAN_TRACKING_MAX_OFFSET_US-PAN_MIN_OFFSET_US)*fraction) if direction else 0.
                if self.pan_pulse_tracking:
                    self._pulse_tracking_pan(offset,now)
                else:
                    self._continuous_pan(offset,now)
            else:
                self._pan_axis.advance(pan_speed, dt, PAN_MIN, PAN_MAX)
            self._tilt_axis.advance(tilt_speed, dt, TILT_MIN, TILT_MAX)
            self.pan_target, self.tilt_target = self._pan_axis.position, self._tilt_axis.position
        elif self._mode in ("position", "search"):
            speed = self._pan_axis.speed_limit
            if self._mode == "search":
                if now - self._search_heartbeat > self.search_timeout:
                    self._hold_locked()
                    return
                self.pan_target = PAN_MAX - self._search_margin if self._search_direction > 0 else PAN_MIN + self._search_margin
                self.tilt_target = _clamp(TILT_CENTER_US + self._search_offsets[self._search_index], TILT_MIN, TILT_MAX)
                if abs(self.pan_us - self.pan_target) < .5 and abs(self._pan_axis.velocity) < 1.:
                    self._search_direction *= -1
                    self._search_index = (self._search_index + 1) % len(self._search_offsets)
                    self.pan_target = PAN_MAX - self._search_margin if self._search_direction > 0 else PAN_MIN + self._search_margin
                    self.tilt_target = _clamp(TILT_CENTER_US + self._search_offsets[self._search_index], TILT_MIN, TILT_MAX)
                speed = min(speed, self._search_speed)
            for axis, target, low, high, limit in (
                (self._pan_axis, self.pan_target, PAN_MIN, PAN_MAX, speed),
                (self._tilt_axis, self.tilt_target, TILT_MIN, TILT_MAX, self._tilt_axis.speed_limit),
            ):
                if self.pan_continuous and axis is self._pan_axis:
                    continue
                difference = target - axis.position
                desired = math.copysign(min(limit, math.sqrt(2 * axis.acceleration * abs(difference))), difference) if difference else 0.
                axis.advance(desired, dt, low, high, goal=target)
        if (self._pan_axis.position, self._tilt_axis.position) != before:
            self._publish()

    def set_target(self, pan_us=None, tilt_us=None):
        """Move to a bounded position using speed and acceleration limits."""
        if self.pan_continuous and pan_us is not None:
            raise ValueError('Continuous pan has speed, not position; use pan-speed or hold')
        pan = None if pan_us is None else _finite(pan_us)
        tilt = None if tilt_us is None else _finite(tilt_us)
        with self._lock:
            if self.pan_continuous:self._continuous_pan(0.,self._clock())
            pan_base = self.pan_target if self._mode == "position" else self.pan_us
            tilt_base = self.tilt_target if self._mode == "position" else self.tilt_us
            self.pan_target = _clamp(pan_base if pan is None else pan, PAN_MIN, PAN_MAX)
            self.tilt_target = _clamp(tilt_base if tilt is None else tilt, TILT_MIN, TILT_MAX)
            self._mode, self._measurement_time = "position", None

    def move_to(self, pan_us=None, tilt_us=None):
        """Explicit immediate positioning for the manual calibration utility only."""
        if self.pan_continuous and pan_us is not None:
            raise ValueError('Continuous pan has speed, not position; use pan-speed or hold')
        pan = None if pan_us is None else _finite(pan_us)
        tilt = None if tilt_us is None else _finite(tilt_us)
        with self._lock:
            self._hold_locked()
            if pan is not None:
                self._pan_axis.position = _clamp(pan, PAN_MIN, PAN_MAX)
            if tilt is not None:
                self._tilt_axis.position = _clamp(tilt, TILT_MIN, TILT_MAX)
            self._publish()
            self.pan_target, self.tilt_target = self.pan_us, self.tilt_us

    def recenter(self, wait=True, timeout=4.):
        self.set_target(None if self.pan_continuous else PAN_CENTER_US, TILT_CENTER_US)
        if not wait:
            return
        deadline = self._clock() + timeout
        while self._clock() < deadline:
            with self._lock:
                if (self.pan_continuous or abs(self.pan_us - self.pan_target) < 1.) and abs(self.tilt_us - self.tilt_target) < 1.:
                    return
            time.sleep(.02)

    def center(self):
        self.recenter(wait=False)

    def close(self, recenter=True):
        with self._close_lock:
            if self._stop.is_set():
                return
            try:
                if recenter and self._thread is not None and self._thread.is_alive():
                    self.recenter()
            finally:
                self._stop.set()
                if self._thread is not None:
                    self._thread.join(timeout=1.)
                try:
                    self._pan.stop()
                finally:
                    self._tilt.stop()


if __name__ == "__main__":
    controller = PanTilt()
    try:
        controller.recenter()
        print("Centered. PWM limits and motion limits are configured in pantilt.py.")
    finally:
        controller.close()
