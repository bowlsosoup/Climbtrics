"""
Pan/tilt control for two HS-422 servos on a Raspberry Pi 5 (hardware PWM), smoothed.

update() only sets a *target*. A background thread eases the servos toward it at
50 Hz, so the pose model's ~15 fps results don't turn into visible jumps.

ONE-TIME SETUP
  1. /boot/firmware/config.txt:  dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4  (reboot)
  2. pip install rpi-hardware-pwm
  3. Set PWM_CHIP below to the chip number that works for you.

WIRING
  pan signal -> GPIO12, tilt signal -> GPIO13, servo V+ from a separate 5-6 V supply,
  supply ground tied to a Pi GND pin, 470-1000 uF capacitor across the servo supply.

SELF-TEST:  python pantilt.py
"""

import threading
import time

from rpi_hardware_pwm import HardwarePWM

PWM_CHIP = 0               # <-- put YOUR working chip number here (0 or 1 on your Pi)
PAN_CH, TILT_CH = 0, 1     # channel 0 -> GPIO12, channel 1 -> GPIO13
PERIOD_US = 15000          # 67 Hz
CENTER_US = 1500
PAN_CENTER_US = 1150       # <-- put YOUR calibrated values here (from calibrate.py)
TILT_CENTER_US = 1560

PAN_MIN, PAN_MAX = 1000, 2000
TILT_MIN, TILT_MAX = 1200, 1800


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class PanTilt:
    def __init__(self, kp_pan=100.0, kp_tilt=100.0, deadband=0.20, max_step=100.0,
                 pan_sign=1, tilt_sign=-1, smooth=0.50, rate_hz=50):
        """
        kp_*      us of motion requested per update at the frame edge (error = 1.0)
        deadband  fraction of half-frame treated as "centered" (raise to calm jitter)
        smooth    0..1, fraction of the remaining distance covered per tick
                  (lower = smoother but laggier)
        *_sign    flip to -1 if an axis moves the wrong way
        """
        self.kp_pan, self.kp_tilt = kp_pan, kp_tilt
        self.deadband, self.max_step = deadband, max_step
        self.pan_sign, self.tilt_sign = pan_sign, tilt_sign
        self.smooth, self._dt = smooth, 1.0 / rate_hz

        self.pan_us = self.pan_target = float(PAN_CENTER_US)      # current / target
        self.tilt_us = self.tilt_target = float(TILT_CENTER_US)
        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._pan = HardwarePWM(pwm_channel=PAN_CH, hz=50, chip=PWM_CHIP)
        self._tilt = HardwarePWM(pwm_channel=TILT_CH, hz=50, chip=PWM_CHIP)
        self._pan.start(self._duty(self.pan_us))
        self._tilt.start(self._duty(self.tilt_us))

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _duty(us):
        return us / PERIOD_US * 100.0

    def _write(self):                      # call with the lock held
        self._pan.change_duty_cycle(self._duty(self.pan_us))
        self._tilt.change_duty_cycle(self._duty(self.tilt_us))

    def _loop(self):
        while not self._stop.is_set():
            with self._lock:
                dp = self.pan_target - self.pan_us
                dt = self.tilt_target - self.tilt_us
                if abs(dp) >= 1.0 or abs(dt) >= 1.0:
                    self.pan_us += dp * self.smooth if abs(dp) >= 1.0 else dp
                    self.tilt_us += dt * self.smooth if abs(dt) >= 1.0 else dt
                    self._write()
            time.sleep(self._dt)

    def _step(self, err, kp):
        if abs(err) <= self.deadband:
            return 0.0
        eff = err - self.deadband if err > 0 else err + self.deadband
        return _clamp(kp * eff, -self.max_step, self.max_step)

    def update(self, ex, ey):
        """ex, ey = person's offset from frame center, normalized -1..1
        (+x right of center, +y below center)."""
        dp = self._step(ex, self.kp_pan) * self.pan_sign
        dt = self._step(ey, self.kp_tilt) * self.tilt_sign
        if dp == 0.0 and dt == 0.0:
            return
        with self._lock:
            # aim relative to where the camera IS, not where it was told to go,
            # so the target can't run ahead and cause overshoot
            self.pan_target = _clamp(self.pan_us + dp, PAN_MIN, PAN_MAX)
            self.tilt_target = _clamp(self.tilt_us + dt, TILT_MIN, TILT_MAX)

    def move_to(self, pan_us=None, tilt_us=None):
        """Jump immediately (used by calibration and the self-test)."""
        with self._lock:
            if pan_us is not None:
                self.pan_us = self.pan_target = _clamp(float(pan_us), PAN_MIN, PAN_MAX)
            if tilt_us is not None:
                self.tilt_us = self.tilt_target = _clamp(float(tilt_us), TILT_MIN, TILT_MAX)
            self._write()

    def set_target(self, pan_us=None, tilt_us=None):
        """Set where to go and let the smoothing thread glide there
        (used by the search sweep). Clamped to the normal limits."""
        with self._lock:
            if pan_us is not None:
                self.pan_target = _clamp(float(pan_us), PAN_MIN, PAN_MAX)
            if tilt_us is not None:
                self.tilt_target = _clamp(float(tilt_us), TILT_MIN, TILT_MAX)

    def recenter(self, wait=True, timeout=2.0):
        """Glide back to the calibrated center using the smoothing thread."""
        self.set_target(PAN_CENTER_US, TILT_CENTER_US)
        if not wait:
            return
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                done = (abs(self.pan_us - self.pan_target) < 1.0 and
                        abs(self.tilt_us - self.tilt_target) < 1.0)
            if done:
                return
            time.sleep(0.02)

    def center(self):
        self.move_to(PAN_CENTER_US, TILT_CENTER_US)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        try:
            self.center()
            time.sleep(0.4)
        finally:
            self._pan.stop()
            self._tilt.stop()


def _sweep(pt, axis, lo, hi, step=10, delay=0.02):
    path = list(range(CENTER_US, lo, -step)) + list(range(lo, hi, step)) \
        + list(range(hi, CENTER_US, -step)) + [CENTER_US]
    for us in path:
        pt.move_to(**{axis: us})
        time.sleep(delay)


if __name__ == "__main__":
    pt = PanTilt()
    try:
        pt.center()
        time.sleep(1.0)
        print("Centered...")
        # _sweep(pt, "pan_us", CENTER_US - 250, CENTER_US + 250)
        # time.sleep(0.5)
        # print("Tilt sweep...")
        # _sweep(pt, "tilt_us", CENTER_US - 250, CENTER_US + 250)
        pt.close()
    finally:
        pt.close()