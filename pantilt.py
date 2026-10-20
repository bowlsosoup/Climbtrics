"""
Pan/tilt control for two HS-422 servos on a Raspberry Pi 5 (hardware PWM).

ONE-TIME SETUP
  1. Add this line to /boot/firmware/config.txt, then reboot:
         dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
  2. pip install rpi-hardware-pwm        (inside your venv)
  3. Find the PWM chip:  ls /sys/class/pwm
     The right one has 4 channels:  cat /sys/class/pwm/pwmchip*/npwm
     On a Pi 5 that is normally chip 2 (set PWM_CHIP below if yours differs).

WIRING
  pan  servo signal  -> GPIO12 (physical pin 32)
  tilt servo signal  -> GPIO13 (physical pin 33)
  servo V+ (red)     -> separate 5-6 V supply (NOT the Pi's 5 V pin)
  servo GND (black)  -> that supply's ground AND a Pi GND pin (common ground)
  Hitec signal wire is yellow.  Add a 470-1000 uF capacitor across the servo supply.

SELF-TEST
  python pantilt.py        gently sweeps pan, then tilt, then re-centers.
  Ctrl+C stops it. Do this BEFORE wiring it into the pose app.
"""

import time

from rpi_hardware_pwm import HardwarePWM

PWM_CHIP = 2               # Pi 5: usually 2 (check `ls /sys/class/pwm`)
PAN_CH, TILT_CH = 0, 1     # Pi 5: channel 0 -> GPIO12, channel 1 -> GPIO13
PERIOD_US = 20000          # 50 Hz servo frame
CENTER_US = 1500

# Conservative limits. The HS-422 spec sheet allows roughly 900-2100 us;
# widen only after confirming the camera mount doesn't hit anything.
PAN_MIN, PAN_MAX = 1000, 2000
TILT_MIN, TILT_MAX = 1200, 1800


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class PanTilt:
    def __init__(self, kp_pan=25.0, kp_tilt=25.0, deadband=0.08, max_step=30.0,
                 pan_sign=1, tilt_sign=1):
        """
        kp_*      microseconds of servo motion per update for a person at the very
                  edge of the frame (error = 1.0). Start low; raise until it
                  responds quickly without oscillating.
        deadband  fraction of half-frame within which the person counts as centered.
        max_step  largest move (us) allowed in one update.
        *_sign    flip to -1 if that axis moves the wrong way.
        """
        self.kp_pan, self.kp_tilt = kp_pan, kp_tilt
        self.deadband, self.max_step = deadband, max_step
        self.pan_sign, self.tilt_sign = pan_sign, tilt_sign
        self.pan_us = float(CENTER_US)
        self.tilt_us = float(CENTER_US)

        self._pan = HardwarePWM(pwm_channel=PAN_CH, hz=50, chip=PWM_CHIP)
        self._tilt = HardwarePWM(pwm_channel=TILT_CH, hz=50, chip=PWM_CHIP)
        self._pan.start(self._duty(self.pan_us))
        self._tilt.start(self._duty(self.tilt_us))

    @staticmethod
    def _duty(us):
        return us / PERIOD_US * 100.0     # percent of the 20 ms period

    def _write(self):
        self._pan.change_duty_cycle(self._duty(self.pan_us))
        self._tilt.change_duty_cycle(self._duty(self.tilt_us))

    def _step(self, err, kp):
        """Proportional step with a deadband that doesn't cause a jump at its edge."""
        if abs(err) <= self.deadband:
            return 0.0
        eff = err - self.deadband if err > 0 else err + self.deadband
        return _clamp(kp * eff, -self.max_step, self.max_step)

    def update(self, ex, ey):
        """ex, ey = person's offset from frame center, normalized to -1..1
        (+x = right of center in the image, +y = below center)."""
        dp = self._step(ex, self.kp_pan) * self.pan_sign
        dt = self._step(ey, self.kp_tilt) * self.tilt_sign
        if dp == 0.0 and dt == 0.0:
            return
        self.pan_us = _clamp(self.pan_us + dp, PAN_MIN, PAN_MAX)
        self.tilt_us = _clamp(self.tilt_us + dt, TILT_MIN, TILT_MAX)
        self._write()

    def move_to(self, pan_us=None, tilt_us=None):
        if pan_us is not None:
            self.pan_us = _clamp(float(pan_us), PAN_MIN, PAN_MAX)
        if tilt_us is not None:
            self.tilt_us = _clamp(float(tilt_us), TILT_MIN, TILT_MAX)
        self._write()

    def center(self):
        self.move_to(CENTER_US, CENTER_US)

    def close(self):
        try:
            self.center()
            time.sleep(0.4)       # let the servos get there before the signal stops
        finally:
            self._pan.stop()
            self._tilt.stop()


def _sweep(pt, axis, lo, hi, step=10, delay=0.02):
    """Slow sweep center -> lo -> hi -> center on one axis."""
    path = list(range(CENTER_US, lo, -step)) + list(range(lo, hi, step)) \
        + list(range(hi, CENTER_US, -step)) + [CENTER_US]
    for us in path:
        pt.move_to(**{axis: us})
        time.sleep(delay)


if __name__ == "__main__":
    pt = PanTilt()
    try:
        print("Centering...")
        pt.center()
        time.sleep(1.0)
        print("Pan sweep (watch which way it goes first)...")
        _sweep(pt, "pan_us", CENTER_US - 250, CENTER_US + 250)
        time.sleep(0.5)
        print("Tilt sweep...")
        _sweep(pt, "tilt_us", CENTER_US - 250, CENTER_US + 250)
        print("Done.")
    finally:
        pt.close()