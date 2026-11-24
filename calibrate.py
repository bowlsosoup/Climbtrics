"""
Find each servo's true mechanical center, with the software limits WIDENED.

Run:  python calibrate.py
Commands (type, then Enter):
    a / d          pan  - / +
    w / s          tilt - / +      (which way is "up" depends on your mounting)
    10, 5, 2 ...   set the step size in microseconds
    pan 1234       jump pan to an exact pulse width
    tilt 1234      jump tilt to an exact pulse width
    c              go to 1500 on both
    p              print the values to paste into pantilt.py
    q              quit (servos return to the center constants in pantilt.py)

WARNING: the limits here are 500-2500 us, the widest the signal can usefully go.
The HS-422 spec sheet only promises about 900-2100 us of travel, so near the ends
a servo may be pushing against its mechanical stop. If you hear buzzing/straining
or the horn stops moving while the number keeps changing, BACK OFF immediately:
a servo held against a stop can strip its gears. Take the horn off or unload the
mount while exploring the ends.
"""

import pantilt
from pantilt import CENTER_US, PanTilt

# Widen the clamps for this session only (move_to reads these at call time).
WIDE_MIN, WIDE_MAX = 500, 2500
pantilt.PAN_MIN, pantilt.PAN_MAX = WIDE_MIN, WIDE_MAX
pantilt.TILT_MIN, pantilt.TILT_MAX = WIDE_MIN, WIDE_MAX

pt = PanTilt()
pt.move_to(CENTER_US, CENTER_US)
pan, tilt, step = pt.pan_us, pt.tilt_us, 10

try:
    while True:
        cmd = input(f"pan={pan:.0f}  tilt={tilt:.0f}  step={step}  > ").strip().lower()
        parts = cmd.split()
        if cmd == "q":
            break
        elif cmd == "a":
            pan -= step
        elif cmd == "d":
            pan += step
        elif cmd == "w":
            tilt -= step
        elif cmd == "s":
            tilt += step
        elif cmd == "c":
            pan, tilt = CENTER_US, CENTER_US
        elif cmd.isdigit() and int(cmd) > 0:
            step = int(cmd)
        elif len(parts) == 2 and parts[0] in ("pan", "tilt") and parts[1].isdigit():
            if parts[0] == "pan":
                pan = float(parts[1])
            else:
                tilt = float(parts[1])
        elif cmd == "p":
            print(f"PAN_CENTER_US = {pan:.0f}\nTILT_CENTER_US = {tilt:.0f}")
        pt.move_to(pan, tilt)
        pan, tilt = pt.pan_us, pt.tilt_us   # reflect any clamping to the wide limits
finally:
    pt.close()