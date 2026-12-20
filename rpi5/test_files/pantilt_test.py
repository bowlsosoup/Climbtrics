"""Interactive servo-only test using the project's PanTilt controller.

Run from the project root: python rpi5/test_files/pantilt_test.py
Use --tracking for camera-only tracking (no BLE or calibration).
Use --dry-run to simulate servo PWM; --tracking still uses the camera/model.
"""

import argparse
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pantilt import (PanTilt, PAN_SERVO_MODEL, PAN_CENTER_US, TILT_CENTER_US,
                     PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX)

HELP = """
Commands:
  pan-neutral 1500        Set the reference pulse for pan speed (1200–1800 us)
  pan-speed +20 0.2       Brief continuous-pan speed test, then stop
  tilt +50 / tilt -50     Move tilt relative to its current command (us)
  tilt 1560              Move tilt to an absolute PWM pulse width (us)
  center                  Stop continuous pan; glide tilt to center
  hold                    Cancel pending movement and hold
  track 0.5 0 2           Simulate camera error ex=0.5, ey=0 for 2 seconds
  search                  Disabled for continuous pan without angle feedback
  status                  Print commanded positions and targets
  help                    Show commands
  q                       Hold, turn off PWM, and exit

Track errors range from -1 to 1. Positive/negative directions follow the
pan_sign/tilt_sign settings. Timed tests hold when finished; Ctrl+C exits.
"""


class _DryPWM:
    def __init__(self, **kwargs):
        pass

    def start(self, duty):
        pass

    def change_duty_cycle(self, duty):
        pass

    def stop(self):
        pass


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Use a finite number")
    return result


def _run_for(controller, seconds, action):
    seconds = _number(seconds)
    if not 0 < seconds <= 30:
        raise ValueError("Duration must be greater than 0 and at most 30 seconds")
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            action()
            time.sleep(min(.05, max(0., deadline - time.monotonic())))
    finally:
        controller.hold()


def _status(controller):
    print(f"Commanded pan={controller.pan_us:.1f} us, tilt={controller.tilt_us:.1f} us; "
          f"targets={controller.pan_target:.1f}, {controller.tilt_target:.1f} us")


def command(controller, line):
    """Return False to exit; all movement goes through the actual controller."""
    words = line.lower().split()
    if not words:
        return True
    name, *args = words
    if name in ("q", "quit", "exit") and not args:
        controller.hold()
        return False
    if name=='pan-neutral' and len(args)==1:
        controller.set_pan_neutral(_number(args[0]))
    elif name=='pan-speed' and len(args)==2:
        offset,seconds=_number(args[0]),_number(args[1])
        controller.pulse_pan(offset,seconds)
        print(f"Pan test: GPIO12/channel 0, neutral {controller.pan_neutral_us:.1f} us, "
              f"actual command {controller.pan_us:.1f} us for {seconds:.2f} s "
              "(0.25 s bursts with pauses)")
        _status(controller)
        try:
            time.sleep(seconds+.04)
        finally:
            controller.hold()
        print("Pan test finished. Pan PWM is off.")
        _status(controller)
    elif name in ("pan", "tilt") and len(args) == 1:
        value = _number(args[0])
        current = controller.pan_us if name == "pan" else controller.tilt_us
        target = current + value if args[0].startswith(("+", "-")) else value
        low, high = (PAN_MIN, PAN_MAX) if name == "pan" else (TILT_MIN, TILT_MAX)
        bounded = max(low, min(high, target))
        print(f"{name} target: {bounded:.1f} us" + (" (clamped to configured limit)" if bounded != target else ""))
        controller.set_target(**{f"{name}_us": bounded})
    elif name == "center" and not args:
        controller.recenter(wait=False)
    elif name == "hold" and not args:
        controller.hold()
    elif name == "status" and not args:
        _status(controller)
    elif name == "help" and not args:
        print(HELP)
    elif name == "track" and len(args) == 3:
        ex, ey = _number(args[0]), _number(args[1])
        if not (-1 <= ex <= 1 and -1 <= ey <= 1):
            raise ValueError("Tracking errors must be between -1 and 1")
        _run_for(controller, args[2], lambda: controller.update(ex, ey, timestamp=time.monotonic()))
        _status(controller)
    elif name == "search" and len(args) == 1:
        _run_for(controller, args[0], lambda: controller.search(speed=100.))
        _status(controller)
    else:
        raise ValueError("Unknown command or arguments. Type help.")
    return True


def camera_tracking(*, dry_run=False, camera=0, error_tau=.04, derivative_tau=.06,
                    max_pose_age=.20, camera_buffers=1, skeleton=True):
    """Exercise live camera-to-servo tracking with no wearable dependencies."""
    import cv2
    from pose_cpu import draw_pose, landmarks_to_points, track_point
    from pose_layout import BODY_INDICES
    from pose_runtime import LatestPoseCamera, create_pose_landmarker, timed_pose

    cap = landmarker = controller = None
    started = last_seen = time.monotonic()
    last_error = 0.
    paused = False
    try:
        cap = LatestPoseCamera(source=camera, buffer_size=camera_buffers)
        landmarker = create_pose_landmarker()
        # Retain main.py speed/acceleration bounds; reduce filtering latency only.
        controller = PanTilt(pan_sign=-1, pan_pulse_tracking=True, deadband=.08, pwm_factory=_DryPWM if dry_run else None,
                             error_tau=error_tau, derivative_tau=derivative_tau,
                             target_timeout=max_pose_age)
        buffers = cap.buffer_size if cap.buffer_size is not None else "unknown/unsupported"
        print(f"Tracking filters: error {error_tau * 1000:.0f} ms, derivative {derivative_tau * 1000:.0f} ms; "
              f"max pose age {max_pose_age * 1000:.0f} ms. Camera buffers: requested {camera_buffers}, reported {buffers}.")
        print("Camera tracking only: no Bluetooth or IMU calibration.\n"
              "Move left/right/up/down; leave view to test hold then center after 5 seconds.\n"
              "Space: pause/resume. C: center and pause. Q or Ctrl+C: stop.\n"
              + ("DRY RUN: servo PWM is simulated." if dry_run else
                 "Pan GPIO12 (pin 32); tilt GPIO19 (pin 35)."))
        while True:
            frame, frame_time = cap.read()
            if frame is None:
                break
            height, width = frame.shape[:2]
            pose_started = time.monotonic()
            result, pose_time = timed_pose(frame, landmarker, frame_time, started)
            pose_call_ms = (time.monotonic() - pose_started) * 1000
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else ()
            target = None
            if landmarks and all(math.isfinite(landmarks[i].x) and math.isfinite(landmarks[i].y)
                                 for i in BODY_INDICES):
                target = track_point(landmarks)
            if target is not None and not all(math.isfinite(value) and 0 <= value <= 1 for value in target):
                target = None
            now = time.monotonic()
            if paused:
                status = "PAUSED - space to resume"
            elif target is not None and 0 <= now - pose_time <= controller.target_timeout:
                ex, ey = (target[0] - .5) * 2, (target[1] - .5) * 2
                if controller.update(ex, ey, timestamp=pose_time):
                    last_seen, last_error = pose_time, ex
                status = f"TRACKING ex={ex:+.2f} ey={ey:+.2f}"
                cv2.drawMarker(frame, (int(target[0] * width), int(target[1] * height)),
                               (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
            elif now - last_seen >= 5.0:
                controller.center()
                status = "LOST - RETURNING TO CENTER"
            else:
                controller.hold()
                status = "LOST / STALE - HOLDING"
            # Issue the tracking command before drawing skeletons and GUI overlays.
            if skeleton and target is not None:
                draw_pose(frame, landmarks_to_points(landmarks, width, height), labels=False)
            cv2.rectangle(frame, (int(width * .425), int(height * .425)),
                          (int(width * .575), int(height * .575)), (100, 100, 100), 1)
            for n, text in enumerate((status,
                    f"Commanded pan={controller.pan_us:.0f} tilt={controller.tilt_us:.0f} us",
                    f"Pose age {max(0., now - pose_time) * 1000:.0f} ms | frame age {max(0., now - frame_time) * 1000:.0f} ms",
                    f"Pose call {pose_call_ms:.1f} ms | filters {error_tau * 1000:.0f}/{derivative_tau * 1000:.0f} ms",
                    "Space pause | C center | Q quit")):
                cv2.putText(frame, text, (10, 28 + n * 25), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow("Pan/tilt camera tracking test", frame)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" "):
                paused = not paused
                controller.hold()
                last_seen = now
            elif key in (ord("c"), ord("C")):
                controller.recenter(wait=False)
                paused = True
    except KeyboardInterrupt:
        print("\nStopping camera tracking.")
    finally:
        if controller is not None:
            controller.hold()
            controller.close(recenter=False)
        if cap is not None:
            cap.close()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Simulate servo PWM; tracking still uses the camera")
    parser.add_argument("--tracking", action="store_true", help="Follow a person using the camera; no Bluetooth/IMU calibration")
    parser.add_argument("--camera", type=int, default=0, help="Camera index for --tracking (default: 0)")
    parser.add_argument("--error-tau", type=float, default=.04, help="Tracking error smoothing in seconds (default: .04; previous: .08)")
    parser.add_argument("--derivative-tau", type=float, default=.06, help="Tracking derivative smoothing in seconds (default: .06; previous: .12)")
    parser.add_argument("--max-pose-age", type=float, default=.20, help="Maximum tracking observation age in seconds (default: .20)")
    parser.add_argument("--camera-buffers", type=int, default=1, help="Requested V4L2 buffer count; device-dependent (default: 1)")
    parser.add_argument("--no-skeleton", action="store_true", help="Skip skeleton drawing in tracking mode")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v < 0 for v in (args.error_tau, args.derivative_tau)):
        parser.error("Filter time constants must be finite and nonnegative")
    if not math.isfinite(args.max_pose_age) or args.max_pose_age <= 0 or args.camera_buffers < 1:
        parser.error("Maximum pose age and camera buffer count must be positive")
    if args.tracking:
        return camera_tracking(dry_run=args.dry_run, camera=args.camera,
                               error_tau=args.error_tau, derivative_tau=args.derivative_tau,
                               max_pose_age=args.max_pose_age, camera_buffers=args.camera_buffers,
                               skeleton=not args.no_skeleton)
    print("DRY RUN: no hardware access." if args.dry_run else "Pan GPIO12 (pin 32); tilt GPIO19 (pin 35).")
    print("Continuous pan: 1500 us is the initial STOP pulse, not an angle. Center stops pan and centers tilt.")
    print(f"Pan servo: {PAN_SERVO_MODEL}. Previous positional centers (pan no longer applies): pan={PAN_CENTER_US}, tilt={TILT_CENTER_US} us.\n"
          f"Limits: pan {PAN_MIN}–{PAN_MAX}, tilt {TILT_MIN}–{TILT_MAX} us.\n"
          "Tilt bench speed limited to 100 us/s. Pan reports a speed pulse, not an angle.")
    controller = PanTilt(pan_sign=-1, pwm_factory=_DryPWM if args.dry_run else None,
                         pan_speed=100., tilt_speed=100.,
                         pan_acceleration=200., tilt_acceleration=200.)
    print("Pan-speed accepts +/-200 us and up to 0.5 seconds.")
    print(HELP)
    try:
        while True:
            try:
                if not command(controller, input("pan/tilt> ")):
                    break
            except ValueError as exc:
                print(exc)
    except (KeyboardInterrupt, EOFError):
        print("\nStopping.")
    finally:
        controller.hold()
        controller.close(recenter=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
