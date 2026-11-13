import threading
import time
import cv2
import os
import re
import subprocess

from pantilt import PanTilt, PAN_MIN, PAN_MAX, TILT_CENTER_US
#from bluetooth import run_ble
from bluetooth import run_bluetooth
from sensors import (
    DEVICE_NAMES,
    get_sensor_snapshot,
    get_imu_samples,
    get_emg_rms
)
from pose import (
    create_pose_landmarker,
    detect_pose,
    landmarks_to_points,
    draw_pose,
    track_point
)
from conditions import ConditionDetector, draw_conditions
from fusion import fuse_pose, enable_fusion, save_fusion_calibration

# ================= IMU POSE CORRECTION =================
# False = identical camera pose output to the original implementation.
# Set True to collect visible calibration data and enable corrections ONLY
# once each limb is sufficiently calibrated.
ENABLE_IMU_FUSION = True

# ================= SERVO / TRACKING SETTINGS =================

LOST_TIMEOUT = 1.5
SEARCH_SPEED = 200  # pan sweep speed in microseconds per second
SEARCH_TILT_OFFSETS = [0, 150, -150]

# ============================================================
# BLUETOOTH CLASSIC BINDINGS
# ============================================================

BT_DEVICES = {
    "climbtrics-imu-2": ("94:54:C5:EE:91:12", 0),
    "climbtrics-imu-1": ("14:2B:2F:DB:BC:5A", 1),
    "climbtrics-imu-3": ("94:54:C5:F1:B8:9A", 2),
    "climbtrics-imu-4": ("94:54:C5:EE:91:C6", 3),
    "climbtrics-imu-5": ("14:2B:2F:DB:46:4A", 4),
}

BT_CHANNEL = 1
AUTO_BIND = True

def to_error(nx, ny):
    ex = (nx - 0.5) * 2.0
    ey = (ny - 0.5) * 2.0
    return max(-1.0, min(1.0, ex)), max(-1.0, min(1.0, ey))

def ensure_rfcomm_bindings():
    """Create absent RFCOMM mappings without CLI arguments."""

    ports = {}

    try:
        current = subprocess.run(
            ["rfcomm", "-a"],
            capture_output=True,
            text=True,
            timeout=5
        )

        bindings_text = (
            current.stdout if current.returncode == 0 else ""
        )

    except (OSError, subprocess.TimeoutExpired):
        bindings_text = ""

    for name, (mac, number) in BT_DEVICES.items():

        port = f"/dev/rfcomm{number}"
        ports[name] = port

        # Check whether an existing binding matches
        match = re.search(
            rf"(?:/dev/)?rfcomm{number}:\s+"
            rf"([0-9A-Fa-f:]{{17}})\s+channel\s+(\d+)",
            bindings_text,
            re.IGNORECASE
        )

        if match and (
            match.group(1).upper() != mac.upper()
            or int(match.group(2)) != BT_CHANNEL
        ):
            print(
                f"WARNING: {port} is bound to {match.group(1)} "
                f"channel {match.group(2)}, but {name} expects "
                f"{mac} channel {BT_CHANNEL}."
            )

            print(
                f"Fix: sudo rfcomm release {number} && "
                f"sudo rfcomm bind {number} {mac} {BT_CHANNEL}"
            )

            continue

        if os.path.exists(port):
            print(f"{name}: using {port}")
            continue

        if not AUTO_BIND:
            print(
                f"Bind manually: sudo rfcomm bind "
                f"{number} {mac} {BT_CHANNEL}"
            )
            continue

        command = [
            "sudo",
            "-n",
            "rfcomm",
            "bind",
            str(number),
            mac,
            str(BT_CHANNEL)
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode == 0:
                print(f"Bound {name} ({mac}) to {port}")

            else:
                print(
                    f"Could not auto-bind {name}: "
                    f"{result.stderr.strip()}"
                )

                print(
                    f"Run once manually: sudo rfcomm bind "
                    f"{number} {mac} {BT_CHANNEL}"
                )

        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not auto-bind {name}: {exc}")

            print(
                f"Run once manually: sudo rfcomm bind "
                f"{number} {mac} {BT_CHANNEL}"
            )

    return ports

def run():
    stop_event = threading.Event()
    cap = None
    landmarker = None
    ble_thread = None
    pt = PanTilt(
        kp_pan=50,
        kp_tilt=50,
        kd_pan=5,
        kd_tilt=5,
        deadband=0.15,
        max_step=150,
        smooth=0.8,
        rate_hz=50,
        pan_sign=1,
        tilt_sign=-1,
        derivative_tau=0.8
    )

    start_time = time.monotonic()
    last_seen = start_time
    prev_time = start_time
    last_ex = 0.0
    searching = False
    search_pan = 0.0
    search_dir = 1
    tilt_idx = 0
    fps = 0.0
    last_fps_time = time.perf_counter()
    condition_detector = ConditionDetector()
    enable_fusion(ENABLE_IMU_FUSION)

    try:
        device_ports = ensure_rfcomm_bindings()

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        landmarker = create_pose_landmarker()
        bt_thread = threading.Thread(
            target=run_bluetooth,
            args=(stop_event, device_ports),
            name="BluetoothClassicReceiver"
        )
        bt_thread.start()

        while not stop_event.is_set():
            success, frame = cap.read()
            if not success:
                print("Error: Could not read frame")
                break

            frame_time = time.monotonic()
            height, width = frame.shape[:2]
            annotated = frame.copy()
            sensor_snapshot = get_sensor_snapshot(frame_time)
            timestamp_ms = int((frame_time - start_time) * 1000)
            pose_result = detect_pose(frame, landmarker, timestamp_ms)

            # ====================================================
            # CAMERA POSE + SENSOR FUSION
            # ====================================================

            points = None
            target = None

            if pose_result.pose_landmarks:

                landmarks = pose_result.pose_landmarks[0]

                camera_points = landmarks_to_points(
                    landmarks, width, height
                )

                # Camera pixels remain untouched unless *both* distal joints
                # are persistently occluded and 3D/IMU calibration is valid.
                # Query after inference so IMU packets arriving during inference
                # can bracket the frame's capture timestamp (no waiting).
                world_lms = (pose_result.pose_world_landmarks[0]
                             if getattr(pose_result, "pose_world_landmarks", None)
                             else None)
                imu_samples = (get_imu_samples(frame_time)
                               if ENABLE_IMU_FUSION else {})
                points = fuse_pose(
                    camera_points, landmarks, sensor_snapshot, frame_time,
                    world_landmarks=world_lms,
                    image_size=(width, height),
                    imu_samples=imu_samples,
                )

                draw_pose(annotated, points)
                target = track_point(landmarks)

            # ====================================================
            # GET EMG FEATURES
            # ====================================================

            # change back once no longer testing shift weight condition

            emg_rms = {
                # "left_forearm": get_emg_rms(
                #     "climbtrics-imu-1", frame_time
                # ),
                "left_calf": get_emg_rms(
                    "climbtrics-imu-3", frame_time
                ),
                "right_calf": get_emg_rms(
                    "climbtrics-imu-1", frame_time
                )
            }

            # ====================================================
            # CHECK ALL CLIMBING CONDITIONS
            # ====================================================

            condition_results = condition_detector.evaluate(
                points,
                sensor_snapshot,
                emg_rms,
                frame_time
            )

            draw_conditions(annotated, condition_results)

            # ================= SERVO CONTROL =================
            now = time.monotonic()
            dt = min(now - prev_time, 0.2)
            prev_time = now

            if target is not None:
                searching = False
                ex, ey = to_error(*target)
                pt.update(ex, ey)
                last_seen = now
                last_ex = ex
                tx, ty = int(target[0] * width), int(target[1] * height)
                cv2.drawMarker(annotated, (tx, ty), (255, 0, 255),
                               cv2.MARKER_CROSS, 20, 2)
                status = f"TRACKING  ex={ex:+.2f} ey={ey:+.2f}"

            elif now - last_seen > LOST_TIMEOUT:
                if not searching:
                    searching = True
                    search_pan = pt.pan_us
                    search_dir = (1 if last_ex >= 0 else -1) * pt.pan_sign
                    tilt_idx = 0
                    pt.set_target(tilt_us=TILT_CENTER_US + SEARCH_TILT_OFFSETS[0])

                search_pan += search_dir * SEARCH_SPEED * dt
                if search_pan >= PAN_MAX or search_pan <= PAN_MIN:
                    search_pan = max(PAN_MIN, min(PAN_MAX, search_pan))
                    search_dir = -search_dir
                    tilt_idx = (tilt_idx + 1) % len(SEARCH_TILT_OFFSETS)
                    pt.set_target(tilt_us=TILT_CENTER_US + SEARCH_TILT_OFFSETS[tilt_idx])
                pt.set_target(pan_us=search_pan)
                status = "SEARCHING"
            else:
                status = "LOST - holding"

            # ================= ON-SCREEN STATUS =================
            cx, cy = width // 2, height // 2
            dbx = int(pt.deadband * width / 2)
            dby = int(pt.deadband * height / 2)
            cv2.rectangle(annotated, (cx - dbx, cy - dby),
                          (cx + dbx, cy + dby), (255, 255, 0), 1)
            cv2.putText(annotated, status, (10, height - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
            cv2.putText(annotated, f"pan={pt.pan_us:.0f} tilt={pt.tilt_us:.0f}",
                        (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 0, 255), 2)
            cv2.putText(annotated,
                        f"Wearables: {len(sensor_snapshot)}/{len(DEVICE_NAMES)} (fusion scaffold)",
                        (10, 215), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)

            fps_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(fps_now - last_fps_time, 1e-6)
            last_fps_time = fps_now
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("ClimbTrics - Pose Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        save_fusion_calibration()
        stop_event.set()
        if cap is not None:
            cap.release()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()
        if bt_thread is not None:
            bt_thread.join()
        pt.close()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("Stopped by user")