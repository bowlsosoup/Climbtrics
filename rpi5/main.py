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
    DEVICE_LOCATIONS,
    DEVICE_NAMES,
    JITTER_IMU_DEVICES,
    get_sensor_snapshot,
    get_imu_frame_data,
    imu_motion_detected,
    get_emg_rms
)
# from pose import (
#     create_pose_landmarker,
#     detect_pose,
#     landmarks_to_points,
#     draw_pose,
#     track_point
# )

# from pose import landmarks_to_points, draw_pose, track_point
# from pose_mx import create_pose_landmarker, detect_pose

from pose_cpu import WireframeJitterCheck, landmarks_to_points, draw_pose, track_point

if os.environ.get("POSE_BACKEND", "mx") == "cpu":
    from pose_cpu import create_pose_landmarker, detect_pose              # pure MediaPipe on CPU
else:
    from pose_mx import create_pose_landmarker, detect_pose   # chip backend

from conditions import CALF_PUSH_EMG_THRESHOLD, ConditionDetector, draw_conditions
from fusion import fuse_pose, enable_fusion, fusion_metadata, save_fusion_calibration
from held_pose_alignment import ACTIVE_LIMBS, MAX_PAIR_AGE_S
from assist_video import AssistVideoRecorder

# ================= IMU POSE CORRECTION =================
# False = identical camera pose output to the original implementation.
# Set True to collect visible calibration data and enable corrections ONLY
# once each limb is sufficiently calibrated.

# Enables occlusion tracking and IMU correction for calibrated limbs.

ENABLE_IMU_FUSION = True
RECORD_ASSIST_VIDEO = True
SHOW_WIREFRAME_JITTER = True
SHOW_IMU_TIMING = True  # Display per-limb timing alongside the fusion guide.
# Change in the acceleration vector over up to 0.10 s, in m/s².
ARM_JITTER_ACCEL_THRESHOLD_M_S2 = 3.0
LEG_JITTER_ACCEL_THRESHOLD_M_S2 = 3.0
JITTER_ACCEL_THRESHOLDS = {
    "climbtrics-imu-1": ARM_JITTER_ACCEL_THRESHOLD_M_S2,
    "climbtrics-imu-3": LEG_JITTER_ACCEL_THRESHOLD_M_S2,
}

# ================= SERVO / TRACKING SETTINGS =================

LOST_TIMEOUT = 1.5
SEARCH_SPEED = 200  # pan sweep speed in microseconds per second
SEARCH_TILT_OFFSETS = [0, 150, -150]

# ============================================================
# BLE WEARABLES
# ============================================================
# None discovers by advertised name (imu-N or wearable-N). Set a BLE address
# here to select a specific device; Classic Bluetooth addresses may differ.
BT_DEVICES = dict.fromkeys((*JITTER_IMU_DEVICES, "climbtrics-imu-5"))
BT_DEVICES.update({device: None for device, limb in DEVICE_LOCATIONS.items() if limb in ACTIVE_LIMBS})

def to_error(nx, ny):
    ex = (nx - 0.5) * 2.0
    ey = (ny - 0.5) * 2.0
    return max(-1.0, min(1.0, ex)), max(-1.0, min(1.0, ey))

def run():
    stop_event = threading.Event()
    cap = None
    landmarker = None
    bt_thread = None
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
    jitter_check = (WireframeJitterCheck()
                    if SHOW_WIREFRAME_JITTER or ENABLE_IMU_FUSION else None)
    calibration = enable_fusion(ENABLE_IMU_FUSION)
    timing_limbs = ACTIVE_LIMBS if calibration is not None and SHOW_IMU_TIMING else ()
    recorder = AssistVideoRecorder() if RECORD_ASSIST_VIDEO else None

    try:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        landmarker = create_pose_landmarker()
        bt_thread = threading.Thread(
            target=run_bluetooth,
            args=(stop_event, BT_DEVICES),
            name="BLEReceiver"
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
            result_ms = getattr(pose_result, "timestamp_ms", None)
            pose_time = frame_time if result_ms is None else start_time + result_ms / 1000

            # ====================================================
            # CAMERA POSE + SENSOR FUSION
            # ====================================================

            points = None #check if needed
            camera_points = None
            landmarks = None
            target = None
            world_lms = None

            if pose_result.pose_landmarks:
                landmarks = pose_result.pose_landmarks[0]
                camera_points = landmarks_to_points(
                    landmarks, width, height
                )

                world_lms = (pose_result.pose_world_landmarks[0]
                             if getattr(pose_result, "pose_world_landmarks", None)
                             else None)
                target = track_point(landmarks)

            # Pair against the source pose, which can predate this frame on MX.
            imu_samples, imu_timing = get_imu_frame_data(
                frame_time, pose_time if landmarks is not None else None,
                before_s=max(0.5, frame_time - pose_time + MAX_PAIR_AGE_S),
                after_s=MAX_PAIR_AGE_S, timing_limbs=timing_limbs,
            )

            moving_limbs = ()
            unstable_joints = None
            if jitter_check is not None:
                moving_limbs = tuple(
                    DEVICE_LOCATIONS[device] for device in JITTER_IMU_DEVICES
                    if imu_motion_detected(
                        imu_samples, frame_time,
                        JITTER_ACCEL_THRESHOLDS[device], device=device
                    )
                )
                unstable_joints = jitter_check.update(
                    camera_points, frame_time, world_lms, moving_limbs=moving_limbs
                )

            points = fuse_pose(
                camera_points, landmarks, sensor_snapshot, frame_time,
                world_landmarks=world_lms,
                image_size=(width, height),
                imu_samples=imu_samples,
                unstable_joints=unstable_joints,
                pose_time=pose_time,
            )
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
                "left_forearm": get_emg_rms(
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
                frame_time,
                imu_samples=imu_samples if target is not None else None,
            )

            if points is not None:
                draw_pose(annotated, points, emg_rms=emg_rms, emg_full_scale={
                    "left_forearm": condition_detector.arm_emg_max,
                    "left_calf": CALF_PUSH_EMG_THRESHOLD,
                })

            corrected = [joint["limb"].replace("_", " ") for joint in fusion_metadata().values()
                         if joint["source"] == "imu"]
            if corrected:
                cv2.putText(annotated, f"IMU correction | {', '.join(corrected)}",
                            (10, height - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 235, 80), 2)

            if SHOW_WIREFRAME_JITTER and (moving_limbs or unstable_joints):
                orange = (0, 165, 255)
                for joint in (unstable_joints if points is not None else ()):
                    cv2.circle(annotated, points[joint], 9, orange, 2)
                jitter_status = "Wireframe jitter"
                if moving_limbs:
                    paused = ", ".join(limb.replace("_", " ") for limb in moving_limbs)
                    jitter_status += f" | paused: {paused}"
                cv2.putText(annotated, jitter_status, (10, height - 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, orange, 2)

            draw_conditions(annotated, condition_results)

            # ================= SERVO CONTROL =================
            now = time.monotonic()
            dt = min(now - prev_time, 0.2)
            prev_time = now

            if calibration is not None and calibration.camera_locked:
                pt.set_target(pan_us=pt.pan_us, tilt_us=pt.tilt_us)
                searching = False
                last_seen = now
                status = "CALIBRATING - camera held"
            elif target is not None:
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

            if calibration is not None:
                annotated = calibration.draw(annotated, frame_time, imu_timing)
            if recorder is not None:
                recorder.write(annotated, frame_time)
            cv2.imshow("ClimbTrics - Pose Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")) and calibration is not None:
                calibration.restart()
            if key == ord("q"):
                break

    finally:
        if recorder is not None:
            recorder.close()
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
