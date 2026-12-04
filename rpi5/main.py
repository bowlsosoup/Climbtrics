import threading
import time
import cv2
import re
import subprocess

from pantilt import PanTilt, PAN_MIN, PAN_MAX, TILT_CENTER_US
#from bluetooth import run_ble
from bluetooth import run_bluetooth
from sensors import (
    DEFAULT_BT_DEVICES,
    DEVICE_LOCATIONS,
    get_connection_status,
    JITTER_IMU_DEVICES,
    get_sensor_snapshot,
    get_imu_frame_data,
    imu_motion_detected,
    get_emg_rms
)
from pose_cpu import WireframeJitterCheck, landmarks_to_points, draw_pose, track_point
from pose_runtime import LatestPoseCamera, create_pose_landmarker, timed_pose

from conditions import CALF_PUSH_EMG_THRESHOLD, ConditionDetector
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
BT_DEVICES = dict.fromkeys(DEFAULT_BT_DEVICES)
BT_DEVICES.update({device: None for device, limb in DEVICE_LOCATIONS.items() if limb in ACTIVE_LIMBS})

WEARABLE_ROWS = (
    ("L arm", "left_forearm", "left_arm_activation", "left_elbow", None),
    ("R arm", "right_forearm", "right_arm_activation", "right_elbow", None),
    ("L leg", "left_calf", "left_calf_activation", None, "LEFT"),
    ("R leg", "right_calf", "right_calf_activation", None, "RIGHT"),
    ("Waist", "waist", None, None, None),
)
CONDITION_ROWS = (
    ("Extend arms", "extend_arms"),
    ("Drop left knee", "Drop right knee"),  # Detector IDs are reversed.
    ("Drop right knee", "Drop left knee"),
    ("Shift left", "Shift weight left"),
    ("Shift right", "Shift weight right"),
    ("Push with legs, not arms", "pull_before_push"),
    ("Move legs first", "repeated_pull_before_push"),
    ("Flag foot", "flag_foot"),
    ("Calf dominance", "dominant_leg"),
)


def draw_status_panel(frame, results, connections):
    height, width = frame.shape[:2]
    panel_height = 280
    output = cv2.copyMakeBorder(frame, 0, panel_height, 0, 0,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    split = int(width * 0.60)
    white, red = (255, 255, 255), (0, 0, 255)
    green = (0, 255, 0)
    cv2.line(output, (split, height + 10), (split, height + panel_height - 10),
             (90, 90, 90), 1)

    def text(label, x, y, max_width, color=white, scale=.45):
        measured = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        scale *= min(1, max_width / max(1, measured))
        cv2.putText(output, label, (x, height + y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)

    # Fixed column positions keep every wearable's values aligned.
    columns = (0.02, .17, .39, .62, .85)
    starts = [int(split * fraction) for fraction in columns]
    ends = starts[1:] + [split - 8]
    for title, x, end in zip(("Wearable", "Connected", "Dominant", "Activated", "Elbow"), starts, ends):
        text(title, x, 26, end - x - 5)
    for index, (label, limb, activation_key, elbow_key, side) in enumerate(WEARABLE_ROWS):
        connected = connections.get(limb, False)
        dominant = results.get("dominant_leg", "UNKNOWN")
        dominance = ("--" if side is None or not connected or dominant == "UNKNOWN"
                     else "TRUE" if dominant == side else "FALSE")
        activation = results.get(activation_key, "UNKNOWN")
        active = activation in ("TRUE", "PUSH", "SUPPORT")
        activation_text = ("--" if not connected or activation == "UNKNOWN"
                           else "TRUE" if active else "FALSE")
        angle = results.get(elbow_key)
        angle_text = "--" if angle is None else f"{angle:.0f} deg"
        values = (label, "TRUE" if connected else "FALSE", dominance, activation_text, angle_text)
        colors = (white, green if connected else white,
                  green if dominance == "TRUE" else white,
                  green if activation_text == "TRUE" else white, white)
        for value, color, x, end in zip(values, colors, starts, ends):
            text(value, x, 66 + index * 43, end - x - 5, color)

    right_x = split + 12
    text("Conditions", right_x, 26, width - right_x - 8)
    active_ids = {condition["id"] for condition in results.get("active_conditions", ())}
    for index, (label, condition_id) in enumerate(CONDITION_ROWS):
        active = condition_id in active_ids
        text(f"{label}: {'TRUE' if active else 'FALSE'}", right_x,
             52 + index * 25, width - right_x - 8, red if active else white)
    return output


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
        cap = LatestPoseCamera()

        landmarker = create_pose_landmarker()
        bt_thread = threading.Thread(
            target=run_bluetooth,
            args=(stop_event, BT_DEVICES),
            name="BLEReceiver"
        )
        bt_thread.start()

        while not stop_event.is_set():
            frame, frame_time = cap.read()
            if frame is None:
                print("Error: Could not read frame")
                break

            height, width = frame.shape[:2]
            annotated = frame.copy()
            sensor_snapshot = get_sensor_snapshot(frame_time)
            pose_result, pose_time = timed_pose(frame, landmarker, frame_time, start_time)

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
                wait_for_imu=True,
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
                draw_pose(annotated, points, labels=False, emg_rms=emg_rms, emg_full_scale={
                    "left_forearm": condition_detector.arm_emg_max,
                    "left_calf": CALF_PUSH_EMG_THRESHOLD,
                })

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

            fps_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(fps_now - last_fps_time, 1e-6)
            last_fps_time = fps_now
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            annotated = draw_status_panel(
                annotated, condition_results, get_connection_status()
            )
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
            cap.close()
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
