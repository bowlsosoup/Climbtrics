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
    get_connection_status,
    get_sensor_snapshot,
    get_imu_frame_data,
    get_emg_rms
)
from pose_cpu import draw_pose, track_point
from pose_runtime import LatestPoseCamera, create_pose_landmarker, timed_pose

from conditions import CALF_PUSH_EMG_THRESHOLD, ConditionDetector
from arm_acceleration import ArmAcceleration
from assist_video import AssistVideoRecorder
from wireframe_csv import WireframeCSV
from wireframe_validation import HISTORY_WINDOW_S, WireframeValidator

RECORD_ASSIST_VIDEO = True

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
    wireframe_csv = None
    calibration_done_until = None
    arm_imu = ArmAcceleration()
    recorder = AssistVideoRecorder() if RECORD_ASSIST_VIDEO else None

    try:
        wireframe_csv = WireframeCSV(
            average_window_s=HISTORY_WINDOW_S,
        )
        print(f"[wireframe] Logging to {wireframe_csv.path}")
        wireframe = WireframeValidator(
            arm_imu=arm_imu,
            log_frame=wireframe_csv.write,
        )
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
            # CAMERA POSE + ARM ACCELERATION
            # ====================================================

            points = None
            target = None
            detected_landmarks = (
                pose_result.pose_landmarks[0] if pose_result.pose_landmarks else ()
            )
            imu_samples, _ = get_imu_frame_data(
                frame_time, pose_time if detected_landmarks else frame_time,
                before_s=max(0.5, frame_time - pose_time + 0.2), after_s=0,
            )
            was_calibrating = wireframe.calibrating or arm_imu.guiding
            if wireframe.update(
                detected_landmarks, pose_time, frame_time, width, height, imu_samples=imu_samples,
            ):
                if was_calibrating:
                    calibration_done_until = time.monotonic() + 1.0
                    # Play the calibration-done WAV here when the asset is available.
                points = wireframe.approved_points
                target = track_point(detected_landmarks, points=points, image_size=(width, height))
            calibrating = wireframe.calibrating or arm_imu.guiding

            # ====================================================
            # GET EMG FEATURES
            # ====================================================

            # change back once no longer testing shift weight condition

            emg_rms = {
                "left_forearm": get_emg_rms(
                   "climbtrics-imu-1", frame_time
                ),
                "right_forearm": get_emg_rms(
                   "climbtrics-imu-2", frame_time
                ),
                "left_calf": get_emg_rms(
                    "climbtrics-imu-3", frame_time
                ),
                "right_calf": get_emg_rms(
                    "climbtrics-imu-4", frame_time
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

            if calibrating and wireframe.detected_points is not None:
                draw_pose(annotated, wireframe.detected_points, labels=False, color=(203, 105, 255))
            elif points is not None:
                draw_pose(annotated, points, labels=False, jump_joints=wireframe.jump_joints,
                          emg_rms=emg_rms, emg_full_scale={
                    "left_forearm": condition_detector.arm_emg_max["left"],
                    "right_forearm": condition_detector.arm_emg_max["right"],
                    "left_calf": CALF_PUSH_EMG_THRESHOLD,
                    "right_calf": CALF_PUSH_EMG_THRESHOLD,
                })
            elif wireframe.last_good_center is not None:
                cv2.circle(annotated, wireframe.last_good_center, 7, (0, 0, 255), -1)

            # ================= SERVO CONTROL =================
            now = time.monotonic()
            dt = min(now - prev_time, 0.2)
            prev_time = now

            if calibrating:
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

            last_good_age = wireframe.last_good_age(frame_time)
            age_text = "--" if last_good_age is None else f"{last_good_age:.2f}s"
            cv2.putText(annotated, f"Last good pose: {age_text}", (10, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if calibrating:
                instructions = (
                    arm_imu.instructions if arm_imu.stage == "baseline" or not wireframe.calibrating
                    else ("Stand still, arms at sides",)
                )
                for index, instruction in enumerate(instructions):
                    cv2.putText(annotated, instruction, (10, 116 + 25 * index),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            elif calibration_done_until is not None and now < calibration_done_until:
                message = "CALIBRATION DONE"
                font = cv2.FONT_HERSHEY_SIMPLEX
                text_width, _ = cv2.getTextSize(message, font, 1.5, 3)[0]
                cv2.putText(annotated, message, (max(0, (width - text_width) // 2), height // 2),
                            font, 1.5, (0, 0, 255), 3, cv2.LINE_AA)

            if not calibrating:
                modes = []
                for device, wrist in ((1, 15), (2, 16)):
                    hint = wireframe.imu_modes.get(wrist)
                    mode = "CAMERA"
                    if hint is not None:
                        mode = "COASTING" if hint.coasting else "MOVING" if hint.moving else "STILL"
                    modes.append(f"IMU {device}: {mode}")
                cv2.putText(annotated, "  |  ".join(modes), (10, 116),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            annotated = draw_status_panel(
                annotated, condition_results, get_connection_status()
            )
            if recorder is not None:
                recorder.write(annotated, frame_time)
            cv2.imshow("ClimbTrics - Pose Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                arm_imu = ArmAcceleration()
                wireframe.restart_calibration(arm_imu)
            if key == ord("q"):
                break

    finally:
        if wireframe_csv is not None:
            wireframe_csv.close()
        if recorder is not None:
            recorder.close()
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
