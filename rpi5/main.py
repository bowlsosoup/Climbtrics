import threading
import time
import cv2
import re
import subprocess

from pantilt import PanTilt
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
from fusion import fuse_pose, fusion_metadata, draw_fusion_calibration, restart_fusion_calibration, update_fusion_calibration, sync_fusion_standing_hold, fusion_calibration_status, fusion_needs_standing_reference

RECORD_ASSIST_VIDEO = True

# ================= SERVO / TRACKING SETTINGS =================

LOST_TIMEOUT = 5.0  # Hold last position, then return to center; no search sweep.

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


def draw_status_panel(frame, results, connections, *, validator_status="", alignment_status=None):
    height, width = frame.shape[:2]
    panel_height = 350
    output = cv2.copyMakeBorder(frame, 0, panel_height, 0, 0,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    split = int(width * 0.60)
    white, red = (255, 255, 255), (0, 0, 255)
    green = (0, 255, 0)
    cv2.line(output, (split, height + 10), (split, height + 270),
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
    cv2.line(output,(8,height+280),(width-8,height+280),(90,90,90),1)
    text(f"Validator calibration: {validator_status}",8,300,width-16,green if validator_status=="READY" else white)
    for index,(name,status) in enumerate((alignment_status or {}).items()):
        label=name.replace("_forearm"," arm").title()
        error=status.get("error_deg")
        difference=f" ({error:.0f} deg; limit 24 deg)" if error is not None else ""
        text(f"Fusion {label}: {status['status']}{difference}",8,320+index*20,width-16,
             green if status["ready"] else white)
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
    # Tracking gains now command PWM speed (us/s), independent of camera FPS.
    pt = PanTilt(
        kp_pan=450, kp_tilt=400, kd_pan=80, kd_tilt=70,
        deadband=0.15, rate_hz=50, pan_sign=1, tilt_sign=-1,
        derivative_tau=0.12, error_tau=0.08,
        pan_speed=300, tilt_speed=200,
        pan_acceleration=600, tilt_acceleration=500,
        target_timeout=0.35,
    )

    start_time = time.monotonic()
    last_seen = start_time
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
        pending_wireframe_rows = []
        wireframe = WireframeValidator(
            arm_imu=arm_imu,
            log_frame=lambda *args, **kwargs: pending_wireframe_rows.append((args, kwargs)),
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

            emg_scales = {
                f"{side}_forearm": max(condition_detector.arm_emg_max[side] or 0,
                                       emg_rms.get(f"{side}_forearm") or 0)
                for side in ("left", "right")
            }
            emg_scales.update(left_calf=CALF_PUSH_EMG_THRESHOLD, right_calf=CALF_PUSH_EMG_THRESHOLD)
            was_calibrating = wireframe.calibrating or arm_imu.guiding
            pose_approved = wireframe.update(
                detected_landmarks, pose_time, frame_time, width, height, imu_samples=imu_samples,
                emg_rms=emg_rms, emg_scales=emg_scales,
            )
            sync_fusion_standing_hold(wireframe.shared_standing_hold)
            if pose_approved:
                if was_calibrating:
                    calibration_done_until = time.monotonic() + 1.0
                    # Play the calibration-done WAV here when the asset is available.
                points = fuse_pose(
                    wireframe.detected_points, detected_landmarks, sensor_snapshot, frame_time,
                    validated_points=wireframe.approved_points,
                    occluded_wrists=wireframe.occluded_wrists,
                    reliable_joints={13, 14} - set(wireframe.jump_joints),
                    world_landmarks=(pose_result.pose_world_landmarks[0]
                                     if pose_result.pose_world_landmarks else None),
                    image_size=(width, height), imu_samples=imu_samples,
                    unstable_joints=wireframe.jump_joints, pose_time=pose_time,
                )
                target = track_point(detected_landmarks, points=points, image_size=(width, height))
            else:
                update_fusion_calibration(
                    detected_landmarks,
                    pose_result.pose_world_landmarks[0] if pose_result.pose_world_landmarks else None,
                    imu_samples, pose_time, frame_time, wireframe.detected_points,
                )
            for logged_args, logged_kwargs in pending_wireframe_rows:
                wireframe_csv.write(*logged_args, **logged_kwargs,
                                    fused_points=points,
                                    fusion_metadata=fusion_metadata() if points is not None else {},
                                    landmarks=detected_landmarks)
            pending_wireframe_rows.clear()
            calibrating = wireframe.calibrating or arm_imu.guiding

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
            fresh_target = target is not None and 0 <= now - pose_time <= pt.target_timeout
            alignment_status = fusion_calibration_status()
            fusion_aligning = any(not item["ready"] for item in alignment_status.values())
            if calibrating or fusion_aligning:
                pt.hold()
                last_seen = now
            elif fresh_target:
                ex, ey = to_error(*target)
                if pt.update(ex, ey, timestamp=pose_time):
                    last_seen = pose_time
            elif now - last_seen >= LOST_TIMEOUT:
                pt.center()
            else:
                pt.hold()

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
                message = "VALIDATOR READY"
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
                annotated, condition_results, get_connection_status(),
                validator_status=("READY" if not calibrating else
                                  "Arms-down hold" if wireframe.calibrating else
                                  f"{arm_imu.stage.title()} sweeps {arm_imu.repetitions}/3"),
                alignment_status=alignment_status,
            )
            if recorder is not None:
                recorder.write(annotated, frame_time)
            annotated = draw_fusion_calibration(annotated, frame_time)
            cv2.imshow("ClimbTrics - Pose Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")) or fusion_needs_standing_reference():
                arm_imu = ArmAcceleration()
                wireframe.restart_calibration(arm_imu)
                restart_fusion_calibration()
            if key == ord("q"):
                break

    finally:
        if wireframe_csv is not None:
            wireframe_csv.close()
        if recorder is not None:
            recorder.close()
            if wireframe_csv is not None and recorder.path is not None:
                import json
                wireframe_csv.path.with_suffix(".session.json").write_text(json.dumps({"video": recorder.path.name}))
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
