import argparse
import os
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import threading
import time
import cv2
import re
import subprocess

from pantilt import PanTilt, PAN_SPEED_US_S, PAN_ACCELERATION_US_S2
from wearable_hotspot import ensure_hotspot
from wearable_udp import run_wearable_udp
from capture_control import WearableControl, serve_control
from sensors import (
    get_connection_status,
    get_sensor_snapshot,
    get_imu_frame_data,
    get_emg_features
)
from pose_cpu import draw_pose, track_point
from pose_runtime import LatestPoseCamera, create_pose_landmarker, timed_pose

from conditions import CALF_PUSH_EMG_THRESHOLD, ConditionDetector
from arm_acceleration import ArmAcceleration
from assist_video import AssistVideoRecorder
from wearable_layout import DEVICE_BY_LIMB, IMU_NUMBER_BY_LIMB
from wireframe_csv import EMG_LIMBS, WireframeCSV
from wireframe_validation import HISTORY_WINDOW_S, WireframeValidator
from fusion import sync_fusion_quaternion_sweeps, fuse_pose, fusion_metadata, draw_fusion_calibration, restart_fusion_calibration, update_fusion_calibration, sync_fusion_standing_hold, fusion_calibration_status, fusion_needs_standing_reference

RECORD_ASSIST_VIDEO = True
RECORDING_ROOT = Path(__file__).resolve().parent / "assist-video"

# ================= SERVO / TRACKING SETTINGS =================

LOST_TIMEOUT = 5.0  # Hold last position, then return to center; no search sweep.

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

def configure_preview(headless):
    if headless:
        return True
    display = os.environ.get("DISPLAY")
    wayland = os.environ.get("WAYLAND_DISPLAY")
    plugins = Path(cv2.__file__).resolve().parent / "qt" / "plugins" / "platforms"
    if wayland and (plugins / "libqxcb.so").is_file() and not any(plugins.glob("*wayland*.so")):
        if display:
            os.environ["QT_QPA_PLATFORM"] = "xcb"
        else:
            print("OpenCV preview requires XWayland on this build. Capturing headless.", flush=True)
            return True
    return not (display or wayland)


def run(*, headless=False, stop_event=None,
        recordings=RECORDING_ROOT / "csv", videos=RECORDING_ROOT / "videos"):
    if stop_event is None:
        stop_event = threading.Event()
    capture_ready = threading.Event()
    cleanup = ExitStack()
    wearables = WearableControl(
        lambda stop, report_error: run_wearable_udp(
            stop, on_error=report_error
        ),
        get_connection_status,
    )

    start_time = time.monotonic()
    last_seen = start_time
    fps = 0.0
    last_fps_time = time.perf_counter()
    condition_detector = ConditionDetector()
    wireframe_csv = None
    calibration_done_until = None
    arm_imu = ArmAcceleration()
    recorder = AssistVideoRecorder(directory=videos) if RECORD_ASSIST_VIDEO else None

    try:
        control_server = serve_control(wearables, stop_event, capture_ready)
        cleanup.callback(control_server.server_close)
        cleanup.callback(control_server.shutdown)
        # Bind the control socket before taking ownership of the camera and servos.
        if stop_event.is_set():
            return
        ensure_hotspot()
        headless = configure_preview(headless)
        cap = LatestPoseCamera()
        cleanup.callback(cap.close)
        if stop_event.is_set():
            return
        pt = PanTilt(
            pan_enabled=False, pan_continuous=True, pan_pulse_tracking=True,
            kp_pan=450, kp_tilt=300, kd_pan=80, kd_tilt=70,
            deadband=0.08, tilt_deadband=0.06, tilt_median_samples=3, tilt_up_gain=1.6, rate_hz=50, pan_sign=-1, tilt_sign=-1,
            pan_speed=PAN_SPEED_US_S, tilt_speed=150,
            pan_acceleration=PAN_ACCELERATION_US_S2, tilt_acceleration=300,
            target_timeout=0.35,
        )
        cleanup.callback(pt.close)
        # Establish the physical center once, then allow calibration-time tracking.
        pt.recenter(wait=True)
        if stop_event.is_set():
            return
        landmarker = create_pose_landmarker()
        cleanup.callback(landmarker.close)
        if not headless:
            cleanup.callback(cv2.destroyAllWindows)
        cleanup.callback(wearables.close)
        if stop_event.is_set():
            return
        wireframe_csv = WireframeCSV(
            directory=recordings, average_window_s=HISTORY_WINDOW_S,
        )
        print(f"[wireframe] Logging to {wireframe_csv.path}")
        pending_wireframe_rows = []
        wireframe = WireframeValidator(
            arm_imu=arm_imu,
            log_frame=lambda *args, **kwargs: pending_wireframe_rows.append((args, kwargs)),
        )
        wearables.command("connect")
        capture_ready.set()

        while not stop_event.is_set():
            frame, frame_time = cap.read(stop_event)
            if stop_event.is_set():
                break
            if frame is None:
                raise RuntimeError("Could not read a camera frame.")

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

            emg_quality = {
                limb: get_emg_features(DEVICE_BY_LIMB[limb], frame_time)
                for limb in EMG_LIMBS
            }
            # Preserve raw RMS in the recording, even for rejected windows.
            emg_rms = {limb: feature["rms"] for limb, feature in emg_quality.items()}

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
            sync_fusion_quaternion_sweeps(arm_imu)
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

            alignment_status = fusion_calibration_status()
            fusion_aligning = any(not item["ready"] for item in alignment_status.values())
            conditions_enabled = pose_approved and not calibrating and not fusion_aligning
            condition_results = condition_detector.evaluate(
                points,
                sensor_snapshot,
                emg_rms,
                frame_time,
                imu_samples=imu_samples if target is not None else None,
                enabled=conditions_enabled,
                emg_quality=emg_quality,
            )

            if calibrating and wireframe.detected_points is not None:
                draw_pose(annotated, wireframe.detected_points, labels=False, color=(203, 105, 255))
            elif points is not None:
                draw_pose(annotated, points, labels=False, jump_joints=wireframe.jump_joints,
                          emg_rms={limb: rms for limb, rms in emg_rms.items()
                                   if conditions_enabled and condition_detector.emg_channels[limb].state != "UNKNOWN"},
                          emg_full_scale={
                    "left_forearm": condition_detector.arm_emg_max["left"],
                    "right_forearm": condition_detector.arm_emg_max["right"],
                    "left_calf": CALF_PUSH_EMG_THRESHOLD,
                    "right_calf": CALF_PUSH_EMG_THRESHOLD,
                })
            elif wireframe.last_good_center is not None:
                cv2.circle(annotated, wireframe.last_good_center, 7, (0, 0, 255), -1)

            # ================= SERVO CONTROL =================
            now = time.monotonic()
            connections = get_connection_status()
            required_wearable_missing = any(
                not connections.get(limb, False) for limb in ("left_forearm", "right_forearm")
            )
            # Center on the camera torso while calibration has no approved pose.
            # Sensor availability and calibration readiness do not gate the motors.
            if (calibrating or fusion_aligning or required_wearable_missing) and target is None and detected_landmarks:
                target = track_point(detected_landmarks)
            fresh_target = target is not None and 0 <= now - pose_time <= pt.target_timeout
            if fresh_target:
                ex, ey = to_error(*target)
                if pt.update(ex, ey, timestamp=pose_time):
                    last_seen = pose_time
            elif calibrating or fusion_aligning:
                # No usable camera target during calibration: return to the
                # known center instead of waiting through the normal lost timeout.
                pt.center()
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
                for limb, wrist in (("left_forearm", 15), ("right_forearm", 16)):
                    device = IMU_NUMBER_BY_LIMB[limb]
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
                                  wireframe._calibration.capture_status if wireframe.calibrating else
                                  f"{arm_imu.stage.title()} sweeps {arm_imu.repetitions}/3"),
                alignment_status=alignment_status,
            )
            if recorder is not None:
                recorder.write(annotated, frame_time)
            key = None
            if not headless:
                annotated = draw_fusion_calibration(annotated, frame_time)
                cv2.imshow("ClimbTrics - Pose Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")) or fusion_needs_standing_reference():
                # Finish recentering before collecting the next arms-down hold.
                pt.recenter(wait=True)
                arm_imu = ArmAcceleration()
                wireframe.restart_calibration(arm_imu)
                restart_fusion_calibration()
            if key == ord("q"):
                break

    finally:
        stop_event.set()
        try:
            if recorder is not None:
                recorder.close()
                if wireframe_csv is not None and recorder.path is not None:
                    pairing = {"video": recorder.path.name}
                    if wireframe_csv.start_time is not None and recorder.start_time is not None:
                        pairing["video_start_csv_s"] = recorder.start_time - wireframe_csv.start_time
                    wireframe_csv.path.with_suffix(".session.json").write_text(json.dumps(pairing))
        finally:
            try:
                if wireframe_csv is not None:
                    wireframe_csv.close()
            finally:
                cleanup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Climbtrics live capture.")
    parser.add_argument("--headless", action="store_true", help="Capture without an OpenCV window.")
    parser.add_argument("--recordings", type=Path, default=RECORDING_ROOT / "csv")
    parser.add_argument("--videos", type=Path, default=RECORDING_ROOT / "videos")
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    run(headless=args.headless, stop_event=stop,
        recordings=args.recordings, videos=args.videos)
