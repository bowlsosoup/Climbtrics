import threading
import time
import cv2

from pantilt import PanTilt, PAN_MIN, PAN_MAX, TILT_CENTER_US
from wearable_udp import run_wearable_udp
from sensors import (
    DEVICE_NAMES,
    get_sensor_snapshot,
    get_emg_rms, get_imu_frame_data
)
from pose_cpu import (
    create_pose_landmarker,
    detect_pose,
    landmarks_to_points,
    draw_pose,
    track_point
)
from conditions import ConditionDetector, draw_conditions
from fusion import fuse_pose, sync_fusion_standing_hold
from wearable_layout import DEVICE_BY_LIMB
from wireframe_validation import WireframeValidator

# ================= SERVO / TRACKING SETTINGS =================

LOST_TIMEOUT = 5.0

def to_error(nx, ny):
    ex = (nx - 0.5) * 2.0
    ey = (ny - 0.5) * 2.0
    return max(-1.0, min(1.0, ex)), max(-1.0, min(1.0, ey))

def run():
    stop_event = threading.Event()
    cap = None
    landmarker = None
    udp_thread = None
    pt = PanTilt(
        kp_pan=50,
        kp_tilt=50,
        kd_pan=5,
        kd_tilt=5,
        deadband=0.15,
        max_step=150,
        smooth=0.8,
        rate_hz=50,
        pan_sign=-1,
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
    wireframe = WireframeValidator()

    try:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        landmarker = create_pose_landmarker()
        udp_thread = threading.Thread(
            target=run_wearable_udp,
            args=(stop_event,),
            name="WearableUDPReceiver"
        )
        udp_thread.start()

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

            landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else ()
            imu_samples, _ = get_imu_frame_data(frame_time, frame_time, before_s=.5, after_s=0)
            pose_approved = wireframe.update(landmarks, frame_time, frame_time, width, height,
                                              imu_samples=imu_samples)
            sync_fusion_standing_hold(wireframe.shared_standing_hold)
            if pose_approved:
                points = fuse_pose(
                    wireframe.detected_points, landmarks, sensor_snapshot, frame_time,
                    validated_points=wireframe.approved_points,
                    occluded_wrists=wireframe.occluded_wrists,
                    reliable_joints={13, 14} - set(wireframe.jump_joints),
                    world_landmarks=(pose_result.pose_world_landmarks[0]
                                     if pose_result.pose_world_landmarks else None),
                    image_size=(width, height), imu_samples=imu_samples,
                    unstable_joints=wireframe.jump_joints, pose_time=frame_time,
                )
                draw_pose(annotated, points)
                target = track_point(landmarks, points=points, image_size=(width, height))

            # ====================================================
            # GET EMG FEATURES
            # ====================================================

            # change back once no longer testing shift weight condition

            emg_rms = {
                limb: get_emg_rms(DEVICE_BY_LIMB[limb], frame_time)
                for limb in ("left_forearm", "right_forearm", "left_calf", "right_calf")
            }

            # ====================================================
            # CHECK ALL CLIMBING CONDITIONS
            # ====================================================

            condition_results = condition_detector.evaluate(
                points,
                sensor_snapshot,
                emg_rms,
                frame_time,
                enabled=pose_approved and not (wireframe.calibrating or arm_imu.guiding),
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

            elif now - last_seen >= LOST_TIMEOUT:
                pt.center()
                status = "LOST - returning to center"
            else:
                pt.hold()
                status = "LOST - holding"

            if wireframe.recovering:
                status = wireframe.recovery_status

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
        stop_event.set()
        if cap is not None:
            cap.release()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()
        if udp_thread is not None:
            udp_thread.join()
        pt.close()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("Stopped by user")