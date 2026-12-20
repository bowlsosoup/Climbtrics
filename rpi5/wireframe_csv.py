"""CSV diagnostics for the live wireframe validator."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from arm_acceleration import MOTION_WINDOW_S, synchronized_acceleration_packets
from pose_layout import BODY_JOINTS
from wearable_layout import IMU_PLACEMENTS, LEGACY_IMU_PLACEMENTS

def numpy_json_value(value):
    """Convert numerical diagnostics while preserving JSON booleans and numbers."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


JOINT_COLUMNS = (
    "average_x", "average_y", "short_average_x", "short_average_y", "last_good_x", "last_good_y",
    "x", "y", "distance_px", "last_good_distance_px", "label", "jump_mode", "average_reference",
    "average_limit_px", "last_good_limit_px", "average_exceeded", "last_good_exceeded",
    "prediction_distance_px", "prediction_limit_px", "prediction_accepted", "prediction_x", "prediction_y",
    "imu_motion", "imu_accel_x_px_s2", "imu_accel_y_px_s2", "display_x", "display_y",
    "prediction_rejected", "trajectory_used", "prediction_velocity_x", "prediction_velocity_y",
    "imu_velocity_x", "imu_velocity_y", "imu_velocity_weight", "imu_speed_px_s", "imu_speed_weight", "camera_reacquired", "prediction_tolerated", "paired_motion", "tracking_velocity_x", "tracking_velocity_y", "imu_turning", "imu_turn_direction", "turn_prediction",
    "imu_assisted", "prediction_comparison_x", "prediction_comparison_y",
    "previous_short_raw_distance_px", "previous_short_limit_px",
    "rejection_reason", "segment_checks_json", "wrist_comparisons_json", "turn_grace", "motion_direction",
)


FOREARM_WRISTS = {index: name for index, name in BODY_JOINTS.items() if name.endswith("_wrist")}
FOREARM_COLUMNS = (
    "forearm_length_px", "forearm_average_length_px", "forearm_previous_length_px",
    "forearm_length_jump", "forearm_jump_reason", "correction_accepted", "corrected_x", "corrected_y",
)


IMU_LOG_DEVICES = IMU_PLACEMENTS
EMG_LIMBS = ("left_forearm", "right_forearm", "left_calf", "right_calf")
IMU_PACKET_FIELDS = (
    "host_aligned_time", "device_timestamp_us", "received_monotonic",
    "pi_timestamp", "batch_index", "sample_index", "rate_hz", "clock_jitter_s",
)
IMU_COLUMNS = (
    *IMU_PACKET_FIELDS, "age_s", "accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2", "samples_json", "phase_json",
)


def recorded_imu_placements(first_row):
    """Read the physical layout from new logs, or infer the legacy assignments."""
    layout = first_row.get("imu_placements_json")
    if not layout:
        return LEGACY_IMU_PLACEMENTS
    return {int(number): limb for number, limb in json.loads(layout).items()}


class WireframeCSV:
    def __init__(
        self, directory=Path(__file__).resolve().parent / "assist-video" / "csv", *,
        average_window_s=None, short_average_window_s=None, output_path=None, imu_devices=IMU_LOG_DEVICES,
    ):
        self.path = (
            Path(output_path) if output_path is not None
            else Path(directory) / f"wireframe_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", newline="", encoding="utf-8")
        self.path.with_suffix(".active").touch()
        self.writer = csv.writer(self.file)
        self.imu_devices = dict(imu_devices)
        self.writer.writerow([
            "frame_number", "window_start_frame_number", "elapsed_s",
            "frame_label", "shoulder_reference_px", "average_window_s", "short_average_window_s",
            "frame_monotonic_s", "pose_monotonic_s", "imu_stage", "imu_repetitions",
            "image_width_px", "image_height_px",
            *(f"{limb}_{kind}" for limb in EMG_LIMBS for kind in ("emg_rms", "emg_scale")),
            "imu_placements_json",
            *(f"imu{device}_{column}" for device in self.imu_devices for column in IMU_COLUMNS),
            *(f"{joint}_{column}" for joint in BODY_JOINTS.values() for column in JOINT_COLUMNS),
            *(f"{wrist}_{column}" for wrist in FOREARM_WRISTS.values() for column in FOREARM_COLUMNS),
            *(f"{joint}_{column}" for joint in BODY_JOINTS.values() for column in ("visibility", "presence", "fused_x", "fused_y", "fusion_json")),
        ])
        self.start_time = None
        self.average_window_s = average_window_s
        self.short_average_window_s = short_average_window_s

    def write(
        self, frame, shoulder_width, averages, last_good, distances, *,
        short_averages=None, jump_checks=None, pose_time=None, imu_samples=None,
        imu_stage="", imu_repetitions=None, imu_phases=None,
        emg_rms=None, emg_scales=None, image_size=None,
        fused_points=None, fusion_metadata=None, landmarks=None,
    ):
        first_frame = self.start_time is None
        if first_frame:
            self.start_time = frame.time
        row = [
            frame.number, frame.window_start_number, f"{frame.time - self.start_time:.6f}",
            frame.status, shoulder_width, self.average_window_s, self.short_average_window_s,
            frame.time, pose_time, imu_stage, imu_repetitions,
        ]
        row.extend(image_size or ("", ""))
        for limb in EMG_LIMBS:
            row.extend(((emg_rms or {}).get(limb), (emg_scales or {}).get(limb)))
        imu_samples = imu_samples or {}
        reference_time = frame.time if pose_time is None else pose_time
        row.append(json.dumps(self.imu_devices, separators=(",", ":")) if first_frame else "")
        for limb in self.imu_devices.values():
            row.extend(self._imu_columns(imu_samples.get(limb, ()), reference_time))
            row.append(json.dumps(imu_phases[limb], separators=(",", ":"))
                       if imu_phases and limb in imu_phases else "")
        if frame.status == "null":
            row.extend([""] * (len(BODY_JOINTS) * len(JOINT_COLUMNS)))
        else:
            for index in BODY_JOINTS:
                for points in (averages, short_averages, last_good, frame.points):
                    row.extend(self._coordinates(points, index))
                if distances is None:
                    row.extend(("", ""))
                else:
                    for values in distances:
                        distance = values[index]
                        row.append(f"{distance:.3f}" if np.isfinite(distance) else "")
                label = frame.joint_labels[index]
                row.append(label if label in ("good", "jump", "bad", "short") and frame.points is not None else "")
                check = jump_checks.get(index) if jump_checks is not None else None
                if check is None:
                    row.extend([""] * (len(JOINT_COLUMNS) - JOINT_COLUMNS.index("jump_mode")))
                else:
                    row.extend((
                        check.mode, check.reference, check.average_limit, check.last_good_limit,
                        int(check.average_exceeded), int(check.last_good_exceeded),
                        check.prediction_distance, check.prediction_limit, int(check.prediction_accepted),
                        *(check.predicted_position or ("", "")),
                        check.imu_motion, *(check.imu_acceleration or ("", "")),
                        *(check.display_position or ("", "")),
                        int(check.prediction_rejected), int(check.trajectory_used),
                        *(check.predicted_velocity or ("", "")), *(check.imu_velocity or ("", "")),
                        check.imu_velocity_weight, check.imu_speed, check.imu_speed_weight,
                        int(check.camera_reacquired), int(check.prediction_tolerated), int(check.paired_motion),
                        *(check.tracking_velocity or ("", "")), int(check.imu_turning), check.imu_turn_direction,
                        int(check.turn_prediction),
                        int(check.imu_assisted), *(check.comparison_position or ("", "")),
                        check.previous_short_raw_distance, check.previous_short_limit,
                        check.rejection_reason, json.dumps(check.segment_checks, separators=(",", ":")),
                        json.dumps(check.wrist_comparisons, separators=(",", ":")), int(check.turn_grace), check.motion_direction,
                    ))
        for wrist in FOREARM_WRISTS:
            check = frame.forearm_checks.get(wrist)
            if check is None:
                row.extend([""] * len(FOREARM_COLUMNS))
            else:
                row.extend((
                    check.length, check.average_length, check.previous_length, int(check.jump),
                    check.reason, int(frame.status == "good" and check.accepted),
                ))
                row.extend(check.corrected_wrist if check.corrected_wrist is not None else ("", ""))
        for index in BODY_JOINTS:
            lm = landmarks[index] if landmarks and len(landmarks) > index else None
            row.extend((getattr(lm, "visibility", ""), getattr(lm, "presence", "")))
            row.extend(self._coordinates(fused_points, index))
            row.append(json.dumps((fusion_metadata or {}).get(index, {}), separators=(",", ":"), default=numpy_json_value))
        self.writer.writerow(row)

    @staticmethod
    def _imu_columns(samples, reference_time):
        packets = synchronized_acceleration_packets(samples, reference_time)
        if not packets:
            return [""] * (len(IMU_COLUMNS) - 1)
        latest = packets[-1]
        stamp = latest["host_aligned_time"]
        window = [
            {**{key: packet.get(key) for key in IMU_PACKET_FIELDS}, "accel_m_s2": packet["accel"],
             "quaternion": packet.get("quaternion")}
            for packet in packets if stamp - packet["host_aligned_time"] <= MOTION_WINDOW_S
        ]
        return [
            *(latest.get(key) for key in IMU_PACKET_FIELDS),
            reference_time - stamp, *latest["accel"], json.dumps(window, separators=(",", ":")),
        ]

    @staticmethod
    def _coordinates(points, index):
        if points is None:
            return ("", "")
        return tuple(f"{value:.3f}" if np.isfinite(value) else "" for value in points[index])

    def close(self):
        self.file.close()
        self.path.with_suffix(".active").unlink(missing_ok=True)
