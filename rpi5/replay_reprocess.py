"""Run an archived recording through the current wireframe tracker."""

import csv
from dataclasses import replace
from itertools import chain
import json
from pathlib import Path
from types import SimpleNamespace

from arm_acceleration import ArmAcceleration
from pose_layout import BODY_JOINTS
from wireframe_csv import WireframeCSV, EMG_LIMBS, recorded_imu_placements
from wireframe_validation import HISTORY_WINDOW_S, WireframeValidator


def recorded_landmarks(row, width, height):
    points = [SimpleNamespace(x=0.0, y=0.0) for _ in range(33)]
    for index, joint in BODY_JOINTS.items():
        x, y = row.get(f"{joint}_x"), row.get(f"{joint}_y")
        if not x or not y:
            return ()
        points[index] = SimpleNamespace(x=float(x) / width, y=float(y) / height,
                                        visibility=float(row.get(f"{joint}_visibility") or 1),
                                        presence=float(row.get(f"{joint}_presence") or 1))
    return points


def recorded_imu(row, imu_devices):
    return {
        limb: [
            {**packet, "clock_ready": True, "accel": packet["accel_m_s2"]}
            for packet in json.loads(row.get(f"imu{device}_samples_json") or "[]")
        ]
        for device, limb in imu_devices.items()
    }


def reprocess_recording(source, destination, width, height):
    arm_imu = ArmAcceleration()
    pending = []
    frame_numbers = {}

    def capture(frame, *args, **diagnostics):
        pending.append((frame, args, diagnostics))

    validator = WireframeValidator(arm_imu=arm_imu, log_frame=capture)
    output = None
    previous = None
    complete = False
    saw_ready = False
    try:
        with Path(source).open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            first_row = next(reader, None)
            if first_row is None:
                raise ValueError("The recording has no frames to reprocess.")
            imu_devices = recorded_imu_placements(first_row)
            required = {"frame_number", "frame_monotonic_s", "pose_monotonic_s"}
            required.update(f"imu{device}_samples_json" for device, limb in imu_devices.items()
                            if limb in ("left_forearm", "right_forearm"))
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Reprocessing requires raw landmarks, camera timestamps, and synchronized IMU logs.")
            output = WireframeCSV(
                output_path=destination, average_window_s=HISTORY_WINDOW_S, imu_devices=imu_devices,
            )
            previous_stage = ""
            for row in chain((first_row,), reader):
                number = int(row["frame_number"])
                stamp = float(row["frame_monotonic_s"])
                pose_time = float(row["pose_monotonic_s"] or stamp)
                stage = row.get("imu_stage", "")
                if stage == "baseline" and previous_stage not in ("", "baseline"):
                    arm_imu = ArmAcceleration()
                    validator.restart_calibration(arm_imu)
                previous_stage = stage
                samples = recorded_imu(row, imu_devices)
                landmarks = recorded_landmarks(row, width, height)
                validator.update(landmarks, pose_time, stamp, width, height, imu_samples=samples,
                                 emg_rms={limb: float(row[f"{limb}_emg_rms"]) for limb in EMG_LIMBS
                                          if row.get(f"{limb}_emg_rms")},
                                 emg_scales={limb: float(row[f"{limb}_emg_scale"]) for limb in EMG_LIMBS
                                             if row.get(f"{limb}_emg_scale")})
                saw_ready |= arm_imu.ready
                if pending:
                    previous = pending.pop()
                    frame_numbers[previous[0].number] = number
                if previous is None:
                    continue
                frame, args, diagnostics = previous
                # When the model repeats a pose, the player still keeps its original CSV row.
                frame = replace(
                    frame, number=number, time=stamp,
                    window_start_number=frame_numbers.get(frame.window_start_number, number),
                )
                output.write(frame, *args, **{
                    **diagnostics,
                    "pose_time": pose_time if landmarks else None,
                    "imu_samples": samples, "landmarks": landmarks,
                    "emg_rms": {limb: float(row[f"{limb}_emg_rms"]) for limb in EMG_LIMBS if row.get(f"{limb}_emg_rms")},
                    "emg_scales": {limb: float(row[f"{limb}_emg_scale"]) for limb in EMG_LIMBS if row.get(f"{limb}_emg_scale")},
                })
        if previous is None:
            raise ValueError("The recording has no frames to reprocess.")
        if not saw_ready:
            raise ValueError("This recording did not complete camera and IMU calibration during reprocessing.")
        complete = True
    finally:
        if output is not None:
            output.close()
            if not complete:
                output.path.unlink(missing_ok=True)
    return output.path
