"""Headless replay data for the local dashboard; shared tracker and CSV reader."""

from bisect import bisect_right
from collections import deque
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

from sensor_orientation import quaternion_to_euler

from pose_layout import BODY_CONNECTIONS, BODY_JOINTS
from replay_wireframe import load_frames, estimate_arm_velocity, active_check
from wireframe_csv import EMG_LIMBS, IMU_LOG_DEVICES, recorded_imu_placements


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def euler_angles(quaternion):
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        return None
    values = [number(value) for value in quaternion]
    if None in values or sum(value * value for value in values) < 1e-12:
        return None
    return quaternion_to_euler(*values)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def rms_series(samples, window=.25):
    """Same DC-removed RMS definition as sensors.get_emg_rms; ADC counts."""
    recent, result = deque(), []
    total = squares = 0.
    for stamp, value in sorted(samples):
        recent.append((stamp, value)); total += value; squares += value * value
        while recent and stamp - recent[0][0] > window:
            _, old = recent.popleft(); total -= old; squares -= old * old
        if len(recent) >= 5:
            mean = total / len(recent)
            result.append([stamp, math.sqrt(max(0., squares / len(recent) - mean * mean))])
    return result


class Recording:
    def __init__(self, path, sensor_path=None):
        self.path = Path(path)
        self.frames = load_frames(self.path)
        estimate_arm_velocity(self.frames)
        self.width, self.height = 640, 480
        self.origin = None
        self.extra = []
        self.euler = {limb: {} for limb in IMU_LOG_DEVICES.values()}
        self.accel = {limb: {} for limb in IMU_LOG_DEVICES.values()}
        self.anchors = {limb: {} for limb in IMU_LOG_DEVICES.values()}
        self.anchor_keys = {limb: set() for limb in IMU_LOG_DEVICES.values()}
        self.raw_emg = {limb: [] for limb in EMG_LIMBS}
        self.rms = {limb: [] for limb in EMG_LIMBS}
        self.warnings = []
        self.review_notice = ""
        self.scale_source = "Recorded color scales where available; otherwise relative to session peak RMS."
        with self.path.open(newline="", encoding="utf-8-sig") as file:
            for index, row in enumerate(csv.DictReader(file)):
                if index == 0:
                    imu_devices = recorded_imu_placements(row)
                elapsed = number(row.get("elapsed_s"))
                stamp = number(row.get("frame_monotonic_s"))
                if self.origin is None and stamp is not None:
                    self.origin = stamp - elapsed
                width, height = number(row.get("image_width_px")), number(row.get("image_height_px"))
                if width and height:
                    self.width, self.height = int(width), int(height)
                emg = {limb: number(row.get(f"{limb}_emg_rms")) for limb in EMG_LIMBS}
                scales = {limb: number(row.get(f"{limb}_emg_scale")) for limb in EMG_LIMBS}
                phases = {}
                for device, limb in imu_devices.items():
                    prefix = f"imu{device}_"
                    packets = json.loads(row.get(prefix + "samples_json") or "[]")
                    if not packets and row.get(prefix + "host_aligned_time"):
                        packets = [{"host_aligned_time": row[prefix + "host_aligned_time"],
                                    "device_timestamp_us": row.get(prefix + "device_timestamp_us"),
                                    "batch_index": row.get(prefix + "batch_index"),
                                    "sample_index": row.get(prefix + "sample_index"),
                                    "accel_m_s2": [row.get(prefix + f"accel_{axis}_m_s2") for axis in "xyz"]}]
                    for packet in packets:
                        when = number(packet.get("host_aligned_time"))
                        vector = [number(v) for v in packet.get("accel_m_s2", ())]
                        if when is None or len(vector) != 3 or None in vector or self.origin is None:
                            continue
                        identity = tuple(str(packet.get(k)) for k in ("device_timestamp_us", "batch_index", "sample_index"))
                        self.accel[limb][identity if "None" not in identity else when] = [when - self.origin, *vector]
                        angles = euler_angles(packet.get("quaternion"))
                        if angles is not None:
                            self.euler[limb][identity if "None" not in identity else when] = [when - self.origin, *angles]
                        if "None" not in identity and "" not in identity:
                            self.anchor_keys[limb].add(identity)
                        device_time = number(packet.get("device_timestamp_us"))
                        if device_time is not None:
                            self.anchors[limb][device_time / 1e6] = when
                    phase = json.loads(row.get(prefix + "phase_json") or "null")
                    if phase and self.origin is not None:
                        phases[limb] = {axis: {"average": info.get("average"), "phase": info.get("phase"),
                                              "events": [{**event, "time": event["time"] - self.origin}
                                                         for event in info.get("events", ())]}
                                        for axis, info in phase.items()}
                self.extra.append({"emg": emg, "scales": scales, "phases": phases})
        self.euler = {limb: sorted(values.values()) for limb, values in self.euler.items()}
        self.accel = {limb: sorted(values.values()) for limb, values in self.accel.items()}
        if sensor_path:
            self._merge_sensors(Path(sensor_path))
        # Recorded RMS is authoritative. Paired samples fill only missing values.
        rms_times = {limb: [point[0] for point in series] for limb, series in self.rms.items()}
        for frame, extra in zip(self.frames, self.extra):
            for limb in EMG_LIMBS:
                if extra["emg"][limb] is None and self.rms[limb]:
                    index = bisect_right(rms_times[limb], frame.elapsed) - 1
                    if index >= 0 and frame.elapsed - self.rms[limb][index][0] <= 1.:
                        extra["emg"][limb] = self.rms[limb][index][1]
        self.peak = {limb: max((extra["emg"][limb] for extra in self.extra if extra["emg"][limb] is not None), default=None)
                     for limb in EMG_LIMBS}
        self.frame_rms = {limb: [[frame.elapsed, extra["emg"][limb]] for frame, extra in zip(self.frames, self.extra)
                                if extra["emg"][limb] is not None] for limb in EMG_LIMBS}
        if not any(self.frame_rms.values()):
            self.warnings.append("This recording has no EMG RMS. Select its matching wearable CSV to recover synchronized data, or record a new session.")

    def _merge_sensors(self, path):
        if self.origin is None:
            self.warnings.append("No monotonic origin in this wireframe CSV; wearable alignment unavailable.")
            return
        anchor_times = {limb: sorted(points) for limb, points in self.anchors.items()}
        pending, seen, unsupported = {limb: [] for limb in EMG_LIMBS}, set(), set()
        verified = set()
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                limb = row.get("placement")
                key = tuple(str(row.get(k)) for k in ("timestamp_us", "batch_index", "sample_index"))
                if row.get("sensor") == "IMU" and key in self.anchor_keys.get(limb, ()):
                    verified.add(limb)
        duration = self.frames[-1].elapsed
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                limb, kind = row.get("placement"), row.get("sensor")
                if limb not in self.accel:
                    continue
                stamp = number(row.get("sample_monotonic_s"))
                device_time = number(row.get("timestamp_s"))
                if stamp is None and device_time is not None:
                    if limb not in verified:
                        unsupported.add(limb); continue
                    times = anchor_times[limb]
                    if not times:
                        unsupported.add(limb); continue
                    pos = max(0, min(len(times) - 1, bisect_right(times, device_time) - 1))
                    nearest = min(times[max(0, pos):pos + 2], key=lambda t: abs(t - device_time))
                    if abs(nearest - device_time) > 5.:
                        continue
                    # Interpolate clock offset from synchronized IMU packets in
                    # this recording. Never align unrelated files by wall-clock names.
                    offset = self.anchors[limb][nearest] - nearest
                    if pos + 1 < len(times) and times[pos] <= device_time <= times[pos + 1]:
                        a, b = times[pos:pos + 2]
                        weight = (device_time - a) / max(b - a, 1e-9)
                        offset = (1 - weight) * (self.anchors[limb][a] - a) + weight * (self.anchors[limb][b] - b)
                    stamp = device_time + offset
                if stamp is None or not -.25 <= stamp - self.origin <= duration + .25:
                    continue
                elapsed = stamp - self.origin
                key = (limb, kind, row.get("timestamp_us"), row.get("batch_index"), row.get("sample_index"))
                if key in seen:
                    continue
                seen.add(key)
                if kind == "SEMG" and limb in pending:
                    value = number(row.get("emg"))
                    if value is not None:
                        pending[limb].append([elapsed, value])
                elif kind == "IMU":
                    angles = euler_angles([number(row.get(axis)) for axis in ("qw", "qx", "qy", "qz")])
                    if angles is not None:
                        self.euler[limb].append([elapsed, *angles])
                    vector = [number(row.get(axis)) for axis in ("ax", "ay", "az")]
                    if None not in vector:
                        self.accel[limb].append([elapsed, *vector])
        self.accel = {limb: [list(point) for point in sorted(set(map(tuple, series)))] for limb, series in self.accel.items()}
        self.euler = {limb: [list(point) for point in sorted(set(map(tuple, series)))] for limb, series in self.euler.items()}
        for limb, values in pending.items():
            self.raw_emg[limb] = sorted(values)
            self.rms[limb] = rms_series(values)
        if not any(pending.values()):
            self.warnings.append("The paired wearable CSV has no EMG samples that can be aligned to this session.")
        if unsupported:
            self.warnings.append("Legacy wearable data lacks matching synchronized IMU packets for: " + ", ".join(sorted(unsupported)))

    def metadata(self):
        return {"name": self.path.name, "width": self.width, "height": self.height,
                "duration": self.frames[-1].elapsed, "frames": len(self.frames),
                "timeline": [[frame.number, frame.elapsed, frame.label] for frame in self.frames],
                "connections": [[BODY_JOINTS[a], BODY_JOINTS[b]] for a, b in BODY_CONNECTIONS],
                "sensors": {limb: {"acceleration": series, "euler": self.euler[limb],
                                   "rms": self.frame_rms.get(limb, []),
                                   "raw_emg": self.raw_emg.get(limb, [])}
                            for limb, series in self.accel.items()},
                "warnings": self.warnings, "scale_source": self.scale_source,
                "review_notice": self.review_notice}

    def keep_tracking(self):
        """Filter review only; retain source times for video and sensor alignment."""
        kept = [(frame, extra) for frame, extra in zip(self.frames, self.extra)
                if not frame.calibrating and frame.label == "good"
                and any(joint.position is not None for joint in frame.joints.values())]
        if not kept:
            self.review_notice = "No tracked frames after calibration. Showing the original recording."
            return
        removed = len(self.frames) - len(kept)
        self.frames, self.extra = map(list, zip(*kept))
        self.warnings.append(f"Skipped {removed} calibration/untracked frames in the wireframe. Wireframe times refer to the original recording.")

    def chunk(self, start, count):
        result = []
        for index in range(start, min(start + count, len(self.frames))):
            frame, extra = self.frames[index], self.extra[index]
            joints = {}
            for name, joint in frame.joints.items():
                item = asdict(joint)
                item["drawn"] = joint.drawn_position
                item["rejected"] = joint.rejected
                item["short"] = joint.accepted_short
                if joint.check is not None:
                    item["active_mode"], item["active_check"] = active_check(frame, joint, joint.check)
                joints[name] = item
            emg = {limb: {"rms": extra["emg"][limb],
                          "scale": extra["scales"][limb] or max(self.peak[limb] or 0., 1.)}
                   for limb in EMG_LIMBS}
            result.append({"index": index, "number": frame.number, "time": frame.elapsed,
                           "label": frame.label, "calibrating": frame.calibrating,
                           "center": frame.last_good_center, "joints": joints, "emg": emg,
                           "phases": extra["phases"]})
        return clean(result)
