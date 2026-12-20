"""Compare camera and wearable motion on the same time axis."""

from bisect import bisect_left
import csv
import math
from dataclasses import dataclass
from statistics import median

import numpy as np

from held_pose_alignment import rotation, unit
from wearable_layout import DEVICE_BY_LIMB

LIMB = "left_forearm"
DEVICE = DEVICE_BY_LIMB[LIMB]
DOWN_DEG = 35
MIN_APEX_DEG = 130
APEX_BAND_DEG = 3
CROSSING_DEG = 90
MAX_IMU_BRACKET_S = .030
MAX_SAMPLE_GAP_S = .25
MAX_EVENT_OFFSET_S = .75
BASELINE_S = 1.0
UP = np.array([0., 0., 1.])


@dataclass(frozen=True)
class Reading:
    time: float
    angle: float
    frame: int | None = None
    mapped_imu_s: float | None = None
    probe_uncertainty_ms: float | None = None


@dataclass(frozen=True)
class Crossing:
    time: float
    bracket_ms: float


@dataclass(frozen=True)
class Apex:
    reading: Reading
    band_ms: float
    rising: Crossing | None
    falling: Crossing | None


@dataclass(frozen=True)
class MotionReport:
    camera: list[Reading]
    imu: list[Reading]
    camera_events: list[Apex]
    imu_events: list[Apex]


def horizontal_crossing(readings, angles, indices, *, rising):
    """Interpolate the horizontal crossing nearest the top of a sweep."""
    for i in indices:
        a, b = angles[i], angles[i + 1]
        crosses = a < CROSSING_DEG <= b if rising else b <= CROSSING_DEG < a
        if crosses:
            fraction = (CROSSING_DEG - a) / (b - a)
            gap = readings[i + 1].time - readings[i].time
            return Crossing(readings[i].time + fraction * gap, gap * 1000)
    return None


def interpolate_imu_angle(readings, times, pose_time):
    """Evaluate IMU elevation at a CV timestamp using a tight sample bracket."""
    i = bisect_left(times, pose_time)
    if i < len(times) and times[i] == pose_time:
        return readings[i].angle, 0.
    if not 0 < i < len(times):
        return None, None
    before, after = readings[i - 1], readings[i]
    gap = after.time - before.time
    if gap > MAX_IMU_BRACKET_S:
        return None, gap * 1000
    fraction = (pose_time - before.time) / gap
    return before.angle + fraction * (after.angle - before.angle), gap * 1000


def find_apexes(readings):
    """Find one peak per completed down-up-down stroke, ignoring single-point spikes."""
    if len(readings) < 3:
        return []
    angles = [r.angle for r in readings]
    filtered = [angles[0], *(median(angles[i - 1:i + 2])
                             for i in range(1, len(angles) - 1)), angles[-1]]
    events, stroke = [], []
    armed = False
    for i, angle in enumerate(filtered):
        if i and readings[i].time - readings[i - 1].time > MAX_SAMPLE_GAP_S:
            stroke.clear()
            armed = False
        if angle > DOWN_DEG:
            if armed:
                stroke.append(i)
            continue
        if stroke:
            peak = max(range(len(stroke)), key=lambda j: filtered[stroke[j]])
            threshold = filtered[stroke[peak]] - APEX_BAND_DEG
            if filtered[stroke[peak]] >= MIN_APEX_DEG:
                left = right = peak
                while left > 0 and filtered[stroke[left - 1]] >= threshold:
                    left -= 1
                while right + 1 < len(stroke) and filtered[stroke[right + 1]] >= threshold:
                    right += 1
                begin, end = readings[stroke[left]].time, readings[stroke[right]].time
                center = (begin + end) / 2
                best = min(stroke[left:right + 1], key=lambda k: abs(readings[k].time - center))
                top = stroke[peak]
                rising = horizontal_crossing(readings, filtered,
                                             range(top - 1, stroke[0] - 2, -1), rising=True)
                falling = horizontal_crossing(readings, filtered,
                                              range(top, i), rising=False)
                events.append(Apex(readings[best], (end - begin) * 1000, rising, falling))
            stroke.clear()
        armed = True
    return events


class ForearmTiming:
    def __init__(self):
        self.camera = {}
        self.imu = {}
        self.axis = None
        self.baseline = []
        self.last_pose_time = -math.inf

    def observe(self, pose, pose_time, frame_number, image_size, mapped, samples,
                probe_uncertainty_ms=None):
        for sample in samples:
            if not sample["clock_ready"]:
                continue
            key = sample["received_monotonic"], sample["device_timestamp_us"]
            if key in self.imu:
                self.imu[key] = (sample["host_aligned_time"], self.imu[key][1])
                continue
            q = np.asarray(sample["quaternion"])
            if q.shape == (4,) and .8 <= np.linalg.norm(q) <= 1.2:
                self.imu[key] = (sample["host_aligned_time"], rotation(unit(q)))

        if not pose.pose_landmarks or pose_time <= self.last_pose_time:
            return
        self.last_pose_time = pose_time
        shoulder, wrist = (pose.pose_landmarks[0][i] for i in (11, 15))
        if any((joint.visibility or 0) < .65 for joint in (shoulder, wrist)):
            return
        width, height = image_size
        direction = unit(np.array([(wrist.x - shoulder.x) * width,
                                   (wrist.y - shoulder.y) * height]))
        if direction is None:
            return
        angle = math.degrees(math.acos(np.clip(direction[1], -1., 1.)))
        if self.axis is None:
            if (angle > DOWN_DEG or self.baseline
                    and pose_time - self.baseline[-1] > MAX_SAMPLE_GAP_S):
                self.baseline.clear()
            if angle > DOWN_DEG:
                return
            self.baseline.append(pose_time)
            if pose_time - self.baseline[0] < BASELINE_S:
                return
            # Express gravity in the sensor's own axes while the arm points
            # down. This learns the arm direction for any fixed mounting.
            still = [matrix.T @ -UP for t, matrix in self.imu.values()
                     if self.baseline[0] <= t <= pose_time]
            if len(still) < 20:
                self.baseline = [pose_time]
                return
            average = np.mean(still, axis=0)
            if np.linalg.norm(average) < .99:
                self.baseline = [pose_time]
                return
            self.axis = unit(average)
            print("Forearm ready. Sweep your straight left arm out to the side and straight "
                  "overhead, then reverse without pausing and return it to your side. "
                  "Repeat three times.", flush=True)
        mapped_time = mapped["host_aligned_time"] if mapped and mapped["clock_ready"] else None
        self.camera[pose_time] = Reading(pose_time, angle, frame_number, mapped_time,
                                         probe_uncertainty_ms)

    def report(self, path, start):
        camera_readings = sorted(self.camera.values(), key=lambda r: r.time)
        camera = find_apexes(camera_readings)
        imu_readings = []
        if self.axis is not None:
            for t, matrix in sorted(self.imu.values(), key=lambda item: item[0]):
                if t >= camera_readings[0].time:
                    vertical = (matrix @ self.axis) @ -UP
                    angle = math.degrees(math.acos(np.clip(vertical, -1., 1.)))
                    imu_readings.append(Reading(t, angle))
        imu = find_apexes(imu_readings)
        stem = path.stem.removesuffix("_apex")
        self.write_trace(path.with_name(f"{stem}_trace.csv"),
                         start, camera_readings, imu_readings)
        crossings_path = path.with_name(f"{stem}_crossings.csv")
        paired = 0
        offsets = {"up": [], "down": []}
        with (path.open("w", newline="") as output,
              crossings_path.open("w", newline="") as crossing_output):
            crossing_writer = csv.writer(crossing_output)
            crossing_writer.writerow(("rep", "direction", "cv_horizontal_s", "imu_horizontal_s",
                                      "imu_minus_cv_ms", "imu_angle_at_cv_crossing_deg",
                                      "imu_bracket_at_cv_ms", "cv_crossing_bracket_ms",
                                      "imu_crossing_bracket_ms"))
            imu_times = [reading.time for reading in imu_readings]
            writer = csv.writer(output)
            writer.writerow(("rep", "cv_result_frame", "cv_apex_s", "imu_apex_s",
                             "imu_apex_minus_cv_ms", "mapped_imu_s", "mapped_imu_minus_cv_ms",
                             "mapped_imu_minus_apex_ms", "cv_apex_band_ms", "imu_apex_band_ms"))
            for rep, event in enumerate(camera, start=1):
                cv = event.reading
                closest = min(imu, key=lambda e: abs(e.reading.time - cv.time), default=None)
                if (closest is None or abs(closest.reading.time - cv.time) > MAX_EVENT_OFFSET_S
                        or min(camera, key=lambda e: abs(e.reading.time - closest.reading.time)) != event):
                    closest = None
                stamp = closest.reading.time if closest else None
                offset_ms = None if stamp is None else (stamp - cv.time) * 1000
                mapped_error = (None if cv.mapped_imu_s is None or stamp is None
                                else (cv.mapped_imu_s - stamp) * 1000)
                writer.writerow((rep, cv.frame, cv.time - start,
                                 None if stamp is None else stamp - start, offset_ms,
                                 None if cv.mapped_imu_s is None else cv.mapped_imu_s - start,
                                 None if cv.mapped_imu_s is None else (cv.mapped_imu_s - cv.time) * 1000,
                                 mapped_error, event.band_ms, closest.band_ms if closest else None))
                for direction, field in (("up", "rising"), ("down", "falling")):
                    cv_crossing = getattr(event, field)
                    imu_crossing = getattr(closest, field) if closest else None
                    offset = None
                    angle, bracket = None, None
                    if cv_crossing is not None:
                        angle, bracket = interpolate_imu_angle(imu_readings, imu_times, cv_crossing.time)
                        if imu_crossing is not None:
                            offset = (imu_crossing.time - cv_crossing.time) * 1000
                            offsets[direction].append(offset)
                    crossing_writer.writerow((rep, direction,
                                              None if cv_crossing is None else cv_crossing.time - start,
                                              None if imu_crossing is None else imu_crossing.time - start,
                                              offset, angle, bracket,
                                              cv_crossing.bracket_ms if cv_crossing else None,
                                              imu_crossing.bracket_ms if imu_crossing else None))
                if closest is None:
                    continue
                paired += 1
                mapped = "no mapped sample" if mapped_error is None else f"mapped vs IMU apex {mapped_error:+.1f} ms"
                print(f"Sweep {rep}, CV result frame {cv.frame}, IMU vs CV apex {offset_ms:+.1f} ms, {mapped}.")
        print(f"Forearm test matched {paired} peaks ({len(camera)} CV, {len(imu)} IMU). {path}")
        for direction, values in offsets.items():
            if values:
                print(f"Horizontal crossing {direction}, median IMU vs CV {median(values):+.1f} ms "
                      f"across {len(values)} sweeps.")
        print(f"Horizontal crossing report {crossings_path}")
        return MotionReport(camera_readings, imu_readings, camera, imu)

    def write_trace(self, path, start, camera, imu):
        times = [reading.time for reading in imu]
        with path.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("cv_result_frame", "pose_s", "cv_angle_deg", "imu_angle_at_pose_deg",
                             "imu_minus_cv_deg", "imu_bracket_ms", "mapped_imu_minus_pose_ms",
                             "probe_uncertainty_ms"))
            for pose in camera:
                angle, bracket = interpolate_imu_angle(imu, times, pose.time)
                writer.writerow((pose.frame, pose.time - start, pose.angle, angle,
                                 None if angle is None else angle - pose.angle, bracket,
                                 None if pose.mapped_imu_s is None
                                 else (pose.mapped_imu_s - pose.time) * 1000,
                                 pose.probe_uncertainty_ms))
