"""Camera-supervised calibration and short-horizon prediction for the forearm IMUs."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from imu_phase import PHASE_MIN_PEAK_M_S2, WaveformMonitor
from wearable_layout import IMU_NUMBER_BY_LIMB
from held_pose_alignment import unit

FOREARM_IMUS = {
    "left_forearm": (11, 13, 15),
    "right_forearm": (12, 14, 16),
}
REPETITIONS = 3
CALIBRATION_PACKET_GRACE_S = 0.30
CALIBRATION_CAMERA_GAP_S = 0.25
MAX_SAMPLE_AGE_S = 0.10
IMU_COAST_MAX_AGE_S = 1.0
MOTION_WINDOW_S = 0.12
MOTION_HOLD_S = 0.18
TRAINING_SPAN_S = 0.18
MIN_MOTION_M_S2 = 0.7
IMU_FOREARM_FRACTION = 1 / 3
TURN_HOLD_S = 0.14
PHASE_TURN_MAX_PEAK_AGE_S = 0.25


@dataclass
class ArmMotion:
    moving: bool
    acceleration: np.ndarray | None
    coasting: bool = False
    turning: bool = False
    turn_direction: int = 0
    velocity: np.ndarray | None = None


def endpoint_vectors(values):
    mount, forearm = np.moveaxis(values.reshape(*values.shape[:-1], 2, 2), -2, 0)
    return np.stack((
        mount - IMU_FOREARM_FRACTION * forearm,
        mount + (1 - IMU_FOREARM_FRACTION) * forearm,
    ), axis=-2)


def synchronized_acceleration_packets(samples, pose_time):
    packets = []
    for sample in samples:
        if not sample.get("clock_ready"):
            continue
        stamp = sample["host_aligned_time"]
        accel = np.asarray(sample.get("accel", ()), dtype=float)
        if stamp <= pose_time and accel.shape == (3,) and np.all(np.isfinite(accel)):
            packets.append(sample)
    return sorted(packets, key=lambda sample: sample["host_aligned_time"])


def acceleration_samples(samples, pose_time):
    return [(sample["host_aligned_time"], np.asarray(sample["accel"], dtype=float))
            for sample in synchronized_acceleration_packets(samples, pose_time)]


def recent_features(samples, pose_time, baseline):
    if not samples or pose_time - samples[-1][0] > MAX_SAMPLE_AGE_S:
        return None
    latest_time, latest = samples[-1]
    recent = [accel for stamp, accel in samples if latest_time - stamp <= MOTION_WINDOW_S]
    if len(recent) < 2:
        return None
    change = latest - recent[0]
    activity = max(np.linalg.norm(latest - accel) for accel in recent)
    return np.r_[latest - baseline, change], activity


class ArmAcceleration:
    def __init__(self, sweep_calibration=None):
        self.stage = "baseline"
        self._baseline_start = None
        self._baseline_samples = {limb: {} for limb in FOREARM_IMUS}
        self.baseline = {}
        self.motion_threshold = {}
        self._last_motion = dict.fromkeys(FOREARM_IMUS, float("-inf"))
        self._last_pose = float("-inf")
        self._guide_width = None
        self.repetitions = 0
        self._endpoint = 0
        self._endpoint_frames = 0
        self._calibration_seen = dict.fromkeys(FOREARM_IMUS, float("-inf"))
        self._observations = {limb: deque() for limb in FOREARM_IMUS}
        self._training = {limb: deque(maxlen=2000) for limb in FOREARM_IMUS}
        self._models = {}
        self.quaternion_sweeps={limb:deque(maxlen=600) for limb in FOREARM_IMUS}
        self._quaternion_seen=dict.fromkeys(FOREARM_IMUS,float("-inf"))
        self._velocity_training = {limb: deque(maxlen=2000) for limb in FOREARM_IMUS}
        self._velocity_models = {}
        self._last_hints = {}
        self._waveforms = {}
        self._phase_turns = {}
        self._latest_peaks = {}
        self._sweep_camera = {limb: [] for limb in FOREARM_IMUS}
        self._sweep_peaks = {limb: [] for limb in FOREARM_IMUS}
        self._y_polarity = dict.fromkeys(FOREARM_IMUS, 1)
        self._reuse_sweeps = sweep_calibration is not None
        if self._reuse_sweeps:
            self._load_sweeps(sweep_calibration)

    def export_sweeps(self):
        """Return the learned models and turn polarity, excluding the live baseline."""
        return {
            "acceleration": {limb: [array.tolist() for array in model]
                             for limb, model in self._models.items() if model is not None},
            "velocity": {limb: [array.tolist() for array in model]
                         for limb, model in self._velocity_models.items()},
            "y_polarity": self._y_polarity.copy(),
        }

    def _load_sweeps(self, data):
        polarity = data["y_polarity"]
        if set(polarity) != set(FOREARM_IMUS) or any(value not in (-1, 1) for value in polarity.values()):
            raise ValueError("invalid arm sweep turn polarity")
        self._y_polarity.update(polarity)
        for kind, models in (("acceleration", self._models), ("velocity", self._velocity_models)):
            for limb, model in data[kind].items():
                arrays = tuple(np.asarray(value, dtype=float) for value in model)
                center, scale, *coefficients = arrays
                if kind == "acceleration":
                    shapes_valid = [value.shape for value in coefficients] == [(6, 4)]
                else:
                    shapes_valid = (len(coefficients) == 2 and coefficients[0].ndim == 2
                                    and coefficients[0].shape[1] == 6
                                    and 9 <= len(coefficients[0]) <= 2000
                                    and coefficients[1].shape == (len(coefficients[0]), 2, 2))
                if (limb not in FOREARM_IMUS or center.shape != (6,) or scale.shape != (6,)
                        or not shapes_valid or not all(np.isfinite(value).all() for value in arrays)
                        or np.any(scale <= 0)):
                    raise ValueError(f"invalid {kind} sweep model for {limb}")
                models[limb] = arrays

    @property
    def guiding(self):
        return self.stage in ("overhead", "forward")

    @property
    def ready(self):
        return self.stage == "ready"

    @property
    def instructions(self):
        if self.stage == "baseline":
            left = IMU_NUMBER_BY_LIMB["left_forearm"]
            right = IMU_NUMBER_BY_LIMB["right_forearm"]
            return (
                "Stand still, arms at sides",
                f"Hold for 2 seconds with forearm IMUs {left} and {right} connected",
                "Mount inside each forearm, 1/3 of the way from elbow to wrist",
            )
        if self.stage == "overhead":
            return (f"Overhead sweeps: {self.repetitions}/{REPETITIONS}",
                    ("Start with both arms down", "Sweep both arms overhead", "Bring both arms down")[self._endpoint])
        if self.stage == "forward":
            return (f"Forward sweeps: {self.repetitions}/{REPETITIONS}",
                    ("Arms straight out to sides, palms down", "Sweep both hands together in front",
                     "Sweep both arms back out to the sides")[self._endpoint])
        return ()

    def baseline_diagnostics(self, pose_time, samples):
        details = []
        for limb, values in self._baseline_samples.items():
            span = max(values) - min(values) if values else 0.0
            age = f"{pose_time - max(values):.3f}s" if values else "missing"
            packets = samples.get(limb, ())
            synced = sum(bool(packet.get("clock_ready")) for packet in packets)
            details.append(f"{limb}: {len(values)}/8 samples, span {span:.2f}/1.0s, "
                           f"age {age} (max {MAX_SAMPLE_AGE_S:.2f}s), "
                           f"incoming {len(packets)}, clock-ready {synced}")
        return " | ".join(details)

    def observe_baseline(self, samples, pose_time, started, hold_seconds):
        if self.stage != "baseline":
            return True
        if started != self._baseline_start:
            self._baseline_start = started
            for values in self._baseline_samples.values():
                values.clear()
        cutoff = max(started, pose_time - hold_seconds - MAX_SAMPLE_AGE_S)
        for limb, values in self._baseline_samples.items():
            for stamp in list(values):
                if stamp < cutoff:
                    del values[stamp]
            for stamp, accel in acceleration_samples(samples.get(limb, ()), pose_time):
                if stamp >= cutoff:
                    values[stamp] = accel
        if pose_time - started < hold_seconds:
            return False
        for values in self._baseline_samples.values():
            if len(values) < 8 or max(values) - min(values) < 1.0 or pose_time - max(values) > MAX_SAMPLE_AGE_S:
                return False
        for limb, values in self._baseline_samples.items():
            readings = np.array([values[stamp] for stamp in sorted(values)])
            self.baseline[limb] = np.median(readings, axis=0)
            noise = np.linalg.norm(readings - self.baseline[limb], axis=1)
            self.motion_threshold[limb] = max(MIN_MOTION_M_S2, 3 * float(np.quantile(noise, 0.9)))
        self._waveforms = {limb: WaveformMonitor(baseline) for limb, baseline in self.baseline.items()}
        self.stage = "ready" if self._reuse_sweeps else "overhead"
        return True

    def accept_shared_baseline(self, hold):
        """Derive validator motion baselines from the jointly accepted packet set."""
        self._baseline_start=hold['started']
        for limb in self._baseline_samples:
            packets=hold['imu_samples'][limb]
            values={p['host_aligned_time']:np.asarray(p['accel'],float) for p in packets}
            self._baseline_samples[limb]=values
            readings=np.asarray(list(values.values()))
            self.baseline[limb]=np.median(readings,axis=0)
            noise=np.linalg.norm(readings-self.baseline[limb],axis=1)
            self.motion_threshold[limb]=max(MIN_MOTION_M_S2,3*float(np.quantile(noise,.9)))
        self._waveforms={limb:WaveformMonitor(baseline) for limb,baseline in self.baseline.items()}
        self.stage = "ready" if self._reuse_sweeps else "overhead"

    def observe_sweeps(self, xy, pose_time, samples, shoulder_width, *, landmarks=None):
        """Confirm camera endpoints independently of asynchronous IMU batches."""
        if not self.guiding or pose_time <= self._last_pose:
            return
        if pose_time - self._last_pose > CALIBRATION_CAMERA_GAP_S:
            self._endpoint_frames = 0
        self._last_pose = pose_time
        self._update_waveforms(samples, pose_time)
        if landmarks is not None:
            for limb,(_,elbow,wrist) in FOREARM_IMUS.items():
                if any(min(float(getattr(landmarks[i],'visibility',0.) or 0.),
                           float(getattr(landmarks[i],'presence',1.) or 0.))<.8 for i in (elbow,wrist)):
                    continue
                ray=np.asarray(xy[wrist])-np.asarray(xy[elbow])
                if np.linalg.norm(ray)<.18*shoulder_width:
                    continue
                packets=[p for p in samples.get(limb,()) if p.get('clock_ready')
                         and p.get('host_aligned_time') is not None
                         and abs(p['host_aligned_time']-pose_time)<=.04]
                packet=min(packets,key=lambda p:abs(p['host_aligned_time']-pose_time),default=None)
                if packet is None or packet['host_aligned_time']<=self._quaternion_seen[limb]:
                    continue
                q=np.asarray(packet.get('quaternion',()),float)
                if q.shape!=(4,) or not np.all(np.isfinite(q)) or not .8<=np.linalg.norm(q)<=1.2:
                    continue
                self._quaternion_seen[limb]=packet['host_aligned_time']
                bucket=self.quaternion_sweeps[limb]
                same_stage=[o for o in bucket if o['stage']==self.stage]
                if len(same_stage)>=300:
                    bucket.remove(same_stage[0])  # Keep evidence from both stages.
                self.quaternion_sweeps[limb].append(dict(time=pose_time,quaternion=unit(q).tolist(),
                                                       camera_direction=unit(ray).tolist(),stage=self.stage))
        if self.stage == "overhead":
            for limb, (_, _, wrist) in FOREARM_IMUS.items():
                self._sweep_camera[limb].append((pose_time, float(xy[wrist, 1])))
        features = self._features(samples, pose_time)
        if self._guide_width is None:
            self._guide_width = max(shoulder_width, 1.0)
        width = self._guide_width
        for limb, (_, elbow, wrist) in FOREARM_IMUS.items():
            if limb not in features:
                # Preserve the camera endpoint count, not stale training features.
                self._observations[limb].clear()
                continue
            packets = acceleration_samples(samples.get(limb, ()), pose_time)
            self._calibration_seen[limb] = max(self._calibration_seen[limb], packets[-1][0])
            forearm = xy[wrist] - xy[elbow]
            mount = xy[elbow] + IMU_FOREARM_FRACTION * forearm
            self._observe_training(limb, pose_time, np.stack((mount, forearm)) / width, *features[limb])
        if self._endpoint_reached(xy, width):
            self._endpoint_frames += 1
        else:
            self._endpoint_frames = 0
        if self._endpoint_frames < 2:
            return
        if any(not 0 <= pose_time - stamp <= CALIBRATION_PACKET_GRACE_S
               for stamp in self._calibration_seen.values()):
            return  # No progress through a real disconnect; keep a valid camera hold.

        self._endpoint_frames = 0
        if self._endpoint < 2:
            self._endpoint += 1
            return
        self.repetitions += 1
        self._endpoint = 1  # The ending posture is also the next starting posture.
        if self.repetitions < REPETITIONS:
            return
        if self.stage == "overhead":
            self._learn_turn_polarity()
            self.stage, self._endpoint, self.repetitions = "forward", 0, 0
            for observations in self._observations.values():
                observations.clear()
        else:
            for limb, training in self._training.items():
                self._models[limb] = self._fit(training)
                training = self._velocity_training[limb]
                if len(training) >= 9:
                    features = np.stack([sample[0] for sample in training])
                    center = features.mean(axis=0)
                    scale = np.maximum(features.std(axis=0), 0.5)
                    self._velocity_models[limb] = (
                        center, scale, (features - center) / scale,
                        np.stack([sample[1] for sample in training]),
                    )
            self.stage = "ready"

    def _endpoint_reached(self, xy, width):
        shoulders = xy[[11, 12]]
        elbows = xy[[13, 14]]
        wrists = xy[[15, 16]]
        if self.stage == "overhead":
            clearance = wrists[:, 1] - shoulders[:, 1]
            return bool(np.all(clearance < -0.4 * width) if self._endpoint == 1
                        else np.all(clearance > 0.6 * width))
        if np.any(np.abs(wrists[:, 1] - shoulders[:, 1]) > 0.45 * width):
            return False
        if self._endpoint == 1:
            return bool(np.linalg.norm(wrists[0] - wrists[1]) <= 0.55 * width)
        center = shoulders[:, 0].mean()
        outward = np.sign(shoulders[:, 0] - center)
        return bool(np.all(outward * (wrists[:, 0] - shoulders[:, 0]) > 0.55 * width)
                    and np.all(np.abs(elbows[:, 1] - shoulders[:, 1]) < 0.35 * width))

    def _features(self, samples, pose_time):
        features = {}
        for limb in FOREARM_IMUS:
            result = recent_features(
                acceleration_samples(samples.get(limb, ()), pose_time), pose_time, self.baseline[limb],
            )
            if result is not None:
                features[limb] = result
        return features

    def _observe_training(self, limb, pose_time, points, features, activity):
        observations = self._observations[limb]
        if observations and pose_time - observations[-1][0] > MAX_SAMPLE_AGE_S:
            observations.clear()
        observations.append((pose_time, points.reshape(4), features, activity))
        while len(observations) >= 5 and pose_time - observations[0][0] >= TRAINING_SPAN_S:
            center_time, _, center_features, center_activity = observations[len(observations) // 2]
            times = np.array([sample[0] - center_time for sample in observations])
            design = np.column_stack((np.ones(len(times)), times, 0.5 * times**2))
            values = np.array([sample[1] for sample in observations])
            coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
            moving = center_activity > self.motion_threshold[limb] or np.max(np.abs(coefficients[1])) > 0.25
            if moving and np.max(np.abs(design @ coefficients - values)) < 0.12:
                self._training[limb].append((center_features, np.clip(coefficients[2], -40, 40)))
                if self.stage == "overhead":
                    self._velocity_training[limb].append((center_features, endpoint_vectors(coefficients[1])))
            observations.popleft()

    def _calibrated_velocity(self, limb, features, width):
        """Vertical velocity supported by similar camera-labeled overhead sweeps."""
        model = self._velocity_models.get(limb)
        if model is None:
            return (None, None)
        center, scale, examples, velocities = model
        distance = np.linalg.norm(examples - (features - center) / scale, axis=1)
        nearest = np.argsort(distance)[:9]
        # Refuse extrapolation outside the calibration feature distribution.
        if distance[nearest[0]] > 4.0:
            return (None, None)
        result = []
        weights = np.exp(-0.5 * (distance[nearest] ** 2 - distance[nearest[0]] ** 2))
        for endpoint in range(2):
            speeds = velocities[nearest, endpoint, 1]
            positive = weights[speeds > .35].sum()
            negative = weights[speeds < -.35].sum()
            direction = 1 if positive > negative else -1
            agree = speeds * direction > .35
            confidence = weights[agree].sum() / weights.sum()
            required = 7 if len(examples) >= 16 else 2
            if confidence < .8 or np.count_nonzero(agree) < required:
                result.append(None)
            else:
                speed = np.average(speeds[agree], weights=weights[agree])
                result.append(np.array([0., speed * width]))
        return result

    @staticmethod
    def _fit(training):
        if len(training) < 16:
            return None
        features = np.stack([sample[0] for sample in training])
        targets = np.stack([sample[1] for sample in training])
        center = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 0.5)
        design = (features - center) / scale
        # Ridge regularization limits extrapolation when a sensor axis varies little.
        weights = np.linalg.solve(design.T @ design + 8 * np.eye(design.shape[1]), design.T @ targets)
        return center, scale, weights

    def phase_snapshot(self):
        return {limb: monitor.snapshot() for limb, monitor in self._waveforms.items()}

    def _update_waveforms(self, samples, pose_time):
        for limb, monitor in self._waveforms.items():
            for axis, event in monitor.update(acceleration_samples(samples.get(limb, ()), pose_time)):
                if axis != "Y":
                    continue
                if event["kind"] in ("first peak", "inverse peak"):
                    self._latest_peaks[limb] = event
                    if self.stage == "overhead":
                        self._sweep_peaks[limb].append(event)
                    peak = event
                elif event["kind"] == "midpoint crossing":
                    peak = self._latest_peaks.get(limb)
                    if peak is None or peak["sign"] == event["sign"] or (
                        abs(peak["value"] - event["value"]) < PHASE_MIN_PEAK_M_S2
                    ):
                        continue
                else:
                    continue
                if self.ready and 0 <= pose_time - peak["time"] <= PHASE_TURN_MAX_PEAK_AGE_S:
                    direction = int(peak["sign"] * self._y_polarity[limb])
                    self._phase_turns[limb] = (pose_time + TURN_HOLD_S, direction)

    def _learn_turn_polarity(self):
        """Match overhead accelerometer extremes to camera motion through the apex."""
        for limb, camera in self._sweep_camera.items():
            votes = {1: [], -1: []}
            for peak in self._sweep_peaks[limb]:
                stamp = peak["time"]
                before = [(t, y) for t, y in camera if stamp - .25 <= t <= stamp - .04]
                after = [(t, y) for t, y in camera if stamp + .04 <= t <= stamp + .25]
                if len(before) < 2 or len(after) < 2:
                    continue
                speeds = [(points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])
                          for points in (before, after)]
                if speeds[0] * speeds[1] < 0 and min(map(abs, speeds)) >= 40:
                    votes[peak["sign"]].append(peak["sign"] * (1 if speeds[1] > 0 else -1))
            # Keep the mounting polarity unless calibration corroborates both directions.
            positive, negative = votes[1], votes[-1]
            if len(positive) >= 2 and len(negative) >= 2:
                if all(sum(group) <= -(2 / 3) * len(group) for group in (positive, negative)):
                    self._y_polarity[limb] = -1
                elif all(sum(group) >= (2 / 3) * len(group) for group in (positive, negative)):
                    self._y_polarity[limb] = 1

    def _phase_direction(self, limb, pose_time):
        until, direction = self._phase_turns.get(limb, (-float("inf"), 0))
        return direction if pose_time <= until else 0

    def motion(self, samples, pose_time, shoulder_width):
        if not self.ready:
            return {}
        self._update_waveforms(samples, pose_time)
        motion = {}
        for limb, features_for_limb in self._features(samples, pose_time).items():
            features, activity = features_for_limb
            packets = synchronized_acceleration_packets(samples.get(limb, ()), pose_time)
            stamp = packets[-1]["host_aligned_time"] if packets else None
            if activity > self.motion_threshold[limb]:
                self._last_motion[limb] = pose_time
            direction = self._phase_direction(limb, pose_time)
            moving = bool(direction) or pose_time - self._last_motion[limb] <= MOTION_HOLD_S
            model = self._models.get(limb)
            acceleration = None
            calibrated_velocity = self._calibrated_velocity(limb, features, shoulder_width)
            if moving and model is not None:
                center, scale, weights = model
                normalized = np.clip((features - center) / scale, -3, 3) @ weights
                acceleration = np.clip(endpoint_vectors(normalized), -25, 25) * shoulder_width
            for offset, index in enumerate(FOREARM_IMUS[limb][1:]):
                motion[index] = ArmMotion(
                    moving, None if acceleration is None else acceleration[offset],
                    turning=bool(direction), turn_direction=direction,
                    velocity=calibrated_velocity[offset] if moving else None,
                )
            if stamp is not None:
                self._last_hints[limb] = (
                    stamp, shoulder_width, {i: motion[i] for i in FOREARM_IMUS[limb][1:]},
                )

        for limb, (stamp, old_width, hints) in self._last_hints.items():
            age = pose_time - stamp
            if not 0 <= age < IMU_COAST_MAX_AGE_S:
                continue
            decay = min(1.0, (IMU_COAST_MAX_AGE_S - age) / (IMU_COAST_MAX_AGE_S - MAX_SAMPLE_AGE_S))
            scale = shoulder_width / max(old_width, 1.0)
            for index, hint in hints.items():
                if index not in motion:
                    direction = self._phase_direction(limb, pose_time)
                    motion[index] = ArmMotion(
                        moving=hint.moving,
                        acceleration=None if hint.acceleration is None else hint.acceleration * scale * decay,
                        coasting=True,
                        turning=bool(direction),
                        turn_direction=direction,
                    )
        return motion
