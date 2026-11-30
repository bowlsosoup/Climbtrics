"""Per-limb guided IMU-to-camera calibration from stationary poses."""

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


CALIBRATION_PATH = Path(__file__).with_name("fusion_calibration.json")
ACTIVE_LIMBS = ("left_forearm", "left_calf")
JOINTS = {"left_forearm": (13, 15), "right_forearm": (14, 16),
          "left_calf": (25, 27), "right_calf": (26, 28)}
# Target components in the wearer's outward, downward and forward directions.
# The final pose is reserved for validation. Targets only guide pose selection.
POSES = {
    "forearm": (
        ("Wrist straight down", (0, 1, 0)),
        ("Wrist forward, level with elbow", (0, 0, 1)),
        ("Forearm sideways, away from torso", (1, 0, 0)),
        ("Wrist diagonally up and forward", (0, -1, 1)),
        ("Check: wrist diagonally up and out", (1, -1, 0)),
    ),
    "calf": (
        ("Stand with shin straight down", (0, 1, 0)),
        ("Bend knee, point shin behind you", (0, 0.3, -1)),
        ("Angle shin down and out to your side", (1, 1, 0)),
        ("Extend leg, angle shin down and forward", (0, 1, 1)),
        ("Check: angle shin back and out", (1, 0.6, -1)),
    ),
}
HOLD_S = 1.0
MIN_HOLD_PAIRS = 6
MAX_PAIR_AGE_S = 0.30  # maximum timestamp difference for a held-pose camera/IMU pair
MAX_HOLD_GAP_S = 0.30
POSE_TOLERANCE_DEG = 24
HOLD_STABILITY_DEG = 8
VALIDATION_ERROR_DEG = 18
METHOD = "guided_holds_v1"


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if np.isfinite(norm) and norm > 1e-8 else None


def rotation(q):
    """Sensor to reference rotation for the wearable's unit w,x,y,z quaternion."""
    w, x, y, z = q
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def degrees_between(a, b):
    return math.degrees(math.acos(np.clip(a @ b, -1, 1)))


def fit_holds(pairs):
    """Jointly fit a sensor-local bone axis and a proper reference-to-camera rotation."""
    quats = np.array([q for q, _ in pairs])
    target = np.array([v for _, v in pairs])
    if np.linalg.svd(quats, compute_uv=False)[2] < 0.06:
        return None  # Rotations about just one axis leave the mapping ambiguous.
    rotations = np.array([rotation(q) for q in quats])
    best = None
    for seed in np.concatenate((np.eye(3), -np.eye(3))):
        axis = seed
        for _ in range(120):
            fitted_axis = axis
            source = rotations @ fitted_axis
            u, _, vt = np.linalg.svd(target.T @ source)
            u[:, -1] *= np.linalg.det(u @ vt)
            mapping = u @ vt
            updated = unit(np.einsum("nij,ni->j", rotations, target @ mapping))
            if updated is None or np.linalg.norm(updated - axis) < 1e-7:
                break
            axis = updated
        predicted = source @ mapping.T
        errors = np.degrees(np.arccos(np.clip((predicted * target).sum(axis=1), -1, 1)))
        rms = float(np.sqrt(np.mean(errors ** 2)))
        if max(errors) <= 22 and (best is None or rms < best["fit_error_degrees"]):
            best = dict(axis_sensor=fitted_axis.tolist(), reference_to_camera=mapping.tolist(),
                        quaternion_order="wxyz", quaternion_direction="sensor_to_reference",
                        handedness="right", fit_error_degrees=rms, method=METHOD)
    return best if best and best["fit_error_degrees"] <= 14 else None


def body_axes(xyz):
    down = unit(xyz[[23, 24]].mean(axis=0) - xyz[[11, 12]].mean(axis=0))
    if down is None:
        return None
    forward = unit(np.cross(down, xyz[11] - xyz[12]))
    if forward is None:
        return None
    return np.array([np.cross(forward, down), down, forward])


@dataclass
class LimbGuide:
    pairs: list = field(default_factory=list)
    hold: list = field(default_factory=list)
    fit: dict | None = None
    saved: bool = False
    notice_until: float = 0
    status: str = "Face the camera"
    last_device_time: int | None = None


class HeldPoseAlignment:
    def __init__(self, limbs=ACTIVE_LIMBS, path=CALIBRATION_PATH):
        self.path = Path(path)
        self.limbs = {name: LimbGuide() for name in limbs}
        self.last_capture = None
        self.matched_samples = {}
        self.pose_timing_status = "no pose"
        self.last_observation = -math.inf
        self.camera_locked = False
        try:
            data = self._read()
            for name, guide in self.limbs.items():
                fit = data.get("alignments", {}).get(name, {})
                if (isinstance(fit, dict) and fit.get("method") == METHOD
                        and np.shape(fit.get("axis_sensor")) == (3,)
                        and np.shape(fit.get("reference_to_camera")) == (3, 3)
                        and name not in data.get("invalid_placements", [])):
                    guide.fit = fit
                    guide.saved = True
        except (ValueError, OSError) as exc:
            print(f"[fusion] Could not read calibration: {exc}")

    def _read(self):
        if not self.path.exists():
            return {"version": 1}
        data = json.loads(self.path.read_text())
        if (not isinstance(data, dict) or data.get("version") != 1
                or not isinstance(data.get("alignments", {}), dict)
                or not isinstance(data.get("invalid_placements", []), list)):
            raise ValueError("unsupported fusion calibration format")
        return data

    def _save(self, name, fit):
        data = self._read()
        data.setdefault("alignments", {})[name] = fit
        if name in data.get("invalid_placements", []):
            data["invalid_placements"].remove(name)
        temporary = tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", delete=False)
        try:
            with temporary as f:
                json.dump(data, f, indent=2)
            os.replace(temporary.name, self.path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

    def restart(self):
        self.limbs = {name: LimbGuide() for name in self.limbs}
        self.camera_locked = False
        self.last_capture = None
        self.matched_samples.clear()
        self.pose_timing_status = "no pose"
        self.last_observation = -math.inf

    def update(self, capture, now, landmarks, xyz, imu, unstable):
        # The MX backend may serve a cached result on successive display frames.
        repeated = self.last_capture == capture
        valid_age = 0 <= now - capture <= MAX_HOLD_GAP_S
        fresh = not repeated and valid_age
        self.pose_timing_status = ""
        if landmarks is None or xyz is None:
            self.pose_timing_status = "no 3D pose"
        elif not valid_age:
            self.pose_timing_status = f"pose age {(now - capture) * 1000:.0f} ms"
        elif repeated:
            self.pose_timing_status = "repeated pose"
        self.last_capture = capture
        self.matched_samples.clear()
        for name, guide in self.limbs.items():
            # The overlay and calibration use the very same time match.
            candidates = (s for s in imu.get(name, ()) if s.get("clock_ready")
                          and abs(s["host_aligned_time"] - capture) <= MAX_PAIR_AGE_S)
            sample = min(candidates, key=lambda s: abs(s["host_aligned_time"] - capture), default=None)
            if sample is not None:
                self.matched_samples[name] = sample
            if guide.saved or now < guide.notice_until:
                continue
            if xyz is None or landmarks is None or len(landmarks) < 33:
                guide.hold.clear()
                guide.status = "Face camera with torso and limb visible"
                continue
            if not fresh:
                if not valid_age:
                    guide.status = "Waiting for a fresh camera pose"
                continue
            prox, distal = JOINTS[name]
            joints = (11, 12, 23, 24, prox, distal)
            if any((getattr(landmarks[i], "visibility", 0) or 0) < .65
                   or (getattr(landmarks[i], "presence", 1) or 0) < .65
                   for i in joints) or unstable.intersection((prox, distal)):
                guide.hold.clear()
                guide.status = "Keep torso and both limb joints visible and steady"
                continue
            if sample is None:
                if guide.hold and capture - guide.hold[-1][0] > MAX_HOLD_GAP_S:
                    guide.hold.clear()
                guide.status = "Waiting for synchronized IMU"
                continue
            q = np.asarray(sample.get("quaternion", ()), float)
            axes = body_axes(xyz)
            direction = unit(xyz[distal] - xyz[prox])
            if q.shape != (4,) or not .8 <= np.linalg.norm(q) <= 1.2 or axes is None or direction is None:
                guide.hold.clear()
                guide.status = "Waiting for valid orientation"
                continue
            self.last_observation = now
            self.camera_locked = True
            stamp = sample["device_timestamp_us"]
            if guide.last_device_time is not None and stamp < guide.last_device_time:
                self.limbs[name] = LimbGuide(status="IMU clock restarted; repeat sequence")
                continue
            if stamp == guide.last_device_time:
                guide.status = "Waiting for the next IMU sample"
                continue
            guide.last_device_time = stamp
            side, kind = name.split("_")
            _, target = POSES[kind][len(guide.pairs)]
            if side == "right":
                axes[0] *= -1
            if degrees_between(direction, unit(target @ axes)) > POSE_TOLERANCE_DEG:
                guide.hold.clear()
                guide.status = "Move into the indicated pose"
                continue
            self._hold(name, guide, capture, now, unit(q), direction)

        if self.camera_locked and (now - self.last_observation > 3
                                   or all(g.saved for g in self.limbs.values())):
            # Once tracking moves the camera, partial fits from the old view expire.
            self.camera_locked = False
            for name, guide in self.limbs.items():
                if not guide.saved:
                    self.limbs[name] = LimbGuide(status="Waiting for visible limb and IMU")

    def _hold(self, name, guide, capture, now, q, direction):
        hold = guide.hold
        if hold:
            _, initial_q, initial_dir = hold[0]
            if (capture - hold[-1][0] > MAX_HOLD_GAP_S
                    or degrees_between(direction, initial_dir) > HOLD_STABILITY_DEG
                    or abs(q @ initial_q) < math.cos(math.radians(HOLD_STABILITY_DEG / 2))):
                hold.clear()
        hold.append((capture, q, direction))
        duration = capture - hold[0][0]
        guide.status = f"Hold still  {min(duration, HOLD_S):.1f} / {HOLD_S:.1f} s"
        if duration < HOLD_S or len(hold) < MIN_HOLD_PAIRS:
            return
        # Align quaternion signs before averaging. Each hold contributes one pair.
        quats = np.array([item[1] for item in hold])
        mean_q = unit(np.where((quats @ quats[0])[:, None] < 0, -quats, quats).mean(axis=0))
        mean_direction = unit(np.mean([item[2] for item in hold], axis=0))
        hold.clear()
        guide.notice_until = now + 1.2
        if guide.fit is None:
            guide.pairs.append((mean_q, mean_direction))
            guide.status = f"Pose {len(guide.pairs)} captured"
            if len(guide.pairs) == len(POSES[name.split('_')[1]]) - 1:
                guide.fit = fit_holds(guide.pairs)
                if guide.fit is None:
                    guide.pairs.clear()
                    guide.status = "Fit uncertain; repeat the poses"
            return
        fit = guide.fit
        predicted = fit["reference_to_camera"] @ (rotation(mean_q) @ fit["axis_sensor"])
        error = degrees_between(mean_direction, predicted)
        if error > VALIDATION_ERROR_DEG:
            guide.pairs.clear()
            guide.fit = None
            guide.status = f"Check missed by {error:.0f} deg; repeat the poses"
            return
        fit["validation_error_degrees"] = error
        try:
            self._save(name, fit)
        except (OSError, ValueError) as exc:
            guide.status = "Save failed; see terminal and repeat check"
            print(f"[fusion] Could not save {name}: {exc}")
            return
        guide.saved = True
        guide.notice_until = now + 3
        guide.status = f"Alignment saved (check error {error:.0f} deg)"
        print(f"[fusion] {name}: {guide.status}")

    def timing_lines(self, timing):
        heading = f"Pose - IMU | limit +/-{MAX_PAIR_AGE_S * 1000:.0f} ms"
        if self.pose_timing_status:
            heading += f" | {self.pose_timing_status}"
        lines = [heading]
        for name, info in timing.items():
            label = name.replace("_", " ").title()
            matched = self.matched_samples.get(name)
            sample = matched if matched is not None else info["nearest"]
            if sample is None:
                status = "no IMU batches" if info["connected"] else "BLE offline"
                if info["packet_age_s"] is not None:
                    status = ("" if info["connected"] else "BLE offline | ") + (
                        f"last IMU packet {info['packet_age_s']:.1f} s ago"
                    )
                lines.append(f"{label} | {status}")
                continue
            sample_time = sample["host_aligned_time"]
            delta_ms = (self.last_capture - sample_time) * 1000
            if not sample["clock_ready"]:
                needed = info["batches_needed"]
                detail = (f"need {needed} more batches" if needed else
                          f"spread {sample['clock_jitter_s'] * 1000:.0f} ms")
                status = f"clock pending | {detail}"
            else:
                status = "in window" if matched is not None else "outside window"
                if info["handshake"]:
                    delivery_ms = (sample["received_monotonic"] - sample_time) * 1000
                    status += f" | to Pi {delivery_ms:.0f} ms"
                else:
                    status += " | arrival estimate"
            if not info["connected"]:
                status += " | BLE offline"
            estimate = "" if info["handshake"] else "~"
            lines.append(f"{label} {estimate}{delta_ms:+.0f} ms | {status}")
        return lines

    def draw(self, frame, now, timing=None):
        lines = []
        for name, guide in self.limbs.items():
            if guide.saved and now >= guide.notice_until:
                continue
            poses = POSES[name.split("_")[1]]
            index = len(guide.pairs)
            label = name.replace("_", " ").title()
            if guide.saved or now < guide.notice_until:
                lines.append(f"{label} - {guide.status}")
            else:
                lines.extend((f"{label} {index+1}/{len(poses)} - {poses[index][0]}", guide.status))
        if lines and any(not guide.saved for guide in self.limbs.values()):
            lines.insert(0, "Face camera | Follow one limb at a time")
        if timing:
            lines.extend(self.timing_lines(timing))
        if lines:
            width = frame.shape[1]
            left = min(200, width // 3)
            cv2.rectangle(frame, (left, 0), (width, 22 * len(lines) + 4), (25, 25, 25), -1)
            for i, line in enumerate(lines):
                scale = min(.52, .52 * (width - left - 12) /
                            max(1, cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)[0][0]))
                cv2.putText(frame, line, (left + 6, 19 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (255, 255, 255), 1, cv2.LINE_AA)
