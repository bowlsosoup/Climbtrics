"""Conservative limb-only MediaPipe + IMU correction.

No full-body IK. Original camera pixels and upstream landmarks stay unchanged.
The only reconstructed pairs are elbow+wrist or knee+ankle, and only after
low-visibility persistence, calibrated 3D bone lengths, recent upper-segment
history and a time-aligned, calibrated distal IMU are all available.

Config: fusion_calibration.json, automatically created on successful calibration.
MediaPipe world landmarks are 3D estimates in metres, origin near the hips.
"""

import json
import math
import os
import time
import threading
from collections import deque
from pathlib import Path

import numpy as np
from rpi5.pose_cpu import MIN_VISIBILITY, OCCLUSION_EXIT_THRESHOLD, OCCLUSION_EXIT_THRESHOLD_DIST

# Configuration; leave disabled in main.py until calibration/verification.
CALIBRATION_PATH = Path(__file__).with_name("fusion_calibration.json")
CALIBRATION_MIN_SAMPLES = 45
LENGTH_MIN_SAMPLES = 30
ENTER_FRAMES = 2
EXIT_FRAMES = 2
MAX_PROXIMAL_AGE = 0.35       # seconds: no indefinite upper limb prediction
MAX_PREDICTION_ANGLE = math.radians(20)
MAX_IMU_AGE = 0.09            # seconds, aligned acquisition time
MAX_IMU_BRACKET = 0.12        # seconds, total interpolation gap
MAX_ALIGNMENT_ERROR = math.radians(32)
SLIP_BAD_FRAMES = 12
REPORT_PERIOD = 1.0
MIN_VISIBILITY_OCCLUSION = 0.9

# IMPORTANT: set an axis only when mounting orientation is known; an unknown
# axis is fitted from diverse synchronized reliable camera+IMU orientations.
# Each is the *proximal-to-distal* direction in SENSOR-LOCAL coordinates.
# Quaternion convention must be checked against your firmware before use.
SENSOR_MOUNTS = {
    "left_forearm": None,
    "right_forearm": None,
    "left_calf": None,
    "right_calf": None,
}
QUATERNION_ORDER = "wxyz"      # from bluetooth.py: <7f, documentation says q(wxyz)
QUATERNION_HANDEDNESS = "right" # physical/firmware convention: verify on hardware
QUATERNION_DIRECTION = "auto"  # auto | sensor_to_reference | reference_to_sensor

# placement -> (anchor, proximal, distal, upper bone key, lower bone key)
LIMBS = {
    "left_forearm": (11, 13, 15, "left_upper_arm", "left_forearm"),
    # "right_forearm": (12, 14, 16, "right_upper_arm", "right_forearm"),
    # "left_calf": (23, 25, 27, "left_thigh", "left_calf"),
    # "right_calf": (24, 26, 28, "right_thigh", "right_calf"),
}
BONE_LIMITS = {
    "upper_arm": (0.12, 0.65), "forearm": (0.10, 0.60),
    "thigh": (0.20, 0.95), "calf": (0.18, 0.90),
}


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if np.isfinite(n) and n > 1e-7 else None


def angle(a, b):
    return math.acos(float(np.clip(np.dot(a, b), -1., 1.)))


def quat_matrix(q, direction="sensor_to_reference", handedness="right"):
    """Active rotation. q is w,x,y,z; R maps local vectors into reference.

    The alternative direction uses transpose. A left-handed frame can only be
    used with a *declared* handedness and axis reflection; never inferred from
    one observed limb vector.
    """
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if not np.all(np.isfinite(q)) or not 0.8 <= n <= 1.2:
        return None
    w, x, y, z = q / n
    r = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    if handedness == "left":
        reflection = np.diag([1., 1., -1.])
        r = reflection @ r @ reflection
    return r if direction == "sensor_to_reference" else r.T


def slerp(q0, q1, fraction):
    a = unit(q0)
    b = unit(q1)
    if a is None or b is None:
        return None
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = min(1., dot)
    if dot > 0.9995:
        return unit(a + fraction * (b - a))
    theta = math.acos(dot)
    return (math.sin((1-fraction)*theta)*a + math.sin(fraction*theta)*b) / math.sin(theta)


def kabsch(source, target):
    # Orthogonal, proper rotation. Reflection is explicitly forbidden.
    h = np.asarray(target).T @ np.asarray(source)
    u, _, vt = np.linalg.svd(h)
    d = np.diag([1., 1., np.linalg.det(u @ vt)])
    return u @ d @ vt


def fit_alignment(pairs, mount_axis=None, handedness="right", direction="auto"):
    """Fit sensor-local segment axis + per-sensor reference->camera R.

    Unknown mounting needs genuinely 3D orientation variety; a single static
    pose, repeated same directions, or 1-DOF waving is not enough.
    """
    if len(pairs) < CALIBRATION_MIN_SAMPLES:
        return None
    target = np.array([p[1] for p in pairs])
    centred = target - target.mean(axis=0)
    spread = np.linalg.svd(centred, compute_uv=False)
    if spread[0] < 1e-5 or spread[1] / spread[0] < 0.15:
        return None
    if mount_axis is None and spread[2] / spread[0] < 0.06:
        return None

    known = unit(mount_axis) if mount_axis is not None else None
    if mount_axis is not None and known is None:
        return None
    axes = ([known] if known is not None else
            [unit(v) for v in ([1,0,0],[-1,0,0],[0,1,0],[0,-1,0],
                              [0,0,1],[0,0,-1],[1,1,1],[-1,1,1])])
    candidates = []
    directions = [direction] if direction != "auto" else [
        "sensor_to_reference", "reference_to_sensor"
    ]
    for convention in directions:
        matrices = [quat_matrix(p[0], convention, handedness) for p in pairs]
        if any(r is None for r in matrices):
            continue
        rot = np.stack(matrices)
        for initial_axis in axes:
            axis_s = initial_axis.copy()
            for _ in range(32):
                source = np.einsum('nij,j->ni', rot, axis_s)
                mapping = kabsch(source, target)
                if known is not None:
                    break
                rotated_targets = target @ mapping
                new_axis = unit(np.einsum('nji,nj->i', rot, rotated_targets))
                if new_axis is None:
                    break
                axis_s = new_axis
            source = np.einsum('nij,j->ni', rot, axis_s)
            mapping = kabsch(source, target)
            predicted = source @ mapping.T
            residual = np.arccos(np.clip(np.sum(predicted*target, axis=1),-1.,1.))
            candidates.append((float(np.median(residual)),
                               float(np.quantile(residual, 0.90)),
                               convention, axis_s, mapping))
    candidates.sort(key=lambda c: c[0])
    if not candidates:
        return None
    best = candidates[0]
    if best[0] > math.radians(12) or best[1] > math.radians(23):
        return None
    if direction == "auto":
        alternative = min((x[0] for x in candidates if x[2] != best[2]), default=10.)
        if alternative - best[0] < math.radians(4):
            return None  # cannot verify active vs inverse orientation
    return {"axis_sensor": best[3].tolist(),
            "reference_to_camera": best[4].tolist(),
            "quaternion_direction": best[2],
            "quaternion_order": QUATERNION_ORDER,
            "handedness": handedness,
            "fit_error_degrees": math.degrees(best[0])}


def interp_imu(samples, capture_time):
    """SLERP timestamp-aligned IMUs, using latest prior sample when necessary.

    Never wait for another packet. Reject unknown clock, discontinuous samples,
    impossible quaternion, stale / excessively extrapolated observations.
    """
    valid = [s for s in samples if s.get("clock_ready")
             and len(s.get("quaternion", ())) == 4
             and np.all(np.isfinite(s["quaternion"]))
             and 0.8 <= np.linalg.norm(s["quaternion"]) <= 1.2
             and s.get("received_monotonic", -1) <= time.monotonic()]
    if not valid:
        return None
    valid.sort(key=lambda s: s["host_aligned_time"])
    before = next((s for s in reversed(valid)
                   if s["host_aligned_time"] <= capture_time), None)
    after = next((s for s in valid
                  if s["host_aligned_time"] > capture_time), None)
    if before is not None and after is not None:
        dt = after["host_aligned_time"] - before["host_aligned_time"]
        if 1e-5 < dt <= MAX_IMU_BRACKET:
            f = (capture_time - before["host_aligned_time"]) / dt
            q = slerp(before["quaternion"], after["quaternion"], f)
            if q is not None:
                return q, 0., "interpolated"
    nearest = min(valid, key=lambda s: abs(s["host_aligned_time"] - capture_time))
    age = abs(nearest["host_aligned_time"] - capture_time)
    if age <= MAX_IMU_AGE:
        q = unit(nearest["quaternion"])
        if q is not None and .8 <= np.linalg.norm(nearest["quaternion"]) <= 1.2:
            return q, age, "nearest"
    return None


def world_points(world_landmarks):
    if world_landmarks is None or len(world_landmarks) < 33:
        return None
    points = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks[:33]], dtype=float)
    return points if np.all(np.isfinite(points)) else None


class LimbFusion:
    def __init__(self, enabled=False, calibration_path=CALIBRATION_PATH):
        self.enabled = enabled
        self.path = Path(calibration_path)
        self.lengths = {}
        self.alignments = {}
        self.length_samples = {k: deque(maxlen=100) for k in
            [v for item in LIMBS.values() for v in item[3:]]}
        self.calibration_pairs = {k: deque(maxlen=300) for k in LIMBS}
        self.reliable_history = {k: deque(maxlen=8) for k in LIMBS}
        self.modes = {k: {"mode": "camera", "pending_mode": "camera", "mode_frames": 0,
                          "last_pixels": None, "bad_alignment": 0,
                          "slipped": False} for k in LIMBS}
        self.last_metadata = {}
        self.last_report = 0.0
        self.last_pair_time = {k: -1e9 for k in LIMBS}
        self.last_attempt = {k: -1e9 for k in LIMBS}
        self._fit_semaphore = threading.BoundedSemaphore(1)
        self._save_lock = threading.Lock()
        self.last_lower_direction = {k: None for k in LIMBS}
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            if data.get("version") != 1:
                raise ValueError("unsupported calibration version")
            self.lengths = {k: float(v) for k, v in data.get("lengths", {}).items()
                            if k in self.length_samples and 0.08 < float(v) < 1.0}
            for key in data.get("invalid_placements", []):
                if key in self.modes:
                    self.modes[key]["slipped"] = True
            for key, cal in data.get("alignments", {}).items():
                if key not in LIMBS:
                    continue
                r = np.asarray(cal["reference_to_camera"], float)
                a = unit(cal["axis_sensor"])
                if (r.shape == (3,3) and a is not None
                        and np.all(np.isfinite(r)) and
                        np.allclose(r.T @ r, np.eye(3), atol=0.035) and
                        np.linalg.det(r) > 0.97 and
                        cal.get("quaternion_order") == QUATERNION_ORDER and
                        cal.get("handedness") == QUATERNION_HANDEDNESS):
                    self.alignments[key] = cal
            print(f"[fusion] Loaded {len(self.lengths)} bone lengths, "
                  f"{len(self.alignments)} IMU alignments from {self.path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[fusion] Invalid calibration; camera-only until recalibrated: {exc}")

    def save(self):
        # Atomic JSON save; only invoked when calibration completes / shutdown.
        data = {"version": 1, "lengths": dict(self.lengths),
                "alignments": {key: dict(value) for key, value in self.alignments.items()},
                "invalid_placements": [key for key, value in self.modes.items()
                                       if value["slipped"]],
                "conventions": {"order": QUATERNION_ORDER,
                                "handedness": QUATERNION_HANDEDNESS}}
        with self._save_lock:
            try:
                temporary = self.path.with_suffix('.tmp')
                temporary.write_text(json.dumps(data, indent=2))
                os.replace(temporary, self.path)
            except OSError as exc:
                print(f"[fusion] Cannot save calibration: {exc}")

    def reliable(self, i, landmarks, xyz):
        lm = landmarks[i]
        visibility = getattr(lm, "visibility", None)
        presence = getattr(lm, "presence", None)
        print(visibility)
        return (visibility is not None and visibility >= OCCLUSION_EXIT_THRESHOLD
                and (presence is None or presence >= 0.8)
                and np.all(np.isfinite(xyz[i])))

    def _length_good(self, bone, distance):
        kind = next(k for k in BONE_LIMITS if bone.endswith(k))
        lo, hi = BONE_LIMITS[kind]
        if not lo <= distance <= hi:
            return False
        fixed = self.lengths.get(bone)
        return fixed is None or 0.7 * fixed <= distance <= 1.3 * fixed

    def _reliable_segment(self, a, b, landmarks, xyz, bone):
        if not (self.reliable(a, landmarks, xyz) and
                self.reliable(b, landmarks, xyz)):
            return None
        vec = xyz[b] - xyz[a]
        if not self._length_good(bone, float(np.linalg.norm(vec))):
            return None
        return unit(vec)

    def _calibrate_lengths(self, landmarks, xyz):
        saved = False
        for anchor, joint, distal, upper, lower in LIMBS.values():
            for a, b, bone in ((anchor,joint,upper),(joint,distal,lower)):
                if bone in self.lengths:
                    continue
                if self._reliable_segment(a, b, landmarks, xyz, bone) is None:
                    continue
                value = float(np.linalg.norm(xyz[b] - xyz[a]))
                buf = self.length_samples[bone]
                buf.append(value)
                if len(buf) >= LENGTH_MIN_SAMPLES:
                    values = np.asarray(buf)
                    median = float(np.median(values))
                    mad = float(np.median(abs(values - median)))
                    if mad / median < 0.12:
                        keep = values[abs(values - median) <= max(.025, 3 * mad)]
                        self.lengths[bone] = float(np.median(keep))
                        saved = True
                        print(f"[fusion] Calibrated {bone}: {self.lengths[bone]:.3f} m")
        if saved:
            self.save()

    def _camera_projection(self, landmarks, xyz, image_size):
        """Fit conservative weak-perspective XY mapping using visible joints.

        This is for rendering corrected 3D bones as pixels. It is NOT using 2D
        distances to estimate 3D bone lengths and does not imply camera intrinsics.
        """
        width, height = image_size
        ids = [i for i in range(33) if self.reliable(i, landmarks, xyz)]
        if len(ids) < 8:
            return None
        x3, y3 = xyz[ids,0], xyz[ids,1]
        x2 = np.array([landmarks[i].x * width for i in ids])
        y2 = np.array([landmarks[i].y * height for i in ids])
        if np.ptp(x3) < .14 or np.ptp(y3) < .20:
            return None
        sx, bx = np.polyfit(x3, x2, 1)
        sy, by = np.polyfit(y3, y2, 1)
        err = np.median(np.hypot(sx*x3+bx-x2, sy*y3+by-y2))
        if (not np.all(np.isfinite([sx,sy,bx,by,err]))
                or not width*.10 < sx < width*8
                or not height*.10 < sy < height*8
                or err > .045 * max(width, height)):
            return None
        return float(sx), float(sy)

    def _predict_proximal(self, name, timestamp):
        buf = self.reliable_history[name]
        if not buf:
            return None
        t2, u2 = buf[-1]
        age = timestamp - t2
        if not 0 <= age <= MAX_PROXIMAL_AGE:
            return None
        predicted = u2
        if len(buf) >= 2:
            t1, u1 = buf[-2]
            dt = t2 - t1
            if 0.025 <= dt <= 0.25:
                # Bounded, damped finite-difference predictor; no full-body IK.
                rate = (u2 - u1) / dt
                horizon = min(age, 0.12)
                v = unit(u2 + rate * horizon * math.exp(-age / 0.15))
                if v is not None and angle(v, u2) <= MAX_PREDICTION_ANGLE:
                    predicted = v
        return predicted, age

    def _calibrate_alignment(self, name, direction, imu_q, timestamp):
        if name in self.alignments or timestamp - self.last_pair_time[name] < .045:
            return
        self.last_pair_time[name] = timestamp
        buf = self.calibration_pairs[name]
        buf.append((np.asarray(imu_q, float).copy(), direction.copy()))
        if len(buf) < CALIBRATION_MIN_SAMPLES:
            return
        if timestamp - self.last_attempt[name] < 2.0:
            return
        if not self._fit_semaphore.acquire(blocking=False):
            return
        self.last_attempt[name] = timestamp
        # Perform SVD calibration off the camera/inference thread.
        pairs = list(buf)[-150:]

        def worker():
            try:
                fit = fit_alignment(pairs, SENSOR_MOUNTS[name],
                                    QUATERNION_HANDEDNESS, QUATERNION_DIRECTION)
                if fit is not None:
                    self.alignments[name] = fit
                    print(f"[fusion] Calibrated {name}: axis={fit['axis_sensor']}, "
                          f"q={fit['quaternion_direction']}, residual={fit['fit_error_degrees']:.1f} deg")
                    self.save()
                else:
                    print("[fusion] fit is none")
            except Exception as exc:
                print(f"[fusion] Alignment fitting failed for {name}: {exc}")
            finally:
                self._fit_semaphore.release()

        threading.Thread(target=worker, name=f"FusionCal-{name}", daemon=True).start()

    def _temporal_camera_ok(self, name, direction, timestamp):
        previous = self.last_lower_direction[name]
        if previous is not None:
            old_time, old_dir = previous
            dt = timestamp - old_time
            if dt <= 0:
                return False
            if dt < .20 and angle(old_dir, direction) / dt > 9.0:
                return False
        self.last_lower_direction[name] = (timestamp, direction.copy())
        return True

    def _aligned_direction(self, name, q):
        cal = self.alignments.get(name)
        if cal is None:
            return None
        r = quat_matrix(q, cal["quaternion_direction"], cal["handedness"])
        return (unit(np.asarray(cal["reference_to_camera"]) @
                     r @ np.asarray(cal["axis_sensor"])) if r is not None else None)

    def _alignment_drift(self, name, observed, predicted):
        state = self.modes[name]
        disagreement = angle(observed, predicted)
        if disagreement > MAX_ALIGNMENT_ERROR:
            state["bad_alignment"] += 1
            if state["bad_alignment"] >= SLIP_BAD_FRAMES and not state["slipped"]:
                state["slipped"] = True
                print(f"[fusion] SENSOR SLIPPAGE suspected: {name}; "
                      "IMU correction disabled for this limb until recalibration")
                self.save()
        else:
            state["bad_alignment"] = max(0, state["bad_alignment"] - 1)
            # Small SO(3) update only from reliable camera segment directions.
            if disagreement < math.radians(12) and disagreement > 1e-4:
                axis = unit(np.cross(predicted, observed))
                if axis is not None:
                    theta = min(0.0015, disagreement * 0.02)
                    k = np.array([[0,-axis[2],axis[1]],
                                  [axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
                    update = np.eye(3) + math.sin(theta)*k + (1-math.cos(theta))*(k@k)
                    cal = self.alignments[name]
                    r = update @ np.asarray(cal["reference_to_camera"])
                    cal["reference_to_camera"] = r.tolist()

    def fuse(self, camera_points, landmarks, world_landmarks, imu_samples,
             capture_time, image_size):
        points = list(camera_points) if camera_points is not None else None
        if points is None or not self.enabled or landmarks is None:
            self.last_metadata = {i: {"source": "camera", "confidence":
                float(getattr(landmarks[i], "visibility", 0) or 0)}
                for i in range(len(points or []))} if landmarks is not None else {}
            return points
        xyz = world_points(world_landmarks)
        self.last_metadata = {i: {"source": "camera", "confidence":
            float(getattr(lm, "visibility", 0.) or 0.)} for i, lm in enumerate(landmarks)}
        if xyz is None or image_size is None:
            return points

        # All calibration inputs are the untouched camera world landmarks.
        self._calibrate_lengths(landmarks, xyz)
        projection = None   # only compute if actually reconstructing
        for name, (anchor, prox, distal, upper_bone, lower_bone) in LIMBS.items():
            state = self.modes[name]
            imu = interp_imu(imu_samples.get(name, []), capture_time)
            camera_lower = self._reliable_segment(prox, distal, landmarks, xyz, lower_bone)
            camera_upper = self._reliable_segment(anchor, prox, landmarks, xyz, upper_bone)
            if camera_lower is not None and not self._temporal_camera_ok(
                    name, camera_lower, capture_time):
                camera_lower = None
            if camera_upper is not None:
                buf = self.reliable_history[name]
                if buf and capture_time <= buf[-1][0]:
                    buf.clear()  # time discontinuity
                plausible = True
                if buf and 0 < capture_time - buf[-1][0] < .20:
                    plausible = (angle(buf[-1][1], camera_upper) /
                                 (capture_time - buf[-1][0]) <= 9.0)
                if plausible and (not buf or capture_time - buf[-1][0] >= 0.02):
                    buf.append((capture_time, camera_upper))
            if camera_lower is not None and imu is not None and state["mode"] == "camera":
                q, age, _ = imu
                self._calibrate_alignment(name, camera_lower, q, capture_time)
                predicted = self._aligned_direction(name, q)
                if predicted is not None:
                    self._alignment_drift(name, camera_lower, predicted)

            visibility_prox = float(getattr(landmarks[prox], "visibility", 0) or 0)
            visibility_distal = float(getattr(landmarks[distal], "visibility", 0) or 0)

            distal_hidden_threshold = (
                MIN_VISIBILITY_OCCLUSION if state["mode"] == "camera"
                else OCCLUSION_EXIT_THRESHOLD_DIST
            )
            #next_mode = "camera"
            next_mode = state["mode"]
            if visibility_distal < distal_hidden_threshold:
                next_mode = ("wrist_occluded" if self.reliable(prox, landmarks, xyz)
                             else "elbow_and_wrist_occluded")
            else:
                next_mode = "camera"
            if next_mode != state["pending_mode"]:
                state["pending_mode"] = next_mode
                state["mode_frames"] = 0
            state["mode_frames"] += 1
            required_frames = EXIT_FRAMES if next_mode == "camera" else ENTER_FRAMES
            if next_mode != state["mode"] and state["mode_frames"] >= required_frames:
                state["mode"] = next_mode

            print(f"[fusion] {name}: mode={state["mode"]} "
                f"(joint {prox} visibility={visibility_prox:.2f}, "
                f"joint {distal} visibility={visibility_distal:.2f})")

            # Keep the camera points during a pending transition.
            if next_mode == "camera":
                if state["mode"] != "camera" and state["last_pixels"] is not None:
                    for i, old_xy in zip((prox, distal), state["last_pixels"]):
                        target = np.asarray(camera_points[i], float)
                        if np.linalg.norm(target - old_xy) < 10:
                            points[i] = tuple(int(v) for v in np.rint(.8*target+.2*old_xy))
                            self.last_metadata[i]["source"] = "camera_reentry_blend"
                state["last_pixels"] = None
                continue
            if state["mode"] != next_mode:
                continue

            predict_proximal = next_mode == "elbow_and_wrist_occluded"
            replaced_joints = (prox, distal) if predict_proximal else (distal,)
            for idx in replaced_joints:
                self.last_metadata[idx]["source"] = "camera_unreliable_fallback"
                self.last_metadata[idx]["reason"] = "imu_calibration_or_timing_unavailable"
            if state["slipped"] or lower_bone not in self.lengths:
                continue
            if imu is None or name not in self.alignments:
                continue

            if predict_proximal:
                if (visibility_prox >= OCCLUSION_EXIT_THRESHOLD
                        or not self.reliable(anchor, landmarks, xyz)
                        or upper_bone not in self.lengths):
                    continue
                proximal_prediction = self._predict_proximal(name, capture_time)
                if proximal_prediction is None:
                    continue
                up_direction, predicted_age = proximal_prediction
                candidate_prox = xyz[anchor] + self.lengths[upper_bone] * up_direction
                projection_anchor = anchor
            else:
                up_direction = camera_upper
                candidate_prox = xyz[prox]
                projection_anchor = prox

            q, imu_age, time_source = imu
            lower_direction = self._aligned_direction(name, q)
            if lower_direction is None:
                continue
            # Joint angle: shoulder-elbow-wrist or hip-knee-ankle.
            if up_direction is not None:
                minimum_angle = 10. if "forearm" in name else 5.
                if math.degrees(angle(-up_direction, lower_direction)) < minimum_angle:
                    continue
            candidate_dist = candidate_prox + self.lengths[lower_bone] * lower_direction
            if projection is None:
                projection = self._camera_projection(landmarks, xyz, image_size)
            if projection is None:
                continue
            sx, sy = projection
            anchor_pixel = np.asarray(camera_points[projection_anchor], float)
            anchor_xy = xyz[projection_anchor, :2]
            new_prox = anchor_pixel + (candidate_prox[:2] - anchor_xy) * [sx, sy]
            new_dist = anchor_pixel + (candidate_dist[:2] - anchor_xy) * [sx, sy]
            w, h = image_size
            new_pixels = (new_prox, new_dist) if predict_proximal else (new_dist,)
            if not all(np.all(np.isfinite(p)) and
                       -.05*w <= p[0] <= 1.05*w and -.05*h <= p[1] <= 1.05*h
                       for p in new_pixels):
                continue
            points[distal] = tuple(int(v) for v in np.rint(new_dist))
            state["last_pixels"] = (new_prox, new_dist)
            prox_conf = float(getattr(landmarks[prox], "visibility", 0.) or 0.)
            source = "imu_distal_from_camera_proximal"
            if predict_proximal:
                points[prox] = tuple(int(v) for v in np.rint(new_prox))
                anchor_conf = min(float(getattr(landmarks[anchor], "visibility", 0.) or 0.),
                                  float(getattr(landmarks[anchor], "presence", 1.) or 1.))
                prox_conf = float(.65 * anchor_conf * math.exp(-predicted_age / .22))
                source = "imu_distal_plus_predicted_proximal"
                self.last_metadata[prox] = {"source": "predicted_proximal", "confidence": prox_conf,
                                            "prediction_age_s": predicted_age,
                                            "world_xyz": candidate_prox.tolist()}
            cal_conf = max(.35, 1. - self.alignments[name]["fit_error_degrees"] / 28.)
            distal_conf = float(min(.78, prox_conf*.9) * cal_conf *
                                (1 - .35*imu_age/MAX_IMU_AGE))
            self.last_metadata[distal] = {"source": source,
                                          "confidence": max(0., distal_conf),
                                          "imu_age_s": imu_age, "imu_sampling": time_source,
                                          "world_xyz": candidate_dist.tolist()}
        if capture_time - self.last_report >= REPORT_PERIOD:
            self.last_report = capture_time
            for name, (_, joint, distal, _, _) in LIMBS.items():
                for idx in (joint, distal):
                    meta = self.last_metadata[idx]
                    if meta["source"] != "camera":
                        print(f"[fusion] {name} joint={idx} source={meta['source']} "
                              f"confidence={meta['confidence']:.2f}" +
                              (f" reason={meta['reason']}" if 'reason' in meta else ""))
        return points


_default_engine = LimbFusion(enabled=False)


def enable_fusion(enabled=True):
    _default_engine.enabled = bool(enabled)
    print(f"[fusion] correction {'enabled' if enabled else 'disabled'}")


def save_fusion_calibration():
    if _default_engine.enabled:
        _default_engine.save()


def fusion_metadata():
    return _default_engine.last_metadata


def fuse_pose(camera_points, camera_landmarks, sensor_snapshot, frame_time,
              *, world_landmarks=None, image_size=None, imu_samples=None):
    """Drop-in replacement; old four-argument calls are camera-only safe."""
    return _default_engine.fuse(camera_points, camera_landmarks, world_landmarks,
                                imu_samples or {}, frame_time, image_size)
