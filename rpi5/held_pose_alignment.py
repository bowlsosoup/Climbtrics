"""Per-limb guided IMU-to-camera calibration from stationary poses."""

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .wearable_layout import IMU_NUMBER_BY_LIMB, LEGACY_IMU_NUMBER_BY_LIMB
else:
    from wearable_layout import IMU_NUMBER_BY_LIMB, LEGACY_IMU_NUMBER_BY_LIMB

CALIBRATION_PATH = Path(__file__).with_name("fusion_calibration.json")
POSE_REFERENCE_DIR = Path(__file__).with_name("pose_reference")
ACTIVE_LIMBS = (
    "left_forearm", "right_forearm",
    # "left_calf", "right_calf",  # Temporarily disabled; re-enable when calf IMUs are ready.
)
JOINTS = {"left_forearm": (13, 15), "right_forearm": (14, 16),
          "left_calf": (25, 27), "right_calf": (26, 28)}
# Target components in the wearer's outward, downward and forward directions.
# Targets guide pose selection. Both holds contribute to the fit.
POSES = {
    "forearm": (
        ("Wrist straight down", (0, 1, 0)),
        ("Side-on, wrist forward at elbow height", (0, 0, 1)),
    ),
    "calf": (
        ("Stand with shin straight down", (0, 1, 0)),
        ("Side-on, bend knee and point shin back", (0, 0.3, -1)),
    ),
}
HOLD_S = 1.0
MIN_HOLD_PAIRS = 6
MAX_PAIR_AGE_S = 0.30  # maximum timestamp difference for a held-pose camera/IMU pair
MAX_HOLD_GAP_S = 0.30
POSE_TOLERANCE_DEG = 24
HOLD_STABILITY_DEG = 8
MIN_DIRECTION_SEPARATION_DEG = 30
PROFILE_WIDTH_FRACTION = 0.72
METHOD = "guided_projected_gravity_v3"
WORLD_METHOD = "guided_gravity_holds_v2"
SWEEP_METHOD = "sweep_projected_gravity_v1"
SAVED_METHODS = ("guided_holds_v1", WORLD_METHOD, METHOD, SWEEP_METHOD)
POSE_REFERENCE_FILES = {
    "forearm": ("straight_down.jpg", "forearm_forward.jpg"),
    "calf": ("straight_down.jpg", "calf_back.jpg"),
}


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


def axis_statistics(directions, times=None):
    """Angular diagnostics of the bone axis, independent of twist about it."""
    values=np.asarray(directions,dtype=float)
    mean=unit(values.mean(axis=0))
    if mean is None:
        return dict(spread_deg=180.,rms_deg=180.,travel_deg=180.,residual_deg=180.)
    errors=np.degrees(np.arccos(np.clip(values@mean,-1,1)))
    result=dict(spread_deg=float(errors.max()),rms_deg=float(np.sqrt(np.mean(errors**2))),
                travel_deg=degrees_between(values[0],values[-1]),residual_deg=0.)
    if times is not None and len(values)>=3:
        t=np.asarray(times,dtype=float);t=t-t.mean()
        design=np.column_stack((np.ones(len(t)),t))
        predicted=design@np.linalg.lstsq(design,values,rcond=None)[0]
        norms=np.linalg.norm(predicted,axis=1)
        if np.any(norms<1e-8):result['residual_deg']=180.
        else:
            angles=np.degrees(np.arccos(np.clip(np.sum(values*predicted/norms[:,None],axis=1),-1,1)))
            result['residual_deg']=float(angles.max())
    return result


def fit_holds(pairs, *, projected):
    """Use the straight-down hold to fix the bone axis before fitting the camera."""
    (q_down, cam_down), (q_side, cam_side) = pairs
    # The wearable's Mahony reference has +Z up. For the first hold
    # the limb points along gravity, so this determines the sensor-local axis.
    reference_down = np.array([0., 0., -1.])
    axis = rotation(q_down).T @ reference_down
    reference_side = rotation(q_side) @ axis
    imu_angle = degrees_between(reference_down, reference_side)
    camera_angle = degrees_between(cam_down, cam_side)
    camera_label = "Image" if projected else "Camera 3D"
    minimum = MIN_DIRECTION_SEPARATION_DEG
    for label, angle in (("IMU", imu_angle), (camera_label, camera_angle)):
        if not minimum <= angle <= 180 - minimum:
            raise ValueError(f"{label} directions too similar ({angle:.0f} deg apart)")

    source = np.array([reference_down, reference_side])
    target = np.array([cam_down, cam_side])
    u, _, vt = np.linalg.svd(target.T @ source)
    u[:, -1] *= np.linalg.det(u @ vt)
    mapping = u @ vt
    predicted = source @ mapping.T
    errors = np.degrees(np.arccos(np.clip((predicted * target).sum(axis=1), -1, 1)))
    rms = float(np.sqrt(np.mean(errors ** 2)))
    if max(errors) > 22 or rms > 14:
        raise ValueError(f"Angle mismatch: IMU {imu_angle:.0f} deg, {camera_label.lower()} {camera_angle:.0f} deg")
    return dict(axis_sensor=axis.tolist(), reference_to_camera=mapping.tolist(),
                quaternion_order="wxyz", quaternion_direction="sensor_to_reference",
                handedness="right", fit_error_degrees=rms,
                method=METHOD if projected else WORLD_METHOD)


def fit_sweep_orientation(down_pair, observations):
    """Fit heading against image directions without pretending image depth is zero."""
    if len(observations)<24 or any(sum(o['stage']==stage for o in observations)<12
                                   for stage in ('overhead','forward')):
        raise ValueError('Not enough visible quaternion pairs in both sweep stages')
    q_down,cam_down=down_pair
    axis=rotation(q_down).T@np.array([0.,0.,-1.])
    camera=np.asarray([o['camera_direction'] for o in observations])
    source=np.asarray([rotation(np.asarray(o['quaternion']))@axis for o in observations])
    times=np.asarray([o['time'] for o in observations])
    if times[-1]-times[0]<2.:
        raise ValueError('Sweep quaternion coverage too short')
    angles=np.arctan2(camera[:,1],camera[:,0])
    bins=np.floor((angles+np.pi)/(np.pi/4)).astype(int)%8
    if len(set(bins))<3 or np.linalg.svd(source,compute_uv=False)[-1]<.5:
        raise ValueError('Sweep poses do not constrain horizontal heading')
    # Keep the accepted gravity/down anchor fixed. Only heading is fitted.
    down=unit(np.asarray(cam_down))
    across=unit(np.array([down[1],-down[0],0.]))
    z=-down
    base=np.column_stack((across,np.cross(z,across),z))
    train=np.arange(len(source))%4!=0
    valid=~train
    weights=np.asarray([1./sum(bins[train]==b) if sum(bins[train]==b) else 0. for b in bins])
    def evaluate(deg):
        a=np.radians(deg)
        yaw=np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
        mapping=base@yaw
        projected=(source@mapping.T)[:,:2]
        norms=np.linalg.norm(projected,axis=1)
        dots=np.sum(projected*camera,axis=1)/np.maximum(norms,1e-8)
        errors=np.degrees(np.arccos(np.clip(dots,-1,1)))
        errors[norms<.15]=180.
        cost=np.average(np.minimum(errors[train],90.)**2,weights=weights[train])
        return float(cost),mapping,errors
    best=min(range(-180,180,3),key=lambda a:evaluate(a)[0])
    best=min(np.arange(best-3,best+3.01,.25),key=lambda a:evaluate(a)[0])
    _,mapping,errors=evaluate(best)
    med=float(np.median(errors[valid]));p90=float(np.percentile(errors[valid],90))
    per_bin=[float(np.median(errors[bins==b])) for b in set(bins)]
    if med>20. or p90>40. or max(per_bin)>30.:
        raise ValueError(f'Sweep orientation inconsistent: median {med:.0f}, p90 {p90:.0f} deg')
    # Explicit early/late verification catches a heading that changes during sweeps.
    middle=len(errors)//2
    if max(float(np.median(errors[:middle])),float(np.median(errors[middle:])))>20.:
        raise ValueError('Heading changed across sweep calibration')
    return dict(axis_sensor=axis.tolist(),reference_to_camera=mapping.tolist(),
                quaternion_order='wxyz',quaternion_direction='sensor_to_reference',handedness='right',
                method=SWEEP_METHOD,fit_error_degrees=float(np.sqrt(np.mean(errors**2))),
                sweep_pairs=len(observations),sweep_validation_median_deg=med,
                sweep_validation_p90_deg=p90,sweep_heading_deg=float(best))


def body_axes(xyz):
    down = unit(xyz[[23, 24]].mean(axis=0) - xyz[[11, 12]].mean(axis=0))
    if down is None:
        return None
    forward = unit(np.cross(down, xyz[11] - xyz[12]))
    if forward is None:
        return None
    return np.array([np.cross(forward, down), down, forward])


def projected_down_error(image_points, prox, distal):
    """Compare the visible limb to the shoulder-to-hip axis in pixel space."""
    points = np.asarray(image_points, dtype=float)
    if points.shape != (33, 2):
        return None
    limb = unit(points[distal] - points[prox])
    down = unit(points[[23, 24]].mean(axis=0) - points[[11, 12]].mean(axis=0))
    if limb is None or down is None:
        return None
    return degrees_between(limb, down)


def projected_profile_error(image_points, prox, distal, shoulder, hip, forward, downward):
    """Score forward/backward poses when the calibrated side faces the camera."""
    points = np.asarray(image_points, dtype=float)
    if points.shape != (33, 2):
        return None
    limb = unit(points[distal] - points[prox])
    down = unit(points[hip] - points[shoulder])
    if limb is None or down is None:
        return None
    right = np.array([down[1], -down[0]])
    return degrees_between(limb, unit(forward * right + downward * down))


def image_torso(points):
    return points[[23, 24]].mean(axis=0) - points[[11, 12]].mean(axis=0)


def torso_width_ratio(image_points):
    points = np.asarray(image_points, dtype=float)
    if points.shape != (33, 2):
        return None
    height = np.linalg.norm(image_torso(points))
    if not np.isfinite(height) or height <= 1e-8:
        return None
    width = (np.linalg.norm(points[11] - points[12]) + np.linalg.norm(points[23] - points[24])) / 2
    return width / height if np.isfinite(width) else None


@lru_cache(maxsize=8)
def pose_reference(name, step):
    side, kind = name.split("_")
    path = POSE_REFERENCE_DIR / POSE_REFERENCE_FILES[kind][step]
    picture = cv2.imread(str(path)) if path.is_file() else None
    if picture is not None and side == "right":
        return cv2.flip(picture, 1)
    return picture


def draw_pose_reference(frame, picture, label, left, top, width, height):
    picture_height, picture_width = picture.shape[:2]
    scale = min((width - 8) / picture_width, (height - 24) / picture_height)
    size = (max(1, round(picture_width * scale)), max(1, round(picture_height * scale)))
    thumbnail = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    x = left + (width - size[0]) // 2
    y = top + 4
    frame[y:y + size[1], x:x + size[0]] = thumbnail
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .4, 1)[0][0]
    label_scale = .4 * min(1., (width - 8) / text_width)
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1)[0][0]
    cv2.putText(frame, label, (left + (width - text_width) // 2, y + size[1] + 14),
                cv2.FONT_HERSHEY_SIMPLEX, label_scale, (255, 255, 255), 1, cv2.LINE_AA)


@dataclass
class LimbGuide:
    pairs: list = field(default_factory=list)
    hold: list = field(default_factory=list)
    fit: dict | None = None
    saved: bool = False
    notice_until: float = 0
    status: str = "Face the camera"
    last_aligned_time: float | None = None
    last_device_time: int | None = None
    last_sample_capture: float | None = None
    pose_error_deg: float | None = None
    pose_error_in_image: bool = False
    front_torso_width_ratio: float | None = None
    projected_fit: bool | None = None
    needs_shared_hold: bool = False
    axis_spread_deg: float | None = None
    axis_travel_deg: float | None = None
    quaternion_rotation_deg: float | None = None
    stability_reason: str = "Waiting for paired samples"


class HeldPoseAlignment:
    def __init__(self, limbs=ACTIVE_LIMBS, path=CALIBRATION_PATH, *, alignments=None):
        self.capture_holds = True
        self.path = None if path is None else Path(path)
        self.limbs = {name: LimbGuide() for name in limbs}
        self.last_capture = None
        self.matched_samples = {}
        self.pose_timing_status = "no pose"
        self.last_observation = -math.inf
        self.camera_locked = False
        self.fit_validator = None  # Optional shared-reference check before saving.
        if self.path is None:
            for name, fit in (alignments or {}).items():
                self.limbs[name].fit = fit
                self.limbs[name].saved = True
            return
        try:
            data = self._read()
            for name, guide in self.limbs.items():
                fit = data.get("alignments", {}).get(name, {})
                device = data.get("imu_devices", {}).get(name, LEGACY_IMU_NUMBER_BY_LIMB.get(name))
                if (isinstance(fit, dict) and fit.get("method") in SAVED_METHODS
                        and device == IMU_NUMBER_BY_LIMB.get(name)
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
                or not isinstance(data.get("imu_devices", {}), dict)
                or not isinstance(data.get("invalid_placements", []), list)):
            raise ValueError("unsupported fusion calibration format")
        return data

    def _save(self, name, fit):
        if self.path is None:
            return  # The live capture saves named calibrations as a single profile.
        data = self._read()
        data.setdefault("alignments", {})[name] = fit
        data.setdefault("imu_devices", {})[name] = IMU_NUMBER_BY_LIMB[name]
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

    def update(self, capture, now, landmarks, xyz, imu, unstable, *, image_points=None):
        # The MX backend may serve a cached result on successive display frames.
        pixels = np.asarray(image_points, dtype=float) if image_points is not None else None
        if pixels is not None and pixels.shape != (33, 2):
            pixels = None
        projected = pixels is not None
        pose_available = landmarks is not None and (projected or xyz is not None)
        repeated = self.last_capture == capture
        valid_age = 0 <= now - capture <= MAX_HOLD_GAP_S
        fresh = not repeated and valid_age
        self.pose_timing_status = ""
        if not pose_available:
            self.pose_timing_status = "no pose"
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
                aligned_time = sample["host_aligned_time"]
                if guide.last_aligned_time is not None and aligned_time < guide.last_aligned_time:
                    # A cached pose can select an older packet. It is not a reboot.
                    continue
                guide.last_aligned_time = aligned_time
                self.matched_samples[name] = sample
                # Saved limbs also need reset detection; otherwise their early
                # return below would keep an obsolete verified reference active.
                stamp = sample.get("device_timestamp_us")
                if guide.saved and stamp is not None:
                    if guide.last_device_time is not None and stamp < guide.last_device_time:
                        guide = LimbGuide(status="IMU clock restarted; new arms-down reference required",
                                          needs_shared_hold=True)
                        self.limbs[name] = guide
                    else:
                        guide.last_device_time = stamp
            if guide.needs_shared_hold:
                guide.status = "IMU clock restarted; new arms-down reference required"
                continue
            if not self.capture_holds or guide.saved or now < guide.notice_until:
                continue
            if fresh or not valid_age:
                guide.pose_error_deg = None
            if not pose_available or len(landmarks) < 33:
                guide.hold.clear()
                guide.status = "Face camera with torso and limb visible"
                continue
            if not fresh:
                if not valid_age:
                    guide.status = "Waiting for a fresh camera pose"
                continue
            prox, distal = JOINTS[name]
            side, kind = name.split("_")
            if guide.pairs and guide.projected_fit is not None and guide.projected_fit != projected:
                guide.hold.clear()
                guide.status = "Waiting for the same camera landmark source"
                continue
            step = len(guide.pairs)
            profile = step == 1 and projected
            shoulder, hip = (11, 23) if side == "left" else (12, 24)
            torso = (shoulder, hip) if profile else (11, 12, 23, 24)
            joints = (*torso, prox, distal)
            if any((getattr(landmarks[i], "visibility", 0) or 0) < .65
                   or (getattr(landmarks[i], "presence", 1) or 0) < .65
                   for i in joints):
                guide.hold.clear()
                guide.status = "Keep torso and both limb joints visible"
                continue
            if unstable.intersection((prox, distal)):
                if guide.hold and capture - guide.hold[-1][0] > MAX_HOLD_GAP_S:
                    guide.hold.clear()
                guide.status = "Hold paused: wireframe jitter"
                continue
            if sample is None:
                if guide.hold and capture - guide.hold[-1][0] > MAX_HOLD_GAP_S:
                    guide.hold.clear()
                guide.status = "Waiting for synchronized IMU"
                continue
            q = np.asarray(sample.get("quaternion", ()), float)
            if projected:
                # Both prompts put the limb in the image plane. Use the
                # upright torso for vertical and the side-on limb for heading.
                vector = pixels[distal] - pixels[prox] if profile else image_torso(pixels)
                direction = unit(np.r_[vector, 0.])
            else:
                direction = unit(xyz[distal] - xyz[prox])
            if q.shape != (4,) or not .8 <= np.linalg.norm(q) <= 1.2 or direction is None:
                guide.hold.clear()
                guide.status = "Waiting for valid orientation"
                continue
            self.last_observation = now
            self.camera_locked = True
            stamp = sample["device_timestamp_us"]
            if guide.last_device_time is not None and stamp < guide.last_device_time:
                self.limbs[name] = LimbGuide(status="IMU clock restarted; new arms-down reference required", needs_shared_hold=True)
                continue
            if stamp == guide.last_device_time:
                # A previously saved guide can retain its device stamp without
                # a calibration capture time. Do not count that cached packet
                # again or assume its age; wait for a genuinely new sample.
                if (guide.last_sample_capture is None
                        or capture - guide.last_sample_capture > MAX_HOLD_GAP_S):
                    guide.hold.clear()
                    guide.status = "Waiting for a new IMU batch"
                    continue
                new_sample = False
            else:
                new_sample = True
                guide.last_sample_capture = capture
            guide.last_device_time = stamp
            _, target = POSES[kind][step]
            if profile:
                width = torso_width_ratio(pixels)
                if (guide.front_torso_width_ratio is not None
                        and (width is None or width > PROFILE_WIDTH_FRACTION * guide.front_torso_width_ratio)):
                    guide.hold.clear()
                    guide.status = f"Turn your {side} side toward the camera"
                    continue
                # With the left side nearest the camera, forward projects
                # to screen-left. With the right side nearest it is reversed.
                sign = -1 if side == "left" else 1
                error = projected_profile_error(pixels, prox, distal, shoulder, hip,
                                                sign * target[2], target[1])
            elif projected:
                error = projected_down_error(pixels, prox, distal)
            else:
                axes = body_axes(xyz)
                if axes is not None and side == "right":
                    axes[0] *= -1
                error = None if axes is None else degrees_between(direction, unit(target @ axes))
            if error is None:
                guide.hold.clear()
                guide.status = "Waiting for valid orientation"
                continue
            if error > POSE_TOLERANCE_DEG:
                guide.hold.clear()
                guide.pose_error_deg = error
                guide.pose_error_in_image = projected
                guide.status = "Move into the indicated pose"
                continue
            if not new_sample:
                # BLE delivers samples in batches. Keep the pose cue or hold
                # visible between batches without counting the same pair twice.
                held = guide.hold[-1][0] - guide.hold[0][0] if guide.hold else 0.
                guide.status = f"Hold still  {min(held, HOLD_S):.1f} / {HOLD_S:.1f} s"
                continue
            self._hold(name, guide, capture, now, unit(q), direction, pixels)

        if all(g.saved for g in self.limbs.values()):
            self.camera_locked = False
        elif self.camera_locked and now - self.last_observation > 3:
            # Camera remains held by the live calibration flow. A brief loss of
            # observations invalidates the current hold, not the accepted down reference.
            for guide in self.limbs.values():
                if not guide.saved and not guide.needs_shared_hold:
                    guide.hold.clear()
                    guide.status = ("Side hold interrupted; retry pose 2 (arms-down kept)" if guide.pairs
                                    else "Waiting for visible limb and IMU")

    def _hold(self, name, guide, capture, now, q, direction, image_points):
        hold = guide.hold
        reference_q = guide.pairs[0][0] if guide.pairs else hold[0][1] if hold else q
        axis_sensor = rotation(reference_q).T @ np.array([0.,0.,-1.])
        quaternions = [item[1] for item in hold] + [q]
        axes = [unit(rotation(value) @ axis_sensor) for value in quaternions]
        metrics = axis_statistics(axes)
        guide.axis_spread_deg=metrics['spread_deg']
        guide.axis_travel_deg=metrics['travel_deg']
        guide.quaternion_rotation_deg=float(np.degrees(2*np.arccos(np.clip(abs(q@quaternions[0]),0,1))))
        guide.stability_reason="Forearm axis stable (twist ignored)"
        if hold:
            reason = None
            if capture-hold[-1][0]>MAX_HOLD_GAP_S:
                reason="Packet/pose gap"
            elif degrees_between(direction,hold[0][2])>HOLD_STABILITY_DEG:
                reason="Camera forearm direction moved"
            elif max(metrics['spread_deg'],metrics['travel_deg'])>HOLD_STABILITY_DEG:
                reason="IMU forearm axis moved; drift or real motion"
            if reason:
                hold.clear()
                guide.stability_reason=reason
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
        if not guide.pairs:
            if image_points is not None:
                guide.front_torso_width_ratio = torso_width_ratio(image_points)
            guide.projected_fit = image_points is not None
            guide.pairs.append((mean_q, mean_direction))
            guide.status = "Pose 1 captured"
            return
        try:
            fit = fit_holds([*guide.pairs, (mean_q, mean_direction)],
                            projected=image_points is not None)
        except ValueError as exc:
            guide.status = f"{exc}; retry side pose 2 (arms-down kept)"
            print(f"[fusion] {name}: {guide.status}")
            return
        if self.fit_validator is not None:
            failure = self.fit_validator(name, fit)
            if failure:
                guide.fit = None
                guide.saved = False
                guide.status = failure
                print(f"[fusion] {name}: {guide.status}")
                return
        try:
            self._save(name, fit)
        except (OSError, ValueError) as exc:
            guide.status = "Save failed; see terminal and repeat pose 2"
            print(f"[fusion] Could not save {name}: {exc}")
            return
        guide.fit = fit
        guide.saved = True
        guide.notice_until = now + 3
        guide.status = f"Alignment saved (fit error {fit['fit_error_degrees']:.0f} deg)"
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
        references = []
        normal_text = (255, 255, 255)
        for name, guide in self.limbs.items():
            if guide.saved and now >= guide.notice_until:
                continue
            poses = POSES[name.split("_")[1]]
            index = len(guide.pairs)
            label = name.replace("_", " ").title()
            if not self.capture_holds or guide.saved or now < guide.notice_until:
                lines.append(f"{label} - {guide.status}")
            else:
                status = guide.status
                if guide.pose_error_deg is not None:
                    source = "2D" if guide.pose_error_in_image else "3D"
                    status += f" | {source} {guide.pose_error_deg:.0f} deg off (limit {POSE_TOLERANCE_DEG})"
                prompt = f"{label} {index+1}/{len(poses)} - {poses[index][0]}"
                if index == 1:
                    side = name.split("_")[0]
                    prompt += f" ({side} side to camera)"
                lines.extend((prompt, status))
                picture = pose_reference(name, index)
                if picture is not None:
                    references.append((picture, label))
        if lines and any(not guide.saved for guide in self.limbs.values()):
            lines.insert(0, "Keep camera level | Stand upright | Turn side-on for pose 2")
        if timing:
            lines.extend(self.timing_lines(timing))
        height, width = frame.shape[:2]
        # Keep recording dimensions fixed between holds and after calibration.
        max_lines = 2 + 3 * len(self.limbs)
        output = cv2.copyMakeBorder(frame, 0, 22 * max_lines + 4, 0, 0,
                                    cv2.BORDER_CONSTANT, value=(25, 25, 25))
        reference_width = round(width * .35) if references and width >= 320 else 0
        text_width = width - reference_width
        for i, line in enumerate(lines):
            scale = min(.52, .52 * (text_width - 16) /
                        max(1, cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)[0][0]))
            cv2.putText(output, line, (8, height + 19 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, normal_text, 1, cv2.LINE_AA)
        if reference_width:
            columns = min(2, len(references))
            rows = (len(references) + columns - 1) // columns
            card_width = reference_width // columns
            card_height = (output.shape[0] - height) // rows
            for index, (picture, label) in enumerate(references):
                row, column = divmod(index, columns)
                draw_pose_reference(output, picture, label, text_width + column * card_width,
                                    height + row * card_height, card_width, card_height)
        return output
