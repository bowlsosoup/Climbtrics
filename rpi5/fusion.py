"""Guide wearable alignment and correct unreliable camera limb points."""

from collections import deque
import time

import numpy as np

from pose_cpu import LIMB_JOINTS
from held_pose_alignment import HeldPoseAlignment, MAX_PAIR_AGE_S, degrees_between, rotation, unit
from sensors import closest_imu_sample, wait_for_imu_samples

ENTER_FRAMES = 2
EXIT_FRAMES = 2
OCCLUSION_PROX_THRESHOLD_ARM = 0.7
OCCLUSION_DIST_THRESHOLD_ARM = 0.2
OCCLUSION_PROX_THRESHOLD_LEG = 0.8
OCCLUSION_DIST_THRESHOLD_LEG = 0.2
VISIBLE_CONFIDENCE = 0.65
MAX_UPPER_SEGMENT_AGE_S = 1.25
FUSION_MAX_ANGLE_DEG = 10.0
FUSION_MAX_IMU_SKEW_S = 0.020
FUSION_TARGET_IMU_SKEW_S = 0.005
FUSION_MAX_WAIT_S = 0.150


# Shoulder/hip, elbow/knee, wrist/ankle, then the points attached to that tip.
LIMBS = {
    "left_forearm": (11, 13, 15, (17, 19, 21)),
    "right_forearm": (12, 14, 16, (18, 20, 22)),
    "left_calf": (23, 25, 27, (29, 31)),
}


def visible_joint(index, landmarks, pixels, image_size, unstable, threshold=VISIBLE_CONFIDENCE):
    x, y = pixels[index]
    width, height = image_size
    lm = landmarks[index]
    return (index not in unstable and 0 <= x < width and 0 <= y < height
            and (getattr(lm, "visibility", 0.) or 0.) >= threshold
            and (getattr(lm, "presence", 1.) or 0.) >= threshold)


def aligned_direction(fit, sample):
    try:
        q = np.asarray(sample.get("quaternion", ()), dtype=float)
        if q.shape != (4,) or not .8 <= np.linalg.norm(q) <= 1.2:
            return None
        axis = np.asarray(fit["axis_sensor"], dtype=float)
        mapping = np.asarray(fit["reference_to_camera"], dtype=float)
        if axis.shape != (3,) or mapping.shape != (3, 3):
            return None
        return unit(mapping @ (rotation(unit(q)) @ axis))
    except (KeyError, ValueError, TypeError):
        return None


def world_points(world_landmarks):
    if world_landmarks is None or len(world_landmarks) < 33:
        return None
    points = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks[:33]], dtype=float)
    return points if np.all(np.isfinite(points)) else None


class LimbFusion:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.guide = HeldPoseAlignment()
        self.modes = {name: {"mode": "camera", "pending_mode": "camera", "mode_frames": 0}
                      for name in LIMBS}
        self.geometry = {}
        self.last_metadata = {}

    def update_geometry(self, name, pixels, visible, torso_px, pose_time):
        """Keep image-space segment proportions from reliable camera frames."""
        history = self.geometry.setdefault(name, {
            "lengths": deque(maxlen=30), "upper": None, "attached": {},
            "last_pose": None,
        })
        if history["last_pose"] == pose_time:
            return history
        history["last_pose"] = pose_time
        anchor, proximal, distal, attached = LIMBS[name]
        if visible[anchor] and visible[proximal]:
            upper = (pixels[proximal] - pixels[anchor]) / torso_px
            if .12 < np.linalg.norm(upper) < 1.3:
                history["upper"] = (pose_time, upper)
        if visible[proximal] and visible[distal]:
            length = np.linalg.norm(pixels[distal] - pixels[proximal]) / torso_px
            if .12 < length < 1.3:
                history["lengths"].append(length)
        if visible[distal]:
            for index in attached:
                offset = (pixels[index] - pixels[distal]) / torso_px
                if visible[index] and np.linalg.norm(offset) < .45:
                    history["attached"][index] = offset
        return history

    def apply_imu_correction(self, name, reason, points, pixels, torso_px, correction, sample):
        origin, camera_direction, image_direction, history = correction
        if sample is None:
            return
        guide = self.guide.limbs[name]
        direction = aligned_direction(guide.fit, sample)
        if direction is None:
            return

        _, proximal, distal, _ = LIMBS[name]
        length = float(np.percentile(history["lengths"], 85)) * torso_px
        tip = origin + length * direction[:2]
        drawn_origin = np.rint(origin)
        drawn_tip = np.rint(tip)
        drawn_direction = unit(drawn_tip - drawn_origin)
        # A small spatial angle can still swing a foreshortened limb in the image.
        if (degrees_between(camera_direction, direction) > FUSION_MAX_ANGLE_DEG
                or drawn_direction is None
                or degrees_between(image_direction, drawn_direction) > FUSION_MAX_ANGLE_DEG):
            return

        if not np.array_equal(drawn_origin, pixels[proximal]):
            points[proximal] = tuple(int(v) for v in drawn_origin)
            self.last_metadata[proximal]["source"] = "predicted_proximal"
        points[distal] = tuple(int(v) for v in drawn_tip)
        self.last_metadata[distal].update(source="imu", limb=name, reason=reason)
        for index, offset in history["attached"].items():
            points[index] = tuple(int(v) for v in np.rint(tip + torso_px * offset))
            self.last_metadata[index]["source"] = "imu_attached"

    def fuse(self, camera_points, landmarks, world_landmarks, imu_samples,
             capture_time, image_size, *, unstable_joints=None, pose_time=None, wait_for_imu=False):
        points = list(camera_points) if camera_points is not None else None
        pose_time = capture_time if pose_time is None else pose_time
        unstable = set() if unstable_joints is None else set(unstable_joints)
        self.last_metadata = {i: {"source": "camera", "confidence":
            float(getattr(lm, "visibility", 0.) or 0.)}
            for i, lm in enumerate(landmarks)} if landmarks is not None else {}
        xyz = world_points(world_landmarks) if self.enabled else None
        if self.enabled:
            self.guide.update(pose_time, capture_time, landmarks, xyz, imu_samples or {}, unstable,
                              image_points=points)
        if (points is None or len(points) < 33 or not self.enabled or landmarks is None
                or len(landmarks) < 33 or image_size is None):
            for state in self.modes.values():
                state.update(mode="camera", pending_mode="camera", mode_frames=0)
            self.geometry.clear()
            return points

        for name, (_, prox, distal, _) in LIMBS.items():
            state = self.modes[name]
            visibility_prox = float(getattr(landmarks[prox], "visibility", 0) or 0)
            visibility_distal = float(getattr(landmarks[distal], "visibility", 0) or 0)

            next_mode = state["mode"]
            if name.endswith("_forearm"):
                if visibility_prox < OCCLUSION_PROX_THRESHOLD_ARM or visibility_distal < OCCLUSION_DIST_THRESHOLD_ARM:
                    next_mode = "occlusion"
                else:
                    next_mode = "camera"
            else:
                if visibility_prox < OCCLUSION_PROX_THRESHOLD_LEG or visibility_distal < OCCLUSION_PROX_THRESHOLD_LEG:
                    next_mode = "occlusion"
                else:
                    next_mode = "camera"
            if next_mode != state["pending_mode"]:
                state["pending_mode"] = next_mode
                state["mode_frames"] = 0
            state["mode_frames"] += 1
            required_frames = EXIT_FRAMES if next_mode == "camera" else ENTER_FRAMES
            if next_mode != state["mode"] and state["mode_frames"] >= required_frames:
                state["mode"] = next_mode

        if not 0 <= capture_time - pose_time <= MAX_PAIR_AGE_S:
            return points

        pixels = np.asarray(camera_points[:33], dtype=float)
        if pixels.shape != (33, 2):
            return points
        visible = [visible_joint(i, landmarks, pixels, image_size, unstable) for i in range(33)]
        for name, (_, proximal, _, _) in LIMBS.items():
            threshold = OCCLUSION_PROX_THRESHOLD_ARM if name.endswith("_forearm") else OCCLUSION_PROX_THRESHOLD_LEG
            visible[proximal] = visible_joint(proximal, landmarks, pixels, image_size, unstable, threshold)
        torso_lengths = []
        for shoulder, hip in ((11, 23), (12, 24)):
            if visible[shoulder] and visible[hip]:
                length = np.linalg.norm(pixels[hip] - pixels[shoulder])
                if length >= 8:
                    torso_lengths.append(length)
        if not torso_lengths:
            return points
        torso_px = float(np.mean(torso_lengths))

        corrections = {}
        for name, guide in self.guide.limbs.items():
            if name not in LIMBS:
                continue
            history = self.update_geometry(name, pixels, visible, torso_px, pose_time)
            if unstable_joints is None:
                continue
            if unstable.intersection(LIMB_JOINTS[name]):
                reason = "jitter"
            elif name.endswith("_forearm") and self.modes[name]["mode"] == "occlusion":
                reason = "occlusion"
            else:
                continue
            if not guide.saved or guide.fit is None or not history["lengths"] or xyz is None:
                continue
            anchor, proximal, distal, _ = LIMBS[name]
            camera_direction = unit(xyz[distal] - xyz[proximal])
            image_direction = unit(pixels[distal] - pixels[proximal])
            if camera_direction is None or image_direction is None:
                continue
            origin = pixels[proximal]
            if not visible[proximal]:
                upper = history["upper"]
                if (not visible[anchor] or upper is None
                        or not 0 <= pose_time - upper[0] <= MAX_UPPER_SEGMENT_AGE_S):
                    continue
                origin = pixels[anchor] + torso_px * upper[1]
            corrections[name] = (reason, (origin, camera_direction, image_direction, history))

        if not corrections:
            return points

        if wait_for_imu:
            deadline = min(time.monotonic() + FUSION_MAX_WAIT_S, pose_time + MAX_PAIR_AGE_S)
            matches = wait_for_imu_samples(corrections, pose_time, deadline=deadline,
                                           max_delta_s=FUSION_MAX_IMU_SKEW_S,
                                           target_delta_s=FUSION_TARGET_IMU_SKEW_S)
        else:
            matches = {name: closest_imu_sample((imu_samples or {}).get(name, ()),
                                                pose_time, FUSION_MAX_IMU_SKEW_S)
                       for name in corrections}
        for name, (reason, correction) in corrections.items():
            self.apply_imu_correction(name, reason, points, pixels, torso_px, correction, matches.get(name))

        return points


_default_engine = LimbFusion(enabled=False)


def enable_fusion(enabled=True):
    _default_engine.enabled = bool(enabled)
    print(f"[fusion] correction {'enabled' if enabled else 'disabled'}")
    if enabled:
        print("[fusion] Face the camera for guided alignment; press C to recalibrate.")
        return _default_engine.guide


def save_fusion_calibration():
    """Each validated limb is saved immediately by the guide."""


def fusion_metadata():
    return _default_engine.last_metadata


def fuse_pose(camera_points, camera_landmarks, sensor_snapshot, frame_time,
              *, world_landmarks=None, image_size=None, imu_samples=None,
              unstable_joints=None, pose_time=None, wait_for_imu=False):
    """Drop-in replacement; old four-argument calls are camera-only safe."""
    return _default_engine.fuse(camera_points, camera_landmarks, world_landmarks,
                                imu_samples, frame_time, image_size,
                                unstable_joints=unstable_joints, pose_time=pose_time,
                                wait_for_imu=wait_for_imu)
