"""Guide wearable alignment, detect limb occlusion and pass through camera points."""

import numpy as np

from pose_cpu import LIMB_JOINTS
from held_pose_alignment import HeldPoseAlignment

ENTER_FRAMES = 2
EXIT_FRAMES = 2
OCCLUSION_PROX_THRESHOLD_ARM = 0.7
OCCLUSION_DIST_THRESHOLD_ARM = 0.2
OCCLUSION_PROX_THRESHOLD_LEG = 0.8
OCCLUSION_DIST_THRESHOLD_LEG = 0.2


# placement -> (anchor, proximal, distal, upper bone key, lower bone key)
LIMBS = {
    "left_forearm": (11, 13, 15, "left_upper_arm", "left_forearm"),
    "right_forearm": (12, 14, 16, "right_upper_arm", "right_forearm"),
    "left_calf": (23, 25, 27, "left_thigh", "left_calf"),
    # "right_calf": (24, 26, 28, "right_thigh", "right_calf"),
}


def apply_imu_correction(limb, reason):
    """Log when the future camera correction would run."""
    print(f"[fusion placeholder] limb={limb} reason={reason}")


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
        self.last_metadata = {}

    def fuse(self, camera_points, landmarks, world_landmarks, imu_samples,
             capture_time, image_size, *, unstable_joints=None, pose_time=None):
        points = list(camera_points) if camera_points is not None else None
        self.last_metadata = {i: {"source": "camera", "confidence":
            float(getattr(lm, "visibility", 0.) or 0.)}
            for i, lm in enumerate(landmarks)} if landmarks is not None else {}
        xyz = world_points(world_landmarks) if self.enabled else None
        if self.enabled:
            self.guide.update(capture_time if pose_time is None else pose_time, capture_time,
                              landmarks, xyz, imu_samples or {},
                              set() if unstable_joints is None else set(unstable_joints))
        if (points is None or not self.enabled or landmarks is None
                or xyz is None or image_size is None):
            for state in self.modes.values():
                state.update(mode="camera", pending_mode="camera", mode_frames=0)
            return points

        for name, (_, prox, distal, _, _) in LIMBS.items():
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

            print(f"[fusion] {name}: mode={state['mode']} "
                f"(joint {prox} visibility={visibility_prox:.2f}, "
                f"joint {distal} visibility={visibility_distal:.2f})")

        if unstable_joints is not None:
            unstable = set(unstable_joints)
            for limb, joints in LIMB_JOINTS.items():
                if unstable.intersection(joints):
                    apply_imu_correction(limb, "jitter")
                elif (limb.endswith("_forearm")
                      and self.modes.get(limb, {}).get("mode") == "occlusion"):
                    apply_imu_correction(limb, "occlusion")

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
              unstable_joints=None, pose_time=None):
    """Drop-in replacement; old four-argument calls are camera-only safe."""
    return _default_engine.fuse(camera_points, camera_landmarks, world_landmarks,
                                imu_samples, frame_time, image_size,
                                unstable_joints=unstable_joints, pose_time=pose_time)
