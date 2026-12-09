"""Standing-pose measurements used to calibrate wireframe tracking."""

import numpy as np
import time

from pose_layout import BODY_JOINTS, TORSO
from pose_motion import calculate_angle

CALIBRATION_SECONDS = 2.0
MAX_SAMPLE_GAP_S = 0.25
STILLNESS_FRACTION = 0.08
MIN_STRAIGHT_ANGLE = 155
CALIBRATION_DEBUG = False
CALIBRATION_DEBUG_INTERVAL_S = 1.0
ARMS = ((11, 13, 15), (12, 14, 16))
LEGS = ((23, 25, 27), (24, 26, 28))
CALIBRATION_JOINTS = [index for limb in ARMS + LEGS for index in limb]
BODY_SEGMENTS = {
    "shoulder_width": (11, 12),
    "left_torso": (11, 23),
    "hip_width": (23, 24),
    "right_torso": (12, 24),
    "left_upper_arm": (11, 13),
    "right_upper_arm": (12, 14),
    "left_forearm": (13, 15),
    "right_forearm": (14, 16),
    "left_thigh": (23, 25),
    "right_thigh": (24, 26),
    "left_shin": (25, 27),
    "right_shin": (26, 28),
    "left_ankle_heel": (27, 29),
    "left_heel_toe": (29, 31),
    "left_ankle_toe": (27, 31),
    "right_ankle_heel": (28, 30),
    "right_heel_toe": (30, 32),
    "right_ankle_toe": (28, 32),
}


def torso_geometry(points):
    torso = points[list(TORSO)]
    shoulders = torso[:2].mean(axis=0)
    hips = torso[2:].mean(axis=0)
    span = np.linalg.norm(hips - shoulders)
    widths = np.array([np.linalg.norm(torso[0] - torso[1]), np.linalg.norm(torso[2] - torso[3])])
    return shoulders, hips, span, widths


def inside_torso(points, point, padding=.10, above_shoulders=.35):
    """Wrist occlusion envelope: includes head height, with unchanged side bounds."""
    shoulders, hips, span, widths = torso_geometry(points)
    if span <= 8 or np.min(widths) <= 3 or not np.all(np.isfinite(point)):
        return False
    down = (hips - shoulders) / span
    across = np.array([down[1], -down[0]])
    t = np.dot(point - shoulders, down) / span
    if not -above_shoulders <= t <= 1 + padding:
        return False
    center = shoulders + np.clip(t, 0, 1) * (hips - shoulders)
    shoulder_width = abs(np.dot(points[12] - points[11], across))
    hip_width = abs(np.dot(points[24] - points[23], across))
    half_width = .5 * ((1 - np.clip(t, 0, 1)) * shoulder_width + np.clip(t, 0, 1) * hip_width)
    return bool(abs(np.dot(point - center, across)) <= half_width + padding * max(widths))


def upright(points):
    return points[[11, 12], 1].mean() < points[[23, 24], 1].mean()


class StandingCalibration:
    def __init__(self):
        self.last_time = None
        self._last_debug = float("-inf")
        self._last_reset = "initial hold"
        self.reset_hold()

    def _debug(self, message):
        now = time.monotonic()
        if CALIBRATION_DEBUG and now - self._last_debug >= CALIBRATION_DEBUG_INTERVAL_S:
            print(f"[Standing calibration] {message} | last reset: {self._last_reset}", flush=True)
            self._last_debug = now

    def reset_hold(self):
        self.started = None
        self.reference = None
        self.measurements = []

    def observe(self, points, pose_time, frame_time, width, height, arm_imu, imu_samples):
        if points is None or frame_time - pose_time > MAX_SAMPLE_GAP_S:
            self._last_reset = ("no usable camera pose" if points is None else
                                f"pose age {frame_time - pose_time:.3f}s > {MAX_SAMPLE_GAP_S:.2f}s")
            self._debug(self._last_reset)
            self.reset_hold()
            return None
        if self.last_time is not None:
            if pose_time <= self.last_time:
                self._debug(f"waiting for a new pose timestamp (delta {pose_time - self.last_time:.3f}s)")
                return None
            if pose_time - self.last_time > MAX_SAMPLE_GAP_S:
                self._last_reset = f"pose gap {pose_time - self.last_time:.3f}s > {MAX_SAMPLE_GAP_S:.2f}s"
                self.reset_hold()
        self.last_time = pose_time
        shoulders, hips, span, widths = torso_geometry(points)
        joints = points[CALIBRATION_JOINTS]
        reasons = []
        if shoulders[1] >= hips[1]:
            reasons.append("shoulders are not above hips")
        if np.any(widths <= 0):
            reasons.append(f"invalid shoulder/hip widths {widths.round(1)}px")
        if abs(shoulders[0] - hips[0]) > 0.35 * span:
            reasons.append(f"torso lean {abs(shoulders[0] - hips[0]):.1f}px > {0.35 * span:.1f}px")
        for index in CALIBRATION_JOINTS:
            if np.any(points[index] < 0) or np.any(points[index] >= (width, height)):
                reasons.append(f"{BODY_JOINTS[index]} outside image at {points[index].round(1)}")
        reasons.extend(self._limb_failures(points, span))
        if reasons:
            self._last_reset = "; ".join(reasons)
            self._debug(f"pose rejected: {self._last_reset}")
            self.reset_hold()
            return None

        if self.reference is None or np.max(np.linalg.norm(joints - self.reference, axis=1)) > STILLNESS_FRACTION * span:
            if self.reference is not None:
                distances = np.linalg.norm(joints - self.reference, axis=1)
                worst = int(np.argmax(distances))
                self._last_reset = (f"{BODY_JOINTS[CALIBRATION_JOINTS[worst]]} moved "
                                    f"{distances[worst]:.1f}px > {STILLNESS_FRACTION * span:.1f}px")
            self.reset_hold()
            self.reference = joints
            self.started = pose_time
        self.measurements.append([np.linalg.norm(points[a] - points[b]) / span for a, b in BODY_SEGMENTS.values()])
        baseline_ready = arm_imu is None or arm_imu.observe_baseline(
            imu_samples, pose_time, self.started, CALIBRATION_SECONDS,
        )
        if pose_time - self.started < CALIBRATION_SECONDS or not baseline_ready:
            imu_status = (arm_imu.baseline_diagnostics(pose_time, imu_samples)
                          if arm_imu is not None else "IMU not required")
            self._debug(f"hold {pose_time - self.started:.2f}/{CALIBRATION_SECONDS:.1f}s, "
                        f"{len(self.measurements)} poses; {imu_status}")
            return None
        self._debug("standing calibration complete; starting arm sweeps")
        return dict(zip(BODY_SEGMENTS, np.median(self.measurements, axis=0))), float(widths[0])

    @staticmethod
    def _limbs_down(points, span):
        return not StandingCalibration._limb_failures(points, span)

    @staticmethod
    def _limb_failures(points, span):
        failures = []
        for upper, middle, lower in ARMS + LEGS:
            a, b, c = points[[upper, middle, lower]]
            angle = calculate_angle(a, b, c)
            name = BODY_JOINTS[middle]
            if not a[1] < b[1] < c[1]:
                failures.append(f"{name}: not pointing down (Y {a[1]:.0f}, {b[1]:.0f}, {c[1]:.0f})")
            if angle is None:
                failures.append(f"{name}: angle unavailable")
            elif angle < MIN_STRAIGHT_ANGLE:
                failures.append(f"{name}: angle {angle:.1f}deg < {MIN_STRAIGHT_ANGLE}deg")
            if abs(c[0] - a[0]) > 0.35 * span:
                failures.append(f"{name}: sideways offset {abs(c[0] - a[0]):.1f}px > {0.35 * span:.1f}px")
        return failures
