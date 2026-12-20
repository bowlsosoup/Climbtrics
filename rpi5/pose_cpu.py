from collections import deque
from statistics import median

import os
import cv2
# import mediapipe as mp
import numpy as np
from pathlib import Path

from pose_layout import BODY_CONNECTIONS, BODY_INDICES, TORSO
# Which pose model runs. Default is the MemryX accelerator; set
# POSE_BACKEND=mediapipe to run the original CPU MediaPipe version instead
# (needs `pip install mediapipe` and pose_landmarker_lite.task) for comparison.
BACKEND = os.environ.get("POSE_BACKEND", "mx").lower()

# MODEL_PATH = "pose_landmarker_lite.task"
ELBOW_THRESHOLD = 90.0
BENT_DURATION = 3.0
MIN_VISIBILITY = 0.5
EMG_DOMINANT_LEG_THRESHOLD = 0.30  # 30%

LIMB_JOINTS = {
    "left_forearm": (11, 13, 15),
    "right_forearm": (12, 14, 16),
    "left_calf": (23, 25, 27, 29),
    "right_calf": (24, 26, 28, 30),
}

if BACKEND != "mx":
    import mediapipe as mp
    RPI5 = Path(__file__).resolve().parent
    MODEL_PATH = str(RPI5 / "mx_models" / "pose_landmarker_lite.task")
    # MODEL_PATH = "pose_landmarker_lite.task"

def create_pose_landmarker(*, num_poses=1):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)

def detect_pose(frame, landmarker, timestamp_ms):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return landmarker.detect_for_video(image, timestamp_ms)


def landmarks_to_points(landmarks, width, height):
    return [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]


# 1.0 is hip height; 1.35 aims another 35% of torso height below the hips.
TRACKING_TORSO_FRACTION = 1.35
TRACKING_SHOULDER_MARGIN = .25


def track_point(landmarks, *, points=None, image_size=None):
    """Track below the hips so calves and feet have more space in the image."""
    visible = [
        i for i in TORSO
        if landmarks[i].visibility is None or landmarks[i].visibility > MIN_VISIBILITY
    ]
    if len(visible) < 2:
        return None
    if points is not None:
        width, height = image_size
        coordinates = {i: (points[i][0] / width, points[i][1] / height) for i in visible}
    else:
        coordinates = {i: (landmarks[i].x, landmarks[i].y) for i in visible}
    weights = {i: 4.0 if i in (23, 24) else 1.0 for i in visible}
    total = sum(weights.values())
    x = sum(weights[i] * coordinates[i][0] for i in visible) / total
    y = sum(weights[i] * coordinates[i][1] for i in visible) / total
    shoulders = [coordinates[i][1] for i in (11, 12) if i in coordinates]
    hips = [coordinates[i][1] for i in (23, 24) if i in coordinates]
    if shoulders and hips:
        shoulder_y = sum(shoulders) / len(shoulders)
        hip_y = sum(hips) / len(hips)
        if hip_y > shoulder_y:
            y = shoulder_y + TRACKING_TORSO_FRACTION * (hip_y - shoulder_y)
    # Keep shoulder headroom when both anchors are reliable. This caps only
    # vertical aiming; the lower-body target and horizontal steering stay intact.
    reliable_shoulders=all(i in coordinates and
        float(getattr(landmarks[i],'visibility',0.) or 0.)>=.75 and
        float(getattr(landmarks[i],'presence',1.) or 0.)>=.75 for i in (11,12))
    if reliable_shoulders and hips:
        shoulder_y=min(coordinates[i][1] for i in (11,12))
        torso_height=sum(hips)/len(hips)-sum(shoulders)/len(shoulders)
        if .08<=torso_height<=.75:
            framing_target=.5+(shoulder_y-TRACKING_SHOULDER_MARGIN)
            y=min(y,max(.05,min(.95,framing_target)))
    return x, y


class WireframeJitterCheck:
    """Flag abrupt image motion when the 3D pose also distorts a body segment."""

    TRACKED_JOINTS = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30])
    TRACKED_SEGMENTS = np.array([
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (27, 29), (24, 26), (26, 28), (28, 30),
    ])
    WINDOW_FRAMES = 5
    JITTER_HITS = 2
    JITTER_FRACTION = 0.03
    MIN_JITTER_PIXELS = 2.0
    JUMP_FRACTION = 0.10
    MIN_JUMP_PIXELS = 6.0
    MAX_FRAME_GAP = 0.25
    LENGTH_WINDOW_FRAMES = 9
    MIN_LENGTH_FRAMES = 3
    LENGTH_CHANGE_FRACTION = 0.05
    MIN_LENGTH_CHANGE_METRES = 0.01

    def __init__(self):
        self.frames = deque(maxlen=3)
        self.recent_errors = deque(maxlen=self.WINDOW_FRAMES)
        self.segment_lengths = [
            deque(maxlen=self.LENGTH_WINDOW_FRAMES) for _ in self.TRACKED_SEGMENTS
        ]

    def _reset(self):
        self.frames.clear()
        self.recent_errors.clear()
        for history in self.segment_lengths:
            history.clear()

    def update(self, points, timestamp, world_landmarks=None, *, moving_limbs=()):
        pixels = np.array(points, dtype=float)
        if (pixels.shape != (33, 2) or not np.all(np.isfinite(pixels))
                or world_landmarks is None or len(world_landmarks) != 33):
            self._reset()
            return ()
        paused_joints = np.zeros(len(pixels), dtype=bool)
        for limb in moving_limbs:
            paused_joints[list(LIMB_JOINTS.get(limb, ()))] = True
        active_joints = self.TRACKED_JOINTS[~paused_joints[self.TRACKED_JOINTS]]
        xyz = np.array([(lm.x, lm.y, lm.z) for lm in world_landmarks], dtype=float)
        if not np.all(np.isfinite(xyz[active_joints])):
            self._reset()
            return ()

        if self.frames and not 0 < timestamp - self.frames[-1][0] <= self.MAX_FRAME_GAP:
            self._reset()

        self.frames.append((timestamp, pixels, paused_joints))
        # Clear old votes only for the moving joints.
        for errors in self.recent_errors:
            errors[paused_joints[self.TRACKED_JOINTS]] = False

        # Projected lengths change as a limb turns. Compare world lengths instead.
        start, end = self.TRACKED_SEGMENTS.T
        lengths = np.linalg.norm(xyz[end] - xyz[start], axis=1)
        active_segments = ~(paused_joints[start] | paused_joints[end])
        stretched = np.zeros(len(lengths), dtype=bool)
        for idx in np.flatnonzero(active_segments):
            history = self.segment_lengths[idx]
            if len(history) >= self.MIN_LENGTH_FRAMES:
                baseline = median(history)
                tolerance = max(self.MIN_LENGTH_CHANGE_METRES,
                                self.LENGTH_CHANGE_FRACTION * baseline)
                stretched[idx] = abs(lengths[idx] - baseline) > tolerance
            history.append(lengths[idx])
        if len(self.frames) < 3:
            return ()
        distorted = np.isin(self.TRACKED_JOINTS, self.TRACKED_SEGMENTS[stretched])

        (first_time, first, _), (previous_time, previous, _), _ = self.frames
        # Motion prediction requires three quiet frames for each joint.
        recently_paused = np.logical_or.reduce([paused for _, _, paused in self.frames])
        eligible = distorted & ~recently_paused[self.TRACKED_JOINTS]
        # Predict from the last two frames, accounting for uneven frame times.
        step = (timestamp - previous_time) / (previous_time - first_time)
        predicted = previous + (previous - first) * step
        error = np.linalg.norm((pixels - predicted)[self.TRACKED_JOINTS], axis=1)

        # Shoulder-to-hip length keeps the thresholds comparable across distances.
        torso_lengths = []
        for _, frame, paused in self.frames:
            usable = ~(paused[[11, 12]] | paused[[23, 24]])
            lengths_px = np.linalg.norm(frame[[11, 12]] - frame[[23, 24]], axis=1)
            torso_lengths.extend(lengths_px[usable])
        torso_scale = float(np.median(torso_lengths)) if torso_lengths else 0.0
        jitter_threshold = max(self.MIN_JITTER_PIXELS, self.JITTER_FRACTION * torso_scale)
        self.recent_errors.append(eligible & (error >= jitter_threshold))
        jitter = np.count_nonzero(self.recent_errors, axis=0) >= self.JITTER_HITS
        jump = error >= max(self.MIN_JUMP_PIXELS, self.JUMP_FRACTION * torso_scale)
        return tuple(self.TRACKED_JOINTS[eligible & (jitter | jump)])


# def arm_direction(elbow, wrist):
#     dx = wrist[0] - elbow[0]
#     dy = wrist[1] - elbow[1]
#     if abs(dx) > abs(dy):
#         return "T POSE"
#     return "UP" if dy < 0 else "DOWN"


# def calculate_angle(a, b, c):
#     ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
#     bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
#     denom = np.linalg.norm(ba) * np.linalg.norm(bc)
#     if denom < 1e-6:
#         return None
#     cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
#     return float(np.degrees(np.arccos(cosine)))

# def detect_supporting_leg(left_emg, right_emg):
#     if left_emg is None or right_emg is None:
#         return "UNKNOWN"

#     if left_emg > right_emg * (1 + EMG_DOMINANT_LEG_THRESHOLD):
#         return "LEFT"

#     if right_emg > left_emg * (1 + EMG_DOMINANT_LEG_THRESHOLD):
#         return "RIGHT"

#     return "BALANCED"

def create_pose_state():
    return {
        "last_left_arm": None,
        "last_right_arm": None,
        "left_bent_start": None,
        "right_bent_start": None,
    }


def reset_pose_state(state):
    state["left_bent_start"] = None
    state["right_bent_start"] = None


# def analyze_pose(points, state, now):
#     left_arm = arm_direction(points[13], points[15])
#     right_arm = arm_direction(points[14], points[16])
#     if left_arm != state["last_left_arm"] or right_arm != state["last_right_arm"]:
#         print(f"Left arm: {left_arm} | Right arm: {right_arm}")
#         state["last_left_arm"] = left_arm
#         state["last_right_arm"] = right_arm

#     left_angle = calculate_angle(points[11], points[13], points[15])
#     right_angle = calculate_angle(points[12], points[14], points[16])

#     # Don't warn when the forearm points down
#     for side, angle, direction in (
#         ("left", left_angle, left_arm),
#         ("right", right_angle, right_arm),
#     ):
#         key = f"{side}_bent_start"
#         if angle is not None and angle < ELBOW_THRESHOLD and direction != "DOWN":
#             if state[key] is None:
#                 state[key] = now
#         else:
#             state[key] = None

#     # Warn when both elbows have been bent for 3 seconds
#     extend_arms = all(
#         state[f"{side}_bent_start"] is not None
#         and now - state[f"{side}_bent_start"] >= BENT_DURATION
#         for side in ("left", "right")
#     )
#     return {
#         "left_arm": left_arm, "right_arm": right_arm,
#         "left_elbow": left_angle, "right_elbow": right_angle,
#         "extend_arms": extend_arms,
#     }


def draw_pose(frame, points, *, emg_rms=None, emg_full_scale=None, labels=True, color=None, jump_joints=()):
    segment_colors = {}
    limb_segments = (
        ("left_forearm", (13, 15)),
        ("right_forearm", (14, 16)),
        ("left_calf", (25, 27)),
        ("right_calf", (26, 28)),
    )
    for limb, segment in limb_segments:
        rms = (emg_rms or {}).get(limb)
        full_scale = (emg_full_scale or {}).get(limb)
        if rms is None or not np.isfinite(rms) or not full_scale or not np.isfinite(full_scale):
            continue
        level = float(np.clip(rms / full_scale, 0, 1))
        segment_colors[segment] = (
            0, round(255 * min(1, 2 * (1 - level))), round(255 * min(1, 2 * level))
        )

    for a, b in BODY_CONNECTIONS:
        cv2.line(
            frame,
            points[a],
            points[b],
            color if color is not None else segment_colors.get((a, b), (0, 255, 0)),
            2
        )

    jump_joints = set(jump_joints)
    point_color = (0, 255, 255) if color is None else color
    for index in BODY_INDICES:
        point = points[index]
        cv2.circle(
            frame,
            point,
            4,
            (255, 0, 0) if index in jump_joints else point_color,
            -1
        )

    for index, label in (((31, "L TOE"), (32, "R TOE")) if labels else ()):

        cv2.circle(
            frame,
            points[index],
            9,
            (255, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            label,
            (points[index][0] + 10, points[index][1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 255),
            2
        )

    return frame
