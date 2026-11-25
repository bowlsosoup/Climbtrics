import os

import cv2
import numpy as np

# Which pose model runs. Default is the MemryX accelerator; set
# POSE_BACKEND=mediapipe to run the original CPU MediaPipe version instead
# (needs `pip install mediapipe` and pose_landmarker_lite.task) for comparison.
BACKEND = os.environ.get("POSE_BACKEND", "mx").lower()

ELBOW_THRESHOLD = 90.0
BENT_DURATION = 3.0
MIN_VISIBILITY = 0.5
OCCLUSION_EXIT_THRESHOLD = 0.75 # for hysteresis between occluded and non-occluded calculation cases
TORSO = (11, 12, 23, 24)
EMG_DOMINANT_LEG_THRESHOLD = 0.30  # 30%

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (3, 7), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
]

if BACKEND == "mx":
    # MemryX accelerator (see pose_mx_backend.py)
    from pose_mx_backend import create_pose_landmarker, detect_pose
else:
    import mediapipe as mp

    MODEL_PATH = "pose_landmarker_lite.task"

    def create_pose_landmarker():
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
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


def track_point(landmarks):
    """Normalized center of visible shoulders/hips, or None when lost."""
    visible = [
        landmarks[i] for i in TORSO
        if landmarks[i].visibility is None or landmarks[i].visibility > MIN_VISIBILITY
    ]
    if len(visible) < 2:
        return None
    return (sum(p.x for p in visible) / len(visible),
            sum(p.y for p in visible) / len(visible))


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


def draw_pose(frame, points):

    for a, b in POSE_CONNECTIONS:
        cv2.line(
            frame,
            points[a],
            points[b],
            (0, 255, 0),
            2
        )

    for point in points[:33]:
        cv2.circle(
            frame,
            point,
            4,
            (0, 255, 255),
            -1
        )

    for index, label in ((31, "L TOE"), (32, "R TOE")):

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
