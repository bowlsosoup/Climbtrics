import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
from pathlib import Path
# from picamera2 import Picamera2


# ============================================================
# MEDIAPIPE POSE SETUP
# ============================================================
RPI5 = Path(__file__).resolve().parent.parent          # test_files -> rpi5
MODEL_PATH = str(RPI5 / "mx_models" / "pose_landmarker_lite.task")
# MODEL_PATH = "pose_landmarker_lite.task"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
PoseLandmark = mp.tasks.vision.PoseLandmark

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    # VIDEO mode uses tracking between frames, which can
    # reduce latency compared with detecting from scratch
    running_mode=RunningMode.VIDEO,

    num_poses=1,

    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

pose = PoseLandmarker.create_from_options(options)


# ============================================================
# USB WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()


# ============================================================
# PI CAMERA VERSION
#
# Uncomment this section and comment out the USB webcam
# section above if you want to use Picamera2.
# ============================================================

# picam2 = Picamera2()
#
# config = picam2.create_preview_configuration(
#     main={
#         "size": (640, 480),
#         "format": "RGB888"
#     }
# )
#
# picam2.configure(config)
# picam2.start()


# ============================================================
# RED DETECTION SETTINGS
# ============================================================

# Red appears at both ends of the HSV hue range,
# so two ranges are required.

red_lower1 = np.array([0, 100, 100])
red_upper1 = np.array([10, 255, 255])

red_lower2 = np.array([170, 100, 100])
red_upper2 = np.array([179, 255, 255])

MIN_RED_AREA = 300

kernel = np.ones((5, 5), np.uint8)


# ============================================================
# SKELETON CONNECTIONS
# ============================================================
#
# MediaPipe Pose has 33 landmarks.
# These connections tell OpenCV which points to connect.
#

POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (3, 7), (6, 8),
    (9, 10),

    # Upper body
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),

    # Hands
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),

    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),

    # Torso
    (11, 23),
    (12, 24),
    (23, 24),

    # Left leg
    (23, 25),
    (25, 27),

    # Right leg
    (24, 26),
    (26, 28),

    # LEFT FOOT
    (27, 29),   # ankle -> heel
    (29, 31),   # heel -> toe
    (27, 31),   # ankle -> toe

    # RIGHT FOOT
    (28, 30),   # ankle -> heel
    (30, 32),   # heel -> toe
    (28, 32),   # ankle -> toe
]


# ============================================================
# TIMESTAMP
# ============================================================

start_time = time.monotonic()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # USB WEBCAM
    # --------------------------------------------------------

    success, frame = cap.read()

    if not success:
        print("Error: Could not read frame")
        break


    # --------------------------------------------------------
    # PI CAMERA
    # --------------------------------------------------------

    # frame = picam2.capture_array()


    annotated_frame = frame.copy()

    height, width, _ = frame.shape


    # ========================================================
    # MEDIAPIPE POSE
    # ========================================================

    # OpenCV gives us BGR.
    # MediaPipe expects SRGB/RGB.
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # VIDEO mode requires monotonically increasing timestamps
    timestamp_ms = int(
        (time.monotonic() - start_time) * 1000
    )

    pose_result = pose.detect_for_video(
        mp_image,
        timestamp_ms
    )


    # ========================================================
    # DRAW POSE
    # ========================================================

    if pose_result.pose_landmarks:

        # First detected person
        landmarks = pose_result.pose_landmarks[0]

        # Convert normalized coordinates to pixel coordinates
        points = []

        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))


        # ----------------------------------------------------
        # DRAW SKELETON LINES
        # ----------------------------------------------------

        for start_idx, end_idx in POSE_CONNECTIONS:

            start_point = points[start_idx]
            end_point = points[end_idx]

            cv2.line(
                annotated_frame,
                start_point,
                end_point,
                (0, 255, 0),
                2
            )


        # ----------------------------------------------------
        # DRAW ALL 33 LANDMARKS
        # ----------------------------------------------------

        for x, y in points:

            cv2.circle(
                annotated_frame,
                (x, y),
                4,
                (0, 255, 255),
                -1
            )


        # ====================================================
        # TOE POINTS
        # ====================================================

        left_toe_index = PoseLandmark.LEFT_FOOT_INDEX.value
        right_toe_index = PoseLandmark.RIGHT_FOOT_INDEX.value

        left_toe = points[left_toe_index]
        right_toe = points[right_toe_index]


        # ----------------------------------------------------
        # LEFT TOE
        # ----------------------------------------------------

        cv2.circle(
            annotated_frame,
            left_toe,
            9,
            (255, 255, 255),
            -1
        )

        cv2.putText(
            annotated_frame,
            "L TOE",
            (
                left_toe[0] + 10,
                left_toe[1]
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )


        # ----------------------------------------------------
        # RIGHT TOE
        # ----------------------------------------------------

        cv2.circle(
            annotated_frame,
            right_toe,
            9,
            (255, 255, 255),
            -1
        )

        cv2.putText(
            annotated_frame,
            "R TOE",
            (
                right_toe[0] + 10,
                right_toe[1]
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )


    # ========================================================
    # RED OBJECT DETECTION
    # ========================================================

    hsv_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    red_mask1 = cv2.inRange(
        hsv_frame,
        red_lower1,
        red_upper1
    )

    red_mask2 = cv2.inRange(
        hsv_frame,
        red_lower2,
        red_upper2
    )

    red_mask = cv2.bitwise_or(
        red_mask1,
        red_mask2
    )


    # --------------------------------------------------------
    # CLEAN UP RED MASK
    # --------------------------------------------------------

    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_CLOSE,
        kernel
    )


    # ========================================================
    # FIND RED OBJECTS
    # ========================================================

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    red_object_count = 0


    for contour in contours:

        area = cv2.contourArea(contour)

        if area > MIN_RED_AREA:

            red_object_count += 1

            x, y, w, h = cv2.boundingRect(contour)


            # ------------------------------------------------
            # DRAW ACTUAL CONTOUR
            # ------------------------------------------------

            cv2.drawContours(
                annotated_frame,
                [contour],
                -1,
                (0, 0, 255),
                2
            )


            # ------------------------------------------------
            # DRAW BOUNDING BOX
            # ------------------------------------------------

            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )


            # ------------------------------------------------
            # FIND CENTER OF RED OBJECT
            # ------------------------------------------------

            M = cv2.moments(contour)

            if M["m00"] != 0:

                center_x = int(
                    M["m10"] / M["m00"]
                )

                center_y = int(
                    M["m01"] / M["m00"]
                )

                cv2.circle(
                    annotated_frame,
                    (center_x, center_y),
                    5,
                    (0, 0, 255),
                    -1
                )


            # ------------------------------------------------
            # LABEL
            # ------------------------------------------------

            cv2.putText(
                annotated_frame,
                "Red Hold",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )


    # ========================================================
    # RED HOLD COUNT
    # ========================================================

    cv2.putText(
        annotated_frame,
        f"Red holds: {red_object_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "ClimbTrics - Pose + Hold Detection",
        annotated_frame
    )

    # Useful while tuning HSV values:
    # cv2.imshow("Red Mask", red_mask)


    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

# Pi Camera:
# picam2.stop()

pose.close()

cv2.destroyAllWindows()