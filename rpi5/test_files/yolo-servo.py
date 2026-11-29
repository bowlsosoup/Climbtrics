import cv2
import numpy as np
import time
import atexit
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
from pathlib import Path

from pantilt import PanTilt, PAN_MIN, PAN_MAX, TILT_CENTER_US

# from picamera2 import Picamera2


# ============================================================
# SERVO / TRACKING SETTINGS
# ============================================================

LOST_TIMEOUT = 1.5      # seconds without a climber before starting to search
MIN_VISIBILITY = 0.5    # ignore landmarks MediaPipe isn't confident about
TORSO = (11, 12, 23, 24)  # shoulders + hips: steadier than hands/feet

# SEARCH MODE: when the climber is lost, sweep pan back and forth until found.
SEARCH_SPEED = 200      # us per second of pan sweep (~20 deg/s). Faster = more
                        # motion blur, and the pose model may miss the climber.
# Tilt offsets (us from TILT_CENTER_US) to try, one per sweep across.
SEARCH_TILT_OFFSETS = [0, 150, -150]

# Start with LOW gains and raise them once the directions are right.
# If an axis turns AWAY from you, flip its sign to -1.
pt = PanTilt(kp_pan=15.0, kp_tilt=15.0, deadband=0.10, max_step=30.0,
             pan_sign=1, tilt_sign=-1)

# Runs pt.close() however the script ends (q, Ctrl+C, crash),
# so the servos always stop and return to center.
atexit.register(pt.close)


def visible(lm):
    v = lm.visibility
    return v is None or v > MIN_VISIBILITY


def track_point(landmarks):
    """Average of the visible torso landmarks, in normalized 0..1 coords.
    Returns None if fewer than two are visible (not enough to trust)."""
    pts = [landmarks[i] for i in TORSO if visible(landmarks[i])]
    if len(pts) < 2:
        return None
    x = sum(p.x for p in pts) / len(pts)
    y = sum(p.y for p in pts) / len(pts)
    return x, y


def to_error(nx, ny):
    """0..1 image coords -> -1..1 offset from center (+x right, +y down),
    which is what PanTilt.update() expects."""
    ex = (nx - 0.5) * 2.0
    ey = (ny - 0.5) * 2.0
    return max(-1.0, min(1.0, ex)), max(-1.0, min(1.0, ey))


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

# Keep only the newest frame so the servos react to where the
# climber IS, not where they were a few frames ago.
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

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

last_seen = start_time
prev_time = start_time

# Search state
last_ex = 0.0           # where the climber was last seen (+ = right side)
searching = False
search_pan = 0.0
search_dir = 1
tilt_idx = 0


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

    # Point the servos will follow this frame (None = no climber)
    target = None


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


        # ----------------------------------------------------
        # TRACKING POINT (torso center)
        # ----------------------------------------------------

        target = track_point(landmarks)


    # ========================================================
    # SERVO CONTROL
    # ========================================================

    now = time.monotonic()
    dt = min(now - prev_time, 0.2)   # cap so a slow frame can't cause a big jump
    prev_time = now

    if target is not None:

        # Found (or still have) the climber: normal tracking centers on them
        searching = False

        ex, ey = to_error(*target)
        pt.update(ex, ey)
        last_seen = now
        last_ex = ex

        tx = int(target[0] * width)
        ty = int(target[1] * height)

        cv2.drawMarker(
            annotated_frame,
            (tx, ty),
            (255, 0, 255),
            cv2.MARKER_CROSS,
            20,
            2
        )

        status = f"TRACKING  ex={ex:+.2f} ey={ey:+.2f}"

    elif now - last_seen > LOST_TIMEOUT:

        if not searching:
            # Start the search heading toward the side they were last seen on
            searching = True
            search_pan = pt.pan_us
            search_dir = (1 if last_ex >= 0 else -1) * pt.pan_sign
            tilt_idx = 0
            pt.set_target(tilt_us=TILT_CENTER_US + SEARCH_TILT_OFFSETS[0])

        search_pan += search_dir * SEARCH_SPEED * dt

        # Hit a pan limit: turn around and try the next tilt level
        if search_pan >= PAN_MAX or search_pan <= PAN_MIN:
            search_pan = max(PAN_MIN, min(PAN_MAX, search_pan))
            search_dir = -search_dir
            tilt_idx = (tilt_idx + 1) % len(SEARCH_TILT_OFFSETS)
            pt.set_target(
                tilt_us=TILT_CENTER_US + SEARCH_TILT_OFFSETS[tilt_idx]
            )

        pt.set_target(pan_us=search_pan)
        status = "SEARCHING"

    else:

        status = "LOST - holding"


    # Frame center + deadband box: if the magenta cross is
    # inside the box, the servos deliberately do nothing.
    cx, cy = width // 2, height // 2
    dbx = int(pt.deadband * width / 2)
    dby = int(pt.deadband * height / 2)

    cv2.rectangle(
        annotated_frame,
        (cx - dbx, cy - dby),
        (cx + dbx, cy + dby),
        (255, 255, 0),
        1
    )

    cv2.putText(
        annotated_frame,
        status,
        (10, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"pan={pt.pan_us:.0f} tilt={pt.tilt_us:.0f}",
        (10, height - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 255),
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

# Servos are stopped and recentered by atexit -> pt.close()