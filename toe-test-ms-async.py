
import cv2
import numpy as np
import time
import sys
import threading

from collections import deque
from memryx import AsyncAccl

# from picamera2 import Picamera2


# ============================================================
# MEMRYX POSE SETUP
# ============================================================

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "pose_landmark_lite.dfp"

SIZE = 256
ROI_SCALE = 1.25
SMOOTH = 0.7
POSE_THRESHOLD = 0.5
VIS_THRESHOLD = 0.5

LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Shared state between MemryX callbacks
roi_matrix = None
prev_pts = None
pending = deque()

annotated_frame = None
frame_lock = threading.Lock()
stop_event = threading.Event()

fps = 0.0
last_time = time.perf_counter()
frame_count = 0


# ============================================================
# USB WEBCAM
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not open webcam")
    sys.exit(1)


# ============================================================
# PI CAMERA VERSION
# ============================================================

# Uncomment this section and replace cap.read() in input_callback.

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
# SKELETON CONNECTIONS
# ============================================================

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
    (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20),

    # Torso
    (11, 23), (12, 24), (23, 24),

    # Left leg
    (23, 25), (25, 27),

    # Right leg
    (24, 26), (26, 28),

    # Left foot
    (27, 29), (29, 31), (27, 31),

    # Right foot
    (28, 30), (30, 32), (28, 32),
]


# ============================================================
# MEMRYX HELPER FUNCTIONS
# ============================================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def crop_matrix(cx, cy, side, theta):
    """Map model crop coordinates to camera coordinates."""

    s = side / SIZE
    c, sn = np.cos(theta), np.sin(theta)
    h = SIZE / 2

    return np.float32([
        [s * c, -s * sn, cx - s * (c * h - sn * h)],
        [s * sn, s * c, cy - s * (sn * h + c * h)],
    ])


# ============================================================
# MEMRYX INPUT CALLBACK
# ============================================================

def input_callback():

    global roi_matrix

    while not stop_event.is_set():

        # USB webcam
        success, frame = cap.read()

        # Pi Camera alternative:
        # frame = picam2.capture_array()
        # success = frame is not None

        if not success:
            time.sleep(0.02)
            continue

        height, width = frame.shape[:2]

        # Use previous tracking region, or start at image center
        M = roi_matrix

        if M is None:
            side = float(min(width, height))
            M = crop_matrix(width / 2, height / 2, side, 0.0)

        # Crop frame to 256x256
        crop = cv2.warpAffine(
            frame,
            M,
            (SIZE, SIZE),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )

        # Convert BGR to RGB and normalize
        rgb_frame = cv2.cvtColor(
            crop, cv2.COLOR_BGR2RGB
        ).astype(np.float32) / 255.0

        # Save frame for matching output
        pending.append((frame, M))

        return rgb_frame[np.newaxis, ...]

    return None


# ============================================================
# MEMRYX OUTPUT CALLBACK
# ============================================================

def output_callback(*outs):

    global roi_matrix, prev_pts
    global annotated_frame, fps, last_time, frame_count

    try:
        frame, M = pending.popleft()

        annotated = frame.copy()
        height, width = frame.shape[:2]

        frame_count += 1

        # ====================================================
        # MEMRYX POSE
        # ====================================================

        landmarks = None
        flag = 0.0

        for output in outs:

            a = np.asarray(output).reshape(-1)

            if a.size == 195:
                landmarks = a.reshape(39, 5)

            elif a.size == 1:
                flag = float(sigmoid(a[0]))

        tracked = False

        if landmarks is not None and flag > POSE_THRESHOLD:

            # Convert crop coordinates to image coordinates
            pts = (
                landmarks[:, :2] @ M[:, :2].T
                + M[:, 2]
            )

            # Smooth landmark positions
            if prev_pts is not None:
                pts = SMOOTH * pts + (1.0 - SMOOTH) * prev_pts

            vis = sigmoid(landmarks[:33, 3])

            # Update tracking region using auxiliary landmarks
            kp0, kp1 = pts[33], pts[34]

            d = kp1 - kp0
            radius = float(np.hypot(d[0], d[1]))

            if radius > 8:

                side = float(np.clip(
                    radius * 2 * ROI_SCALE,
                    96,
                    2 * max(width, height)
                ))

                theta = float(np.arctan2(d[0], -d[1]))

                roi_matrix = crop_matrix(
                    kp0[0], kp0[1], side, theta
                )

                prev_pts = pts
                tracked = True

                # Convert landmarks to pixel coordinates
                points = [
                    (int(x), int(y))
                    for x, y in pts[:33]
                ]

                # ============================================
                # DRAW SKELETON LINES
                # ============================================

                for start_idx, end_idx in POSE_CONNECTIONS:

                    if (
                        vis[start_idx] > VIS_THRESHOLD
                        and vis[end_idx] > VIS_THRESHOLD
                    ):
                        cv2.line(
                            annotated,
                            points[start_idx],
                            points[end_idx],
                            (0, 255, 0),
                            2
                        )

                # ============================================
                # DRAW ALL 33 LANDMARKS
                # ============================================

                for i, (x, y) in enumerate(points):

                    if vis[i] > VIS_THRESHOLD:
                        cv2.circle(
                            annotated,
                            (x, y),
                            4,
                            (0, 255, 255),
                            -1
                        )

                # ============================================
                # TOE POINTS
                # ============================================

                left_toe = points[LEFT_FOOT_INDEX]
                right_toe = points[RIGHT_FOOT_INDEX]

                # LEFT TOE
                if vis[LEFT_FOOT_INDEX] > VIS_THRESHOLD:

                    cv2.circle(
                        annotated,
                        left_toe,
                        9,
                        (255, 255, 255),
                        -1
                    )

                    cv2.putText(
                        annotated,
                        "L TOE",
                        (left_toe[0] + 10, left_toe[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2
                    )

                # RIGHT TOE
                if vis[RIGHT_FOOT_INDEX] > VIS_THRESHOLD:

                    cv2.circle(
                        annotated,
                        right_toe,
                        9,
                        (255, 255, 255),
                        -1
                    )

                    cv2.putText(
                        annotated,
                        "R TOE",
                        (right_toe[0] + 10, right_toe[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2
                    )

        # Reset tracking if person is lost
        if not tracked:
            roi_matrix = None
            prev_pts = None

        # ====================================================
        # FPS
        # ====================================================

        now = time.perf_counter()

        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Make processed frame available to main loop
        with frame_lock:
            annotated_frame = annotated

    except Exception as e:
        print("Output callback error:", e)
        stop_event.set()


# ============================================================
# MEMRYX THREAD
# ============================================================

def run_memryx():

    try:
        accl = AsyncAccl(MODEL_PATH)

        accl.connect_input(input_callback)
        accl.connect_output(output_callback)

        print("MemryX ready")
        accl.wait()

    except Exception as e:
        print("MemryX error:", e)

    finally:
        stop_event.set()


# ============================================================
# MAIN LOOP
# ============================================================

worker = threading.Thread(target=run_memryx, daemon=True)
worker.start()

try:
    while not stop_event.is_set():

        with frame_lock:
            frame = annotated_frame

        if frame is not None:
            cv2.imshow(
                "ClimbTrics - Pose Detection",
                frame
            )

        # Press q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        time.sleep(0.001)

finally:

    # ========================================================
    # CLEANUP
    # ========================================================

    stop_event.set()
    worker.join(timeout=5)

    cap.release()

    # picam2.stop()

    cv2.destroyAllWindows()
