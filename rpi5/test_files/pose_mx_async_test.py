
"""
CLIMBTRICS - ASYNC MEMRYX POSE TRACKING
======================================

Hardware:
    Raspberry Pi 5
    MemryX AI Accelerator
    USB Webcam

Function:
    Runs MediaPipe BlazePose on the MemryX accelerator to detect
    33 body landmarks and display the skeleton in a browser.

Processing:
    Input callback:  Camera -> Crop -> Preprocess -> MemryX
    Output callback: MemryX -> Landmarks -> Tracking -> Display

    AsyncAccl allows input preprocessing and output processing
    to overlap. A FIFO queue matches each model output to its
    original camera frame and crop transformation.

Run:
    python pose_mx_async.py [model.dfp]

Default model:
    pose_landmark_lite.dfp

Web interface:
    http://<pi-ip>:8000

Stop:
    Ctrl+C
"""


# ============================================================
# 1. IMPORTS
# ============================================================
import os
from pathlib import Path
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from memryx import AsyncAccl


# ============================================================
# 2. CONFIGURATION
# ============================================================

# MemryX model

RPI5 = Path(__file__).resolve().parent.parent          # test_files -> rpi5
# DEFAULT_DFP = os.environ.get("POSE_DFP", str(RPI5 / "mx_models" / "pose_landmark_lite.dfp"))
DEFAULT_DFP = RPI5 / "mx_models" / "pose_landmark_lite.dfp"
DFP = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_DFP)
print("DFP path:", DFP, flush=True)
# Camera
CAM_INDEX = 0
CAM_W, CAM_H, CAM_FPS = 640, 480, 30

# Pose detection and tracking
SIZE = 256                 # Model input resolution
ROI_SCALE = 1.25           # Crop size relative to body circle
SMOOTH = 0.7               # 1.0 = no smoothing
POSE_THRESHOLD = 0.5       # Minimum pose confidence
VIS_THRESHOLD = 0.5        # Minimum landmark visibility

# Video streaming
JPEG_QUALITY = 80
HOST, PORT = "0.0.0.0", 8000


# ============================================================
# 3. SKELETON DEFINITIONS
# ============================================================

# MediaPipe BlazePose uses 33 body landmarks.
# Important landmarks for climbing:
#
# 11, 12 = Left/right shoulder
# 13, 14 = Left/right elbow
# 15, 16 = Left/right wrist
# 23, 24 = Left/right hip
# 25, 26 = Left/right knee
# 27, 28 = Left/right ankle
# 31, 32 = Left/right foot index (toe region)

CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),

    # Upper body
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),

    # Hands
    (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20),

    # Torso and hips
    (11, 23), (12, 24), (23, 24),

    # Legs
    (23, 25), (24, 26), (25, 27), (26, 28),

    # Feet
    (27, 29), (28, 30), (29, 31), (30, 32),
    (27, 31), (28, 32),
]


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def sigmoid(x):
    """Convert model logits to probabilities."""
    return 1.0 / (1.0 + np.exp(-x))


def crop_matrix(cx, cy, side, theta):
    """
    Generate the affine transformation from crop pixels
    to original camera frame pixels.

    cx, cy : Crop center
    side   : Crop side length
    theta  : Crop rotation (radians)
    """

    s = side / SIZE
    c, sn = np.cos(theta), np.sin(theta)
    h = SIZE / 2

    return np.float32([
        [s * c, -s * sn, cx - s * (c * h - sn * h)],
        [s * sn, s * c, cy - s * (sn * h + c * h)],
    ])


# ============================================================
# 5. POSE TRACKING APPLICATION
# ============================================================

class PoseApp:

    # --------------------------------------------------------
    # 5.1 INITIALIZATION
    # --------------------------------------------------------

    def __init__(self):

        # Pose tracking
        self.roi_matrix = None     # Latest crop transformation
        self.prev_pts = None       # Previous landmarks for smoothing
        self.person = False

        # Video and performance
        self.jpeg = None
        self.fps = 0.0
        self.frames = 0
        self._last = time.time()

        # Camera and debugging
        self._cap = None
        self.error = None
        self._printed = False

        # Async frame matching
        # Stores (frame, crop matrix) for each input.
        # Outputs are returned in the same order.
        self._pending = deque()

        # Thread synchronization
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None

    # --------------------------------------------------------
    # 5.2 START / STOP
    # --------------------------------------------------------

    def start(self):
        """Start MemryX processing in a background thread."""

        self._thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self._thread.start()

    def stop(self):
        """Stop processing and wait for the thread."""

        self._stop.set()

        if self._thread:
            self._thread.join(timeout=5)

    # --------------------------------------------------------
    # 5.3 CAMERA AND MEMRYX INITIALIZATION
    # --------------------------------------------------------

    def _run(self):

        cap = None
        accl = None

        try:
            # Initialize webcam
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)

            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG")
            )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            # cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera {CAM_INDEX}"
                )

            self._cap = cap

            print(
                "Camera reports",
                cap.get(cv2.CAP_PROP_FPS),
                "fps"
            )

            # Initialize MemryX accelerator
            print("Loading", DFP)

            accl = AsyncAccl(DFP)

            # Register asynchronous callbacks
            accl.connect_input(self._input_cb)
            accl.connect_output(self._output_cb)

            print("MXA ready, running...")

            # Wait until the input stream ends
            accl.wait()

        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("ERROR:", self.error)

        finally:
            self._stop.set()

            if cap is not None:
                cap.release()

            if accl is not None and hasattr(accl, "shutdown"):
                try:
                    accl.shutdown()
                except Exception:
                    pass

    # --------------------------------------------------------
    # 5.4 INPUT CALLBACK: CAMERA -> MEMRYX
    # --------------------------------------------------------

    def _input_cb(self):
        """
        Capture and preprocess one camera frame.

        Steps:
            1. Read webcam frame
            2. Determine tracking crop
            3. Crop and rotate image
            4. Convert to RGB and normalize
            5. Store frame and crop matrix in FIFO
            6. Return model input to MemryX
        """

        try:
            while not self._stop.is_set():

                # A. Capture frame
                ok, frame = self._cap.read()

                if not ok:
                    time.sleep(0.02)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                # B. Determine crop region
                # Uses latest known ROI from output callback.
                # May be slightly outdated due to async processing.
                M = self.roi_matrix

                if M is None:
                    side = float(min(w, h))
                    M = crop_matrix(
                        w / 2, h / 2, side, 0.0
                    )

                # C. Crop and rotate image
                crop = cv2.warpAffine(
                    frame,
                    M,
                    (SIZE, SIZE),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
                )

                # D. Convert BGR to RGB and normalize
                rgb = cv2.cvtColor(
                    crop, cv2.COLOR_BGR2RGB
                ).astype(np.float32) / 255.0

                # E. Save original frame and crop matrix
                # The output callback retrieves this same pair.
                self._pending.append((frame, M))

                # F. Send preprocessed image to MemryX
                return rgb[np.newaxis, ...]

        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("ERROR (input):", self.error)

        # None signals end of input stream
        return None

    # --------------------------------------------------------
    # 5.5 OUTPUT CALLBACK: MEMRYX -> POSE PROCESSING
    # --------------------------------------------------------

    def _output_cb(self, *outs):
        """
        Receive inference results from MemryX.

        Match the output to its original camera frame
        and crop matrix using the FIFO queue.
        """

        try:
            frame, M = self._pending.popleft()
            self._process(frame, M, list(outs))

        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("ERROR (output):", self.error)

            # Stop input callback on output error
            self._stop.set()

    # --------------------------------------------------------
    # 5.6 PROCESS POSE LANDMARKS
    # --------------------------------------------------------

    def _process(self, frame, M, outs):
        """
        Decode pose landmarks and update tracking.

        Model outputs:
            39 landmarks x 5 values
                x, y, z, visibility, presence

            1 pose-presence logit

        The first 33 landmarks represent the body.
        Extra landmarks are used for ROI tracking.
        """

        # Print model output shapes once
        if not self._printed:
            print(
                "Model outputs:",
                [np.asarray(o).shape for o in outs]
            )
            self._printed = True

        self.frames += 1
        h, w = frame.shape[:2]

        # ----------------------------------------------------
        # A. EXTRACT MODEL OUTPUTS
        # ----------------------------------------------------

        landmarks = None
        flag = 0.0

        for o in outs:
            a = np.asarray(o).reshape(-1)

            if a.size == 195:
                landmarks = a.reshape(39, 5)

            elif a.size == 1:
                flag = float(sigmoid(a[0]))

        tracked = False

        # ----------------------------------------------------
        # B. CONVERT LANDMARKS TO CAMERA COORDINATES
        # ----------------------------------------------------

        if landmarks is not None and flag > POSE_THRESHOLD:

            # Convert crop coordinates to full frame pixels
            pts = (
                landmarks[:, :2] @ M[:, :2].T
                + M[:, 2]
            )

            # Smooth landmarks using previous frame
            if self.prev_pts is not None:
                pts = (
                    SMOOTH * pts
                    + (1.0 - SMOOTH) * self.prev_pts
                )

            # Landmark visibility scores
            vis = sigmoid(landmarks[:33, 3])

            # ------------------------------------------------
            # C. UPDATE TRACKING REGION (ROI)
            # ------------------------------------------------

            # Extra points define body center and size
            kp0, kp1 = pts[33], pts[34]

            d = kp1 - kp0
            radius = float(np.hypot(d[0], d[1]))

            if radius > 8:

                # Calculate crop size and rotation
                side = float(np.clip(
                    radius * 2 * ROI_SCALE,
                    96,
                    2 * max(w, h)
                ))

                theta = float(np.arctan2(d[0], -d[1]))

                # Save ROI for upcoming input frames
                self.roi_matrix = crop_matrix(
                    kp0[0], kp0[1], side, theta
                )

                self.prev_pts = pts
                tracked = True

                # --------------------------------------------
                # D. DRAW SKELETON
                # --------------------------------------------

                self._draw(
                    frame,
                    pts[:33, 0],
                    pts[:33, 1],
                    vis
                )

                # --------------------------------------------
                # E. CLAP DETECTION
                # --------------------------------------------

                LEFT_WRIST = 15
                RIGHT_WRIST = 16
                CLAP_THRESHOLD = 1  # Distance relative to shoulder width

                # Get wrist and shoulder coordinates
                left_wrist = pts[LEFT_WRIST]
                right_wrist = pts[RIGHT_WRIST]
                left_shoulder = pts[11]
                right_shoulder = pts[12]

                # Calculate distance between wrists
                wrist_distance = np.linalg.norm(left_wrist - right_wrist)

                # Use shoulder width to normalize for distance from camera
                shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)

                # Check that wrists and shoulders are visible
                if all(vis[i] > VIS_THRESHOLD for i in [11, 12, 15, 16]):

                    clap_val = wrist_distance / shoulder_width
                    print("shoulder value = " + str(shoulder_width))
                    print("clap value = " + str(clap_val))

                    if shoulder_width > 1e-6 and clap_val < CLAP_THRESHOLD:

                        cv2.putText(
                            frame,
                            "CLAP",
                            (w // 2 - 80, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2,
                            (0, 255, 0),
                            4
                        )

                # FUTURE: CLIMBTRICS ANALYSIS
                #
                # pts[:33] = Body landmark pixel coordinates
                # vis      = Landmark visibility scores
                #
                # Potential calculations:
                #   - Elbow and knee angles
                #   - Hip rotation and body positioning
                #   - Arm extension
                #   - Foot placement
                #   - Movement stability
                #
                # Future integration:
                #   - IMU data from BLE wearables
                #   - Forearm and calf EMG
                #   - Real-time climbing feedback

        # ----------------------------------------------------
        # E. HANDLE LOST TRACKING
        # ----------------------------------------------------

        self.person = tracked

        if not tracked:

            # Reset ROI and smoothing history
            self.roi_matrix = None
            self.prev_pts = None

            # Draw initial search region
            side = min(w, h)
            x0 = (w - side) // 2
            y0 = (h - side) // 2

            cv2.rectangle(
                frame,
                (x0, y0),
                (x0 + side, y0 + side),
                (0, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "Stand back: fit head to feet in the box",
                (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        # ----------------------------------------------------
        # F. CALCULATE AND DISPLAY FPS
        # ----------------------------------------------------

        now = time.time()

        self.fps = (
            0.9 * self.fps
            + 0.1 / max(now - self._last, 1e-6)
        )

        self._last = now

        cv2.putText(
            frame,
            f"{self.fps:.1f} FPS (MXA)",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # G. ENCODE FRAME FOR WEB STREAM
        # ----------------------------------------------------

        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if ok:
            with self._cond:
                self.jpeg = buf.tobytes()
                self._cond.notify_all()

    # --------------------------------------------------------
    # 5.7 SKELETON VISUALIZATION
    # --------------------------------------------------------

    @staticmethod
    def _draw(frame, xs, ys, vis):
        """Draw visible body connections and landmark points."""

        # Draw skeleton connections
        for a, b in CONNECTIONS:

            if vis[a] > VIS_THRESHOLD and vis[b] > VIS_THRESHOLD:
                cv2.line(
                    frame,
                    (int(xs[a]), int(ys[a])),
                    (int(xs[b]), int(ys[b])),
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA
                )

        # Draw landmark points
        for i in range(33):

            if vis[i] > VIS_THRESHOLD:
                cv2.circle(
                    frame,
                    (int(xs[i]), int(ys[i])),
                    4,
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA
                )

    # --------------------------------------------------------
    # 5.8 VIDEO STREAM GENERATOR
    # --------------------------------------------------------

    def frames_iter(self):
        """Yield JPEG frames for the browser's MJPEG stream."""

        while True:

            with self._cond:
                self._cond.wait(timeout=2)
                jpeg = self.jpeg

            if jpeg is None:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg
                + b"\r\n"
            )


# ============================================================
# 6. FASTAPI WEB SERVER
# ============================================================

pose = PoseApp()


# ------------------------------------------------------------
# 6.1 APPLICATION LIFECYCLE
# ------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    pose.start()

    yield

    pose.stop()


app = FastAPI(lifespan=lifespan)


# ------------------------------------------------------------
# 6.2 BROWSER INTERFACE
# ------------------------------------------------------------

PAGE = """<!doctype html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport"
          content="width=device-width,initial-scale=1">

    <title>MemryX Pose</title>
    <link rel="icon" href="data:,">

    <style>
        body {
            margin: 0;
            background: #111;
            color: #eee;
            font-family: system-ui, sans-serif;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 16px;
        }

        img {
            max-width: 100%;
            border-radius: 8px;
            background: #000;
            min-height: 240px;
        }

        #s {
            margin-top: 10px;
            font-size: 14px;
            opacity: .8;
        }
    </style>
</head>

<body>
    <h2>MediaPipe Pose on MemryX</h2>

    <img src="/video_feed" alt="camera feed">

    <div id="s">connecting...</div>

    <script>
        async function poll() {
            try {
                const s = await (
                    await fetch('/status')
                ).json();

                document.getElementById('s').textContent =
                    s.error
                    ? 'Error: ' + s.error
                    : s.fps.toFixed(1) + ' FPS - '
                      + (s.person ? 'tracking' : 'searching')
                      + '  [frames ' + s.frames + ']';

            } catch(e) {}

            setTimeout(poll, 1000);
        }

        poll();
    </script>
</body>
</html>
"""


# ------------------------------------------------------------
# 6.3 WEB ENDPOINTS
# ------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index():
    """Main browser page."""
    return PAGE


@app.get("/video_feed")
def video_feed():
    """Live webcam feed with skeleton overlay."""

    return StreamingResponse(
        pose.frames_iter(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/status")
def status():
    """Return tracking and performance statistics."""

    return JSONResponse({
        "fps": pose.fps,
        "person": pose.person,
        "error": pose.error,
        "frames": pose.frames
    })


# ============================================================
# 7. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
