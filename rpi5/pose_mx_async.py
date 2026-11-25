"""
MediaPipe Pose Landmark on a MemryX accelerator, shown in the browser (async version).

Same behaviour as pose_mx.py, but uses AsyncAccl instead of SyncAccl so the
chip is fed continuously: capture + preprocessing (input callback) overlap with
drawing + JPEG encoding (output callback) instead of running one after another.

The crop for the next frame still comes from the latest result. Frames already
in flight were cropped with the previous ROI, so tracking can lag by a frame
or two; each frame's own crop matrix is carried through a FIFO so its landmarks
are always mapped back correctly.

Run:   python pose_mx_async.py [model.dfp]   (default: pose_landmark_lite.dfp)
Open:  http://<pi-ip>:8000
Stop:  press Ctrl+C once (don't kill -9)
"""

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

# ---------------- settings ----------------
DFP = sys.argv[1] if len(sys.argv) > 1 else "pose_landmark_lite.dfp"
CAM_INDEX = 0
CAM_W, CAM_H, CAM_FPS = 640, 480, 30
SIZE = 256                 # landmark model input size
ROI_SCALE = 1.25           # crop size relative to the body circle (MediaPipe uses 1.25)
SMOOTH = 0.7               # 1.0 = no smoothing, lower = smoother but laggier
POSE_THRESHOLD = 0.5       # "a person is here" probability
VIS_THRESHOLD = 0.5        # draw landmarks above this visibility
JPEG_QUALITY = 80
HOST, PORT = "0.0.0.0", 8000
# ------------------------------------------

# BlazePose 33-landmark skeleton
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def crop_matrix(cx, cy, side, theta):
    """2x3 affine mapping crop pixels (0..SIZE) -> frame pixels.

    The crop is a square of `side` frame-pixels centered on (cx, cy), rotated
    by `theta` radians (same convention as MediaPipe's rotated rects).
    """
    s = side / SIZE
    c, sn = np.cos(theta), np.sin(theta)
    h = SIZE / 2
    return np.float32([
        [s * c, -s * sn, cx - s * (c * h - sn * h)],
        [s * sn, s * c, cy - s * (sn * h + c * h)],
    ])


class PoseApp:
    def __init__(self):
        self.roi_matrix = None     # crop -> frame matrix while tracking (written by output cb)
        self.prev_pts = None       # last frame's landmarks (frame pixels), for smoothing
        self.jpeg = None
        self.fps = 0.0
        self.person = False
        self.error = None
        self.frames = 0
        self._last = time.time()
        self._printed = False
        self._cap = None
        # (frame, crop matrix) for every frame sent to the chip, in order.
        # The chip returns results in the same order, so the output callback
        # pops the matching entry. deque append/popleft are thread-safe.
        self._pending = deque()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None

    # ---------- lifecycle ----------
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        cap = None
        accl = None
        try:
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera {CAM_INDEX}")
            self._cap = cap
            print("Camera reports", cap.get(cv2.CAP_PROP_FPS), "fps")

            print("Loading", DFP)
            accl = AsyncAccl(DFP)           # shared mode via mxa-manager
            accl.connect_input(self._input_cb)
            accl.connect_output(self._output_cb)
            print("MXA ready, running...")
            accl.wait()                     # returns when the input cb returns None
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

    # ---------- input callback: camera -> crop -> chip ----------
    def _input_cb(self):
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                frame = cv2.flip(frame, 1)  # mirror view
                h, w = frame.shape[:2]

                M = self.roi_matrix         # latest known crop (may be one frame stale)
                if M is None:
                    side = float(min(w, h))  # centered square until we find a person
                    M = crop_matrix(w / 2, h / 2, side, 0.0)

                crop = cv2.warpAffine(frame, M, (SIZE, SIZE),
                                      flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

                self._pending.append((frame, M))
                return rgb[np.newaxis, ...]  # (1, 256, 256, 3)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("ERROR (input):", self.error)
        return None                          # None ends the input stream

    # ---------- output callback: chip -> skeleton -> next crop ----------
    def _output_cb(self, *outs):
        try:
            frame, M = self._pending.popleft()
            self._process(frame, M, list(outs))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("ERROR (output):", self.error)
            self._stop.set()                 # makes the input cb end the stream

    def _process(self, frame, M, outs):
        if not self._printed:
            print("Model outputs:", [np.asarray(o).shape for o in outs])
            self._printed = True
        self.frames += 1
        h, w = frame.shape[:2]

        # identify outputs by element count (works whatever order they arrive in)
        landmarks, flag = None, 0.0
        for o in outs:
            a = np.asarray(o).reshape(-1)
            if a.size == 195:        # 39 landmarks x (x, y, z, visibility, presence)
                landmarks = a.reshape(39, 5)
            elif a.size == 1:        # pose-present logit
                flag = float(sigmoid(a[0]))

        tracked = False
        if landmarks is not None and flag > POSE_THRESHOLD:
            # crop pixels -> frame pixels (handles the crop's scale, shift and rotation)
            pts = landmarks[:, :2] @ M[:, :2].T + M[:, 2]          # (39, 2)
            if self.prev_pts is not None:
                pts = SMOOTH * pts + (1.0 - SMOOTH) * self.prev_pts
            vis = sigmoid(landmarks[:33, 3])

            # points 33/34 = body center and a point on the body circle;
            # they give the next crop's center, size and rotation
            kp0, kp1 = pts[33], pts[34]
            d = kp1 - kp0
            radius = float(np.hypot(d[0], d[1]))
            if radius > 8:
                side = float(np.clip(radius * 2 * ROI_SCALE, 96, 2 * max(w, h)))
                theta = float(np.arctan2(d[0], -d[1]))   # make kp0->kp1 point "up"
                self.roi_matrix = crop_matrix(kp0[0], kp0[1], side, theta)
                self.prev_pts = pts
                tracked = True
                self._draw(frame, pts[:33, 0], pts[:33, 1], vis)

        self.person = tracked
        if not tracked:
            self.roi_matrix = None
            self.prev_pts = None
            # guide: show the area the model is looking at while searching
            side = min(w, h)
            x0, y0 = (w - side) // 2, (h - side) // 2
            cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), (0, 255, 255), 1)
            cv2.putText(frame, "Stand back: fit head to feet in the box", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self._last, 1e-6)
        self._last = now
        cv2.putText(frame, f"{self.fps:.1f} FPS (MXA)", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with self._cond:
                self.jpeg = buf.tobytes()
                self._cond.notify_all()

    @staticmethod
    def _draw(frame, xs, ys, vis):
        for a, b in CONNECTIONS:
            if vis[a] > VIS_THRESHOLD and vis[b] > VIS_THRESHOLD:
                cv2.line(frame, (int(xs[a]), int(ys[a])), (int(xs[b]), int(ys[b])),
                         (255, 200, 0), 2, cv2.LINE_AA)
        for i in range(33):
            if vis[i] > VIS_THRESHOLD:
                cv2.circle(frame, (int(xs[i]), int(ys[i])), 4, (0, 0, 255), -1, cv2.LINE_AA)

    def frames_iter(self):
        while True:
            with self._cond:
                self._cond.wait(timeout=2)
                jpeg = self.jpeg
            if jpeg is None:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


pose = PoseApp()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pose.start()
    yield
    pose.stop()


app = FastAPI(lifespan=lifespan)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MemryX Pose</title><link rel="icon" href="data:,">
<style>
body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;display:flex;
flex-direction:column;align-items:center;padding:16px}
img{max-width:100%;border-radius:8px;background:#000;min-height:240px}
#s{margin-top:10px;font-size:14px;opacity:.8}
</style></head><body>
<h2>MediaPipe Pose on MemryX</h2>
<img src="/video_feed" alt="camera feed">
<div id="s">connecting...</div>
<script>
async function poll(){
  try{
    const s=await (await fetch('/status')).json();
    document.getElementById('s').textContent = s.error ? 'Error: '+s.error
      : s.fps.toFixed(1)+' FPS - '+(s.person?'tracking':'searching')
        +'  [frames '+s.frames+']';
  }catch(e){}
  setTimeout(poll,1000);
}
poll();
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(pose.frames_iter(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/status")
def status():
    return JSONResponse({"fps": pose.fps, "person": pose.person,
                         "error": pose.error, "frames": pose.frames})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)