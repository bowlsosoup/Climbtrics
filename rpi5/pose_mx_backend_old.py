"""
MemryX pose backend: a drop-in replacement for the MediaPipe landmarker used by
the ClimbTrics app.

Same call pattern as the MediaPipe version:
    landmarker = create_pose_landmarker()
    result = detect_pose(frame_bgr, landmarker, timestamp_ms)
    result.pose_landmarks[0][i].x / .y / .z / .visibility / .presence   (normalized 0..1)

so landmarks_to_points / fuse_pose / draw_pose / track_point keep working untouched.

How it differs from the old SyncAccl script:
  * AsyncAccl: the chip works on frame N while your loop is already drawing,
    reading sensors and driving the servos for frame N+1.
  * detect_pose() never blocks on the chip. It hands over the newest frame and
    returns the most recent finished result (usually 0-1 frames old), like
    MediaPipe's live-stream mode. Frames are dropped, never queued, so latency
    can't build up.
  * The tracking crop (MediaPipe-style rotated ROI from the model's two extra
    points) is carried over unchanged from pose_mx.py.

Set POSE_DFP=/path/to/model.dfp to point at your DFP (default: pose_landmark_lite.dfp
in the current directory).
"""

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from memryx import AsyncAccl

# ---------------- settings ----------------
DFP = os.environ.get("POSE_DFP", "pose_landmark_lite.dfp")
SIZE = 256                 # landmark model input size
ROI_SCALE = 1.25           # crop size relative to the body circle
SMOOTH = 0.7               # 1.0 = no smoothing, lower = smoother but laggier
POSE_THRESHOLD = 0.5       # "a person is here" probability
LOCAL_MODE = False         # True bypasses mxa-manager (fewer layers); only if your
                           # SDK's AsyncAccl accepts local_mode - otherwise leave False
WAIT_FOR_RESULT = False    # True: detect_pose waits for THIS frame's result (no stale
                           # landmarks, but your loop then runs at chip-latency speed)
WAIT_TIMEOUT = 0.15        # seconds, used only when WAIT_FOR_RESULT is True
STATS_EVERY = 2.0          # print chip throughput/latency every N seconds (0 = off)
# ------------------------------------------


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def crop_matrix(cx, cy, side, theta):
    """2x3 affine mapping crop pixels (0..SIZE) -> frame pixels."""
    s = side / SIZE
    c, sn = np.cos(theta), np.sin(theta)
    h = SIZE / 2
    return np.float32([
        [s * c, -s * sn, cx - s * (c * h - sn * h)],
        [s * sn, s * c, cy - s * (sn * h + c * h)],
    ])


@dataclass
class Landmark:
    x: float
    y: float
    z: float
    visibility: float
    presence: float


@dataclass
class PoseResult:
    pose_landmarks: list = field(default_factory=list)        # [[Landmark x33]] or []
    pose_world_landmarks: list = field(default_factory=list)  # not provided by this backend
    segmentation_masks: object = None


class MxPoseLandmarker:
    def __init__(self, dfp=DFP):
        self.error = None
        self._roi = None                  # crop -> frame matrix while tracking
        self._prev = None                 # previous landmarks (frame px) for smoothing
        self._result = PoseResult()
        self._result_seq = 0
        self._submitted = 0
        self._pending = deque()           # per-frame info, in the order frames enter the chip
        self._slot = None                 # newest frame waiting for the chip
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._printed = False
        self._n = 0
        self._lat = 0.0
        self._t0 = time.time()

        print("Loading", dfp)
        kwargs = {"local_mode": True} if LOCAL_MODE else {}
        self._accl = AsyncAccl(dfp, **kwargs)
        self._accl.connect_input(self._input_cb)
        self._accl.connect_output(self._output_cb)
        self._thread = threading.Thread(target=self._wait, daemon=True)
        self._thread.start()
        print("MXA pose backend running")

    def _wait(self):
        try:
            self._accl.wait()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR:", self.error)

    # ---------- called from your main loop ----------
    def detect(self, frame_bgr):
        if self.error:
            raise RuntimeError(self.error)
        h, w = frame_bgr.shape[:2]
        M = self._roi
        if M is None:                      # centered square until a person is found
            M = crop_matrix(w / 2, h / 2, float(min(w, h)), 0.0)
        crop = cv2.warpAffine(frame_bgr, M, (SIZE, SIZE),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        with self._cond:
            self._submitted += 1
            seq = self._submitted
            # replaces any frame the chip hasn't picked up yet (drop, don't queue)
            self._slot = (rgb[np.newaxis, ...], M, w, h, time.perf_counter(), seq)
            self._cond.notify_all()
            if WAIT_FOR_RESULT:
                self._cond.wait_for(
                    lambda: self._result_seq >= seq or self._stop.is_set(),
                    timeout=WAIT_TIMEOUT)
        return self._result

    # ---------- AsyncAccl input callback: hand the chip the newest frame ----------
    def _input_cb(self):
        try:
            while not self._stop.is_set():
                with self._cond:
                    if self._slot is None:
                        self._cond.wait(timeout=0.1)
                    item, self._slot = self._slot, None
                if item is None:
                    continue
                tensor, M, w, h, t, seq = item
                self._pending.append((M, w, h, t, seq))
                return tensor              # (1, 256, 256, 3) float32 RGB 0..1
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR (input):", self.error)
        return None                        # None ends the stream

    # ---------- AsyncAccl output callback: decode landmarks, plan next crop ----------
    def _output_cb(self, *outs):
        try:
            M, w, h, t_sub, seq = self._pending.popleft()
            if not self._printed:
                print("Model outputs:", [np.asarray(o).shape for o in outs])
                self._printed = True
            self._decode(outs, M, w, h)

            self._n += 1
            self._lat += time.perf_counter() - t_sub
            now = time.time()
            if STATS_EVERY and now - self._t0 >= STATS_EVERY:
                dropped = self._submitted - seq
                print(f"MX: {self._n / (now - self._t0):.1f} inferences/s, "
                      f"avg latency {1000 * self._lat / max(self._n, 1):.1f} ms, "
                      f"{dropped} frame(s) waiting/dropped")
                self._n, self._lat, self._t0 = 0, 0.0, now

            with self._cond:
                self._result_seq = seq
                self._cond.notify_all()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR (output):", self.error)
            self._stop.set()

    def _decode(self, outs, M, w, h):
        landmarks, flag = None, 0.0
        for o in outs:                     # identify outputs by element count
            a = np.asarray(o).reshape(-1)
            if a.size == 195:              # 39 landmarks x (x, y, z, visibility, presence)
                landmarks = a.reshape(39, 5)
            elif a.size == 1:              # pose-present logit
                flag = float(sigmoid(a[0]))

        if landmarks is not None and flag > POSE_THRESHOLD:
            pts = landmarks[:, :2] @ M[:, :2].T + M[:, 2]       # crop px -> frame px
            if self._prev is not None:
                pts = SMOOTH * pts + (1.0 - SMOOTH) * self._prev

            # points 33/34 = body center + a point on the body circle
            kp0, kp1 = pts[33], pts[34]
            d = kp1 - kp0
            radius = float(np.hypot(d[0], d[1]))
            if radius > 8:
                side = float(np.clip(radius * 2 * ROI_SCALE, 96, 2 * max(w, h)))
                theta = float(np.arctan2(d[0], -d[1]))          # make kp0->kp1 point "up"
                self._roi = crop_matrix(kp0[0], kp0[1], side, theta)
                self._prev = pts

                scale = float(np.hypot(M[0, 0], M[1, 0]))       # crop px -> frame px
                vis = sigmoid(landmarks[:33, 3])
                pres = sigmoid(landmarks[:33, 4])
                z = landmarks[:33, 2] * scale / w               # approx. MediaPipe-style depth
                lm = [Landmark(float(pts[i, 0] / w), float(pts[i, 1] / h),
                               float(z[i]), float(vis[i]), float(pres[i]))
                      for i in range(33)]
                self._result = PoseResult(pose_landmarks=[lm])
                return

        # nobody found: go back to searching with the centered square
        self._roi = None
        self._prev = None
        self._result = PoseResult()

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)
        if hasattr(self._accl, "shutdown"):
            try:
                self._accl.shutdown()
            except Exception:
                pass


# ---------- same names/signatures the ClimbTrics app already uses ----------
def create_pose_landmarker():
    return MxPoseLandmarker()


def detect_pose(frame, landmarker, timestamp_ms=None):
    return landmarker.detect(frame)