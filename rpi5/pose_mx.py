"""
MemryX pose backend: drop-in replacement for the MediaPipe landmarker used by
the ClimbTrics app, now with a BlazePose *detector* stage.

    landmarker = create_pose_landmarker()
    result = detect_pose(frame_bgr, landmarker, timestamp_ms)
    result.pose_landmarks[0][i].x / .y / .z / .visibility / .presence   (normalized 0..1)
    result.pose_world_landmarks[0][i].x / .y / .z                       (metres)

Pipeline
  * Detector (224x224)  : finds the climber and returns two points (hip center +
                          a point on the body circle). Runs ONLY when we have no
                          candidate or confirmed lock. Tries MemryX first;
                          falls back to a CPU tflite model if the DFP is missing,
                          fails to load, outputs look wrong, or never answers.
  * Landmark (256x256)  : runs on the chip every frame inside a rotated crop
                          built from the detector points, then from its own
                          points 33/34 once tracking.

Environment variables
  POSE_DFP          landmark DFP            (default pose_landmark_full.dfp)
  POSE_DET_DFP      detector DFP            (default pose_detection.dfp)
  POSE_DET_TFLITE   CPU fallback detector   (default pose_detector.tflite)
  POSE_DET_BACKEND  auto | mx | cpu         (default auto: MX first, CPU on failure)
"""

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from memryx import AsyncAccl

from pose_layout import BODY_INDICES

BODY_ROWS = list(BODY_INDICES)
POSE_ROWS = [*BODY_INDICES, 33, 34]  # The extra two landmarks define the tracking crop.

# ---------------- settings ----------------
# DFP = os.environ.get("POSE_DFP", "pose_landmark_full.dfp")
# DET_DFP = os.environ.get("POSE_DET_DFP", "pose_detection.dfp")
# DET_TFLITE = os.environ.get("POSE_DET_TFLITE", "pose_detector.tflite")
# DET_BACKEND = os.environ.get("POSE_DET_BACKEND", "auto").lower()

RPI5 = Path(__file__).resolve().parent          # pose_mx_backend.py is in rpi5
MODELS = RPI5 / "mx_models"

DFP = os.environ.get("POSE_DFP", str(MODELS / "pose_landmark_full.dfp"))
DET_DFP = os.environ.get("POSE_DET_DFP", str(MODELS / "pose_detection.dfp"))
DET_TFLITE = os.environ.get("POSE_DET_TFLITE", str(MODELS / "pose_detector.tflite"))
DET_BACKEND = os.environ.get("POSE_DET_BACKEND", "auto").lower()

SIZE = 256                 # landmark model input size
ROI_SCALE = 1.25           # crop size relative to the body circle
SMOOTH_MIN_CUTOFF = 0.10   # One Euro: lower = steadier when still (Hz)
SMOOTH_BETA = 8.0         # One Euro: higher = less lag when moving fast
POSE_THRESHOLD = 0.5       # "a person is here" probability
TORSO_CONFIDENCE = 0.5
TORSO_JOINTS = (11, 12, 23, 24)
ACQUIRE_FRAMES = 2
CANDIDATE_TIMEOUT = 0.75   # seconds to confirm a full-frame detection
CANDIDATE_RETRY_DELAY = 1.0  # seconds before retrying a rejected region
LANDMARK_OUTPUT_TIMEOUT = 0.75
MISS_LIMIT = 6             # consecutive bad frames before dropping the lock and re-detecting
HOLD_FRAMES = 4            # bad frames during which the last good pose is kept on screen
                           # (rides through brief occlusion instead of blanking); keep < MISS_LIMIT
LOCAL_MODE = False         # keep False so two AsyncAccl instances can share the chip
                           # through mxa-manager (shared mode)
WAIT_FOR_RESULT = False    # True: detect_pose waits for THIS frame's result
WAIT_TIMEOUT = 0.15        # seconds, used only when WAIT_FOR_RESULT is True
STATS_EVERY = 0          # print chip throughput/latency every N seconds (0 = off)

USE_HEATMAP = True         # decode joint x,y from the 64x64x39 heatmap output instead of the
                           # chip's coordinate regression (which is inaccurate on the MXA)
HEATMAP_MIN_CONF = 0.25    # heatmap peak probability needed to trust a joint; weaker joints
                           # fall back to the regression (watch the "fallback" % in the stats)
HEATMAP_HYST = 0.10        # a joint must reach MIN_CONF + HYST to switch TO the heatmap, and
                           # must drop below MIN_CONF to switch back (stops flip-flopping
                           # between the two sources when confidence hovers near the threshold)
HM_SIZE = 64               # heatmap resolution

DET_SIZE = 224            # detector input size
DET_THRESH = 0.5           # detector confidence
DET_NORM = "-1_1"          # detector input range: "-1_1" (MediaPipe default) or "0_1"
DET_OUTPUT_TIMEOUT = 3.0  # seconds without detector output during a full-frame search
N_ANCHORS = 2254
# ------------------------------------------


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def decode_heatmap(hm, k=3):
    """
    hm (H, W, N) logits -> (pts (N, 2) in crop px, conf (N,) peak probability).
    Global argmax per channel, then a sigmoid-weighted mean over a (2k+1)^2 window
    for sub-cell accuracy. Channel i is landmark i.
    """
    hh, ww, n = hm.shape
    flat = hm.reshape(hh * ww, n)
    idx = flat.argmax(axis=0)
    conf = sigmoid(flat[idx, np.arange(n)])
    pts = np.zeros((n, 2), np.float64)
    for i in range(n):
        r, c = divmod(int(idx[i]), ww)
        r0, r1 = max(r - k, 0), min(r + k + 1, hh)
        c0, c1 = max(c - k, 0), min(c + k + 1, ww)
        wgt = sigmoid(hm[r0:r1, c0:c1, i])
        ys, xs = np.mgrid[r0:r1, c0:c1]
        s = float(wgt.sum()) + 1e-9
        pts[i, 0] = float(((xs + 0.5) * wgt).sum()) / s * (SIZE / ww)
        pts[i, 1] = float(((ys + 0.5) * wgt).sum()) / s * (SIZE / hh)
    return pts, conf


def crop_matrix(cx, cy, side, theta):
    """2x3 affine mapping crop pixels (0..SIZE) -> frame pixels."""
    s = side / SIZE
    c, sn = np.cos(theta), np.sin(theta)
    h = SIZE / 2
    return np.float32([
        [s * c, -s * sn, cx - s * (c * h - sn * h)],
        [s * sn, s * c, cy - s * (sn * h + c * h)],
    ])


class OneEuro:
    """
    One Euro filter on an (N, 2) array of positions in normalized units.
    Heavy smoothing when a point is nearly still, little when it moves fast.
    """

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-3)
        self._t = t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        speed = np.linalg.norm(self._dx, axis=-1, keepdims=True)
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self._x = a * x + (1.0 - a) * self._x
        return self._x.copy()


def roi_from_kps(kp0, kp1, w, h):
    """Rotated crop from (body center, point on body circle); None if degenerate."""
    d = np.asarray(kp1, dtype=np.float64) - np.asarray(kp0, dtype=np.float64)
    radius = float(np.hypot(d[0], d[1]))
    if not np.all(np.isfinite([kp0, kp1])) or radius <= 8:
        return None
    side = float(np.clip(radius * 2 * ROI_SCALE, 96, 2 * max(w, h)))
    theta = float(np.arctan2(d[0], -d[1]))          # make kp0->kp1 point "up"
    return crop_matrix(float(kp0[0]), float(kp0[1]), side, theta)


def _has_visible_torso(points, visibility, presence, w, h, min_joints, crop_side):
    indices = list(TORSO_JOINTS)
    torso = points[indices]
    visible = (
        (visibility[indices] >= TORSO_CONFIDENCE)
        & (presence[indices] >= TORSO_CONFIDENCE)
        & np.all((torso >= 0) & (torso < [w, h]), axis=1)
    )
    shoulders = torso[:2][visible[:2]]
    hips = torso[2:][visible[2:]]
    return (visible.sum() >= min_joints and len(shoulders) > 0 and len(hips) > 0
            and np.linalg.norm(shoulders.mean(axis=0) - hips.mean(axis=0))
            >= max(8.0, 0.07 * crop_side))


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
    pose_world_landmarks: list = field(default_factory=list)  # [[Landmark x33]] or []
    segmentation_masks: object = None
    timestamp_ms: int | None = None
    pose_presence: float | None = None


# =====================================================================
# Detector shared helpers (BlazePose detector, 224x224, 2254 anchors)
# =====================================================================
def _make_anchors():
    a = []
    for stride, n in [(8, 2), (16, 2), (32, 6)]:
        fm = DET_SIZE // stride
        for y in range(fm):
            for x in range(fm):
                a += [((x + 0.5) / fm, (y + 0.5) / fm)] * n
    return np.float32(a)


def _letterbox(frame_bgr):
    """Resize with padding to DET_SIZE x DET_SIZE. Returns (img float32, padx, pady, scale)."""
    S = DET_SIZE
    h, w = frame_bgr.shape[:2]
    s = S / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    padx, pady = (S - nw) // 2, (S - nh) // 2
    small = cv2.cvtColor(cv2.resize(frame_bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
    img = np.zeros((S, S, 3), np.float32)
    if DET_NORM == "-1_1":
        img[pady:pady + nh, padx:padx + nw] = small / 127.5 - 1.0
    else:
        img[pady:pady + nh, padx:padx + nw] = small / 255.0
    return img, padx, pady, s


def _decode_detection(reg, sc_logits, anchors, padx, pady, s, rejected_regions=()):
    """reg (2254,12), sc_logits (2254,) -> (kp0, kp1) in frame px, or None."""
    sc = sigmoid(np.clip(sc_logits, -100, 100))
    centers = (reg[:, 4:6] + anchors * DET_SIZE - [padx, pady]) / s
    radii = np.linalg.norm(reg[:, 6:8] - reg[:, 4:6], axis=1) / s
    sc[~np.isfinite(sc) | ~np.all(np.isfinite(centers), axis=1)
       | ~np.isfinite(radii) | (radii <= 8)] = -np.inf
    for cx, cy, radius in rejected_regions:
        sc[np.hypot(centers[:, 0] - cx, centers[:, 1] - cy) < radius] = -np.inf
    i = int(sc.argmax())                              # single climber: best anchor, no NMS
    if sc[i] < DET_THRESH:
        return None
    kp = reg[i, 4:12].reshape(4, 2) / DET_SIZE + anchors[i]
    px = (kp * DET_SIZE - np.float32([padx, pady])) / s
    return px[0].astype(np.float64), px[1].astype(np.float64)


def _assemble_detector_outputs(arrs):
    """
    Return (reg (2254,12), scores (2254,)) from the detector's outputs, or None.

    Accepts two layouts:
      * merged: one tensor with 2254*12 values and one with 2254 values
        (the original model, or a compile where the reshape/concat stayed on chip)
      * raw heads: per-stride conv maps (e.g. from `mx_nc --autocrop`), reshaped
        and concatenated here in stride order 8, 16, 32 to match the anchors:
            regressors  28x28x24, 14x14x24, 7x7x72   (anchors * 12 channels)
            classifiers 28x28x2,  14x14x2,  7x7x6    (anchors channels)
    """
    reg = sc = None
    for a in arrs:
        if a.size == N_ANCHORS * 12:
            reg = a.reshape(N_ANCHORS, 12)
        elif a.size == N_ANCHORS:
            sc = a.reshape(N_ANCHORS)
    if reg is not None and sc is not None:
        return reg, sc

    reg_maps, sc_maps = {}, {}
    for a in arrs:
        if a.ndim < 3:
            continue
        a = a.reshape(a.shape[-3:])                    # drop a leading batch dim
        if a.shape[0] in (2, 6, 24, 72) and a.shape[-1] not in (2, 6, 24, 72):
            a = np.transpose(a, (1, 2, 0))             # CHW -> HWC
        hh, ww, c = a.shape
        if hh != ww:
            continue
        if c in (24, 72):
            reg_maps[hh] = a.reshape(-1, 12)
        elif c in (2, 6):
            sc_maps[hh] = a.reshape(-1)
    if not reg_maps or reg_maps.keys() != sc_maps.keys():
        return None
    order = sorted(reg_maps, reverse=True)             # stride 8 (28x28) first
    reg = np.concatenate([reg_maps[k] for k in order], axis=0)
    sc = np.concatenate([sc_maps[k] for k in order], axis=0)
    if reg.shape[0] != N_ANCHORS or sc.shape[0] != N_ANCHORS:
        return None
    return reg, sc


# =====================================================================
# Detector backends: both expose submit / take / reset / healthy / close
# =====================================================================
class MxDetector:
    """Detector on the MemryX chip via its own AsyncAccl (separate DFP)."""
    name = "MX"

    def __init__(self, dfp):
        if not os.path.exists(dfp):
            raise FileNotFoundError(dfp)
        self.error = None
        self._anchors = _make_anchors()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._slot = None
        self._pending = deque()
        self._det = None
        self._submitted = 0
        self._min_seq = 1
        self._first_submit = None
        self._last_output = None
        self._printed = False

        print("Loading detector", dfp)
        kwargs = {"local_mode": True} if LOCAL_MODE else {}
        self._accl = AsyncAccl(dfp, **kwargs)
        self._accl.connect_input(self._input_cb)
        self._accl.connect_output(self._output_cb)
        self._thread = threading.Thread(target=self._wait, daemon=True)
        self._thread.start()
        print("MXA detector running")

    def _wait(self):
        try:
            self._accl.wait()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX DETECTOR ERROR:", self.error)

    def submit(self, frame_bgr, *, rejected_regions=()):
        img, padx, pady, s = _letterbox(frame_bgr)
        with self._cond:
            self._submitted += 1
            # replaces any frame the chip hasn't picked up yet (drop, don't queue)
            self._slot = (img[np.newaxis, ...], padx, pady, s, self._submitted, rejected_regions)
            if self._first_submit is None:
                self._first_submit = time.monotonic()
            self._cond.notify_all()

    def take(self):
        with self._cond:
            d, self._det = self._det, None
        return d

    def reset(self):
        """Drop any pending detection and ignore frames submitted before now."""
        with self._cond:
            self._det = None
            self._slot = None
            self._min_seq = self._submitted + 1
            self._first_submit = None
            self._last_output = None

    def healthy(self):
        if self.error:
            return False
        with self._cond:
            progress = self._last_output if self._last_output is not None else self._first_submit
        if progress is not None and time.monotonic() - progress > DET_OUTPUT_TIMEOUT:
            self.error = f"no output from chip detector for {DET_OUTPUT_TIMEOUT:.0f}s"
            return False
        return True

    def _input_cb(self):
        try:
            while not self._stop.is_set():
                with self._cond:
                    if self._slot is None:
                        self._cond.wait(timeout=0.1)
                    item, self._slot = self._slot, None
                if item is None:
                    continue
                tensor, padx, pady, s, seq, rejected_regions = item
                self._pending.append((padx, pady, s, seq, rejected_regions))
                return tensor              # (1, 224, 224, 3) float32
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX DETECTOR ERROR (input):", self.error)
        return None

    def _output_cb(self, *outs):
        try:
            padx, pady, s, seq, rejected_regions = self._pending.popleft()
            arrs = [np.asarray(o) for o in outs]
            if not self._printed:
                print("Detector outputs:", [a.shape for a in arrs])
                self._printed = True
            assembled = _assemble_detector_outputs(arrs)
            if assembled is None:
                raise RuntimeError(
                    f"unexpected detector outputs {[a.shape for a in arrs]} "
                    f"(expected {N_ANCHORS}x12 regressors + {N_ANCHORS} scores, "
                    f"or raw per-stride heads from --autocrop)")
            reg, sc = assembled
            det = _decode_detection(reg, sc, self._anchors, padx, pady, s, rejected_regions)
            with self._cond:
                if seq >= self._min_seq:
                    self._last_output = time.monotonic()
                    self._det = det
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX DETECTOR ERROR (output):", self.error)

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3)
        if hasattr(self._accl, "shutdown"):
            try:
                self._accl.shutdown()
            except Exception:
                pass


class CpuDetector:
    """Fallback: the same detector as a tflite model on the CPU (synchronous)."""
    name = "CPU"

    def __init__(self, path=DET_TFLITE):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Extract it from the MediaPipe bundle: "
                f"unzip pose_landmarker_lite.task  (-> pose_detector.tflite)")
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                from tensorflow.lite.python.interpreter import Interpreter
        self.error = None
        self._it = Interpreter(model_path=path, num_threads=2)
        self._it.allocate_tensors()
        self._inp = self._it.get_input_details()[0]["index"]
        outs = self._it.get_output_details()
        self._reg = next(o["index"] for o in outs if o["shape"][-1] == 12)
        self._sc = next(o["index"] for o in outs if o["shape"][-1] == 1)
        self._anchors = _make_anchors()
        self._det = None
        print("CPU detector ready:", path)

    def submit(self, frame_bgr, *, rejected_regions=()):
        img, padx, pady, s = _letterbox(frame_bgr)
        self._it.set_tensor(self._inp, img[np.newaxis])
        self._it.invoke()
        reg = self._it.get_tensor(self._reg)[0]
        sc = self._it.get_tensor(self._sc)[0, :, 0]
        self._det = _decode_detection(reg, sc, self._anchors, padx, pady, s, rejected_regions)

    def take(self):
        d, self._det = self._det, None
        return d

    def reset(self):
        self._det = None

    def healthy(self):
        return True

    def close(self):
        pass


def make_detector():
    """MX first, CPU if the chip detector can't be created (or forced via POSE_DET_BACKEND)."""
    if DET_BACKEND != "cpu":
        try:
            return MxDetector(DET_DFP)
        except Exception as e:
            print(f"MX detector unavailable ({type(e).__name__}: {e})")
            if DET_BACKEND == "mx":
                raise
    print("Falling back to CPU detector")
    return CpuDetector()


# =====================================================================
# Landmarker
# =====================================================================
class MxPoseLandmarker:
    def __init__(self, dfp=DFP):
        self.error = None
        self._roi = None                  # crop -> frame matrix while tracking
        self._candidate_roi = None        # unconfirmed full-frame detection
        self._candidate_started = 0.0
        self._acquire_hits = 0
        self._last_landmark_output = 0.0
        self._rejected_regions = deque(maxlen=4)
        self._filter = OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA)   # landmark smoothing
        self._reset_hm_stats()
        self._hm_warned = False
        self._world_warned = False
        self._hm_trust = np.zeros(len(POSE_ROWS), dtype=bool)   # per joint: currently using the heatmap?
        self._misses = 0
        self._result = PoseResult()
        self._result_seq = 0
        self._submitted = 0
        self._min_seq = 1                 # ignore landmark outputs from a lost crop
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

        # detector is created after the landmark model so both DFPs are on the chip
        self._detector = make_detector()
        print(f"Detector backend: {self._detector.name}")

    def _wait(self):
        try:
            self._accl.wait()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR:", self.error)

    def _reset_hm_stats(self):
        self._hm_conf_sum = 0.0
        self._hm_frames = 0
        self._hm_fallback = 0

    def _fallback_detector(self):
        print(f"MX detector failed ({self._detector.error}); switching to CPU detector")
        try:
            self._detector.close()
        except Exception:
            pass
        self._detector = CpuDetector()
        print("Detector backend: CPU")

    # ---------- called from your main loop ----------
    def detect(self, frame_bgr, timestamp_ms=None):
        if self.error:
            raise RuntimeError(self.error)
        h, w = frame_bgr.shape[:2]
        now = time.monotonic()
        with self._cond:
            if self._roi is not None and (
                now - self._last_landmark_output > LANDMARK_OUTPUT_TIMEOUT
                or (self._candidate_roi is not None
                    and now - self._candidate_started > CANDIDATE_TIMEOUT)
            ):
                self._drop_tracking()
            M = self._roi
            while self._rejected_regions and self._rejected_regions[0][0] <= now:
                self._rejected_regions.popleft()
            rejected = tuple(region for _, region in self._rejected_regions)

        # no lock: ask the detector where the climber is
        if M is None:
            if not self._detector.healthy():
                self._fallback_detector()
            self._detector.submit(frame_bgr, rejected_regions=rejected)
            det = self._detector.take()
            M = roi_from_kps(det[0], det[1], w, h) if det is not None else None
            if M is None:
                return self._result        # nobody there yet: don't waste a chip frame
            with self._cond:
                self._roi = M
                self._candidate_roi = M
                self._candidate_started = self._last_landmark_output = time.monotonic()
                self._acquire_hits = 0
                self._reset_tracking()
                self._misses = 0

        crop = cv2.warpAffine(frame_bgr, M, (SIZE, SIZE),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        with self._cond:
            if self._roi is None:
                return self._result        # the callback lost the crop during preprocessing
            self._submitted += 1
            seq = self._submitted
            # replaces any frame the chip hasn't picked up yet (drop, don't queue)
            self._slot = (rgb[np.newaxis, ...], M, w, h, time.perf_counter(), seq, timestamp_ms)
            self._cond.notify_all()
            if WAIT_FOR_RESULT:
                self._cond.wait_for(
                    lambda: self._result_seq >= seq or self._roi is None or self._stop.is_set(),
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
                tensor, M, w, h, t, seq, timestamp_ms = item
                self._pending.append((M, w, h, t, seq, timestamp_ms))
                return tensor              # (1, 256, 256, 3) float32 RGB 0..1
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR (input):", self.error)
        return None                        # None ends the stream

    # ---------- AsyncAccl output callback: decode landmarks, plan next crop ----------
    def _output_cb(self, *outs):
        try:
            M, w, h, t_sub, seq, timestamp_ms = self._pending.popleft()
            if not self._printed:
                print("Model outputs:", [np.asarray(o).shape for o in outs])
                self._printed = True
            with self._cond:
                if seq >= self._min_seq:
                    self._last_landmark_output = time.monotonic()
                    self._decode(outs, M, w, h, timestamp_ms)
                self._result_seq = seq
                self._cond.notify_all()

            self._n += 1
            self._lat += time.perf_counter() - t_sub
            now = time.time()
            if STATS_EVERY and now - self._t0 >= STATS_EVERY:
                dropped = self._submitted - seq
                print(f"MX: {self._n / (now - self._t0):.1f} inferences/s, "
                      f"avg latency {1000 * self._lat / max(self._n, 1):.1f} ms, "
                      f"{dropped} frame(s) waiting/dropped, "
                      f"detector={self._detector.name}")
                if self._hm_frames:
                    print(f"MX heatmap: mean peak conf "
                          f"{self._hm_conf_sum / self._hm_frames:.2f}, "
                          f"{100.0 * self._hm_fallback / (len(POSE_ROWS) * self._hm_frames):.0f}% of joints "
                          f"on regression fallback")
                self._reset_hm_stats()
                self._n, self._lat, self._t0 = 0, 0.0, now

        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print("MX ERROR (output):", self.error)
            self._stop.set()

    def _decode(self, outs, M, w, h, timestamp_ms=None):
        landmarks, flag, hm = None, 0.0, None
        world_xyz = None
        for o in outs:                     # identify outputs by element count
            a = np.asarray(o).reshape(-1)
            if a.size == 195:              # 39 landmarks x (x, y, z, visibility, presence)
                landmarks = a.reshape(39, 5)
            elif a.size == 117:            # 39 world landmarks x (x, y, z) in metres
                world_xyz = a.reshape(39, 3)[:33]
            elif a.size == 1:              # Full/Lite export an activated probability
                flag = a[0]
            elif a.size == HM_SIZE * HM_SIZE * 39:    # joint heatmaps
                hm = a.reshape(HM_SIZE, HM_SIZE, 39)

        if landmarks is not None and flag > POSE_THRESHOLD:
            xy = landmarks[POSE_ROWS, :2].astype(np.float64)            # regression, crop px
            if USE_HEATMAP:
                if hm is None:
                    if not self._hm_warned:
                        print("WARNING: no heatmap output in this DFP; using regression only")
                        self._hm_warned = True
                else:
                    hxy, conf = decode_heatmap(hm[:, :, POSE_ROWS])
                    # hysteresis: switching to the heatmap needs MIN+HYST, staying needs MIN
                    on_thr = np.where(self._hm_trust, HEATMAP_MIN_CONF,
                                      HEATMAP_MIN_CONF + HEATMAP_HYST)
                    trusted = conf > on_thr
                    self._hm_trust = trusted
                    xy = np.where(trusted[:, None], hxy, xy)    # weak peaks keep regression
                    self._hm_conf_sum += float(conf.mean())
                    self._hm_frames += 1
                    self._hm_fallback += int((~trusted).sum())
            transformed = xy @ M[:, :2].T + M[:, 2]             # crop px -> frame px
            pts = np.zeros((33, 2))
            pts[BODY_ROWS] = transformed[:-2]
            raw_kp0, raw_kp1 = transformed[-2:]
            # ROI comes from the RAW points; smoothing only affects what we output
            roi = roi_from_kps(raw_kp0, raw_kp1, w, h)

            scale = float(np.hypot(M[0, 0], M[1, 0]))
            vis = np.zeros(33)
            pres = np.zeros(33)
            vis[BODY_ROWS] = sigmoid(landmarks[BODY_ROWS, 3])
            pres[BODY_ROWS] = sigmoid(landmarks[BODY_ROWS, 4])
            min_joints = 3 if self._candidate_roi is not None else 2
            if (roi is None or not np.all(np.isfinite(transformed[:-2]))
                    or not np.all(np.isfinite(landmarks[BODY_ROWS, 2]))
                    or not _has_visible_torso(pts, vis, pres, w, h, min_joints, scale * SIZE)):
                self._miss()
                return

            self._misses = 0
            if self._candidate_roi is not None:
                self._acquire_hits += 1
                if self._acquire_hits < ACQUIRE_FRAMES:
                    return
                self._candidate_roi = None

            self._roi = roi
            norm = float(max(w, h))                          # filter in frame-size units
            pts[BODY_ROWS] = self._filter(transformed[:-2] / norm, time.perf_counter()) * norm

            z = np.zeros(33)
            z[BODY_ROWS] = landmarks[BODY_ROWS, 2] * scale / w               # approx. MediaPipe-style depth
            lm = [Landmark(float(pts[i, 0] / w), float(pts[i, 1] / h),
                           float(z[i]), float(vis[i]), float(pres[i]))
                  for i in range(33)]
            world = []
            if world_xyz is not None and np.all(np.isfinite(world_xyz[BODY_ROWS])):
                # Like MediaPipe, undo the ROI rotation while preserving
                # metric distances, the hip-centered origin, and depth.
                world_points = np.zeros((33, 3))
                world_points[BODY_ROWS, :2] = world_xyz[BODY_ROWS, :2] @ (M[:, :2] / scale).T
                world_points[BODY_ROWS, 2] = world_xyz[BODY_ROWS, 2]
                world = [[Landmark(float(x), float(y), float(z_m),
                                   point.visibility, point.presence)
                          for (x, y, z_m), point in zip(world_points, lm)]]
            elif not self._world_warned:
                print("WARNING: no usable world landmarks from the pose DFP; "
                      "3D jitter checking is unavailable")
                self._world_warned = True
            self._result = PoseResult(pose_landmarks=[lm], pose_world_landmarks=world,
                                      timestamp_ms=timestamp_ms, pose_presence=float(flag))
            return

        self._miss()

    def _reset_tracking(self):
        """Forget per-lock state (smoothing history, which joints use the heatmap)."""
        self._filter.reset()
        self._hm_trust[:] = False

    def _miss(self):
        """
        Bad frame (pose-present too low, or no usable ROI). The last good pose is held for
        HOLD_FRAMES frames so brief occlusion doesn't blank the skeleton; after that it
        reports no pose, and after MISS_LIMIT in a row the lock is dropped and the
        detector takes over again.
        """
        self._misses += 1
        if self._candidate_roi is not None:
            self._acquire_hits = 0
            if self._misses >= ACQUIRE_FRAMES:
                self._drop_tracking()
            return
        if self._misses > HOLD_FRAMES:
            self._result = PoseResult()
        if self._misses >= MISS_LIMIT:
            self._drop_tracking()

    def _drop_tracking(self):
        if self._candidate_roi is not None:
            M = self._candidate_roi
            center = M[:, :2] @ [SIZE / 2, SIZE / 2] + M[:, 2]
            side = float(np.hypot(M[0, 0], M[1, 0])) * SIZE
            self._rejected_regions.append(
                (time.monotonic() + CANDIDATE_RETRY_DELAY, (*center, max(24.0, 0.2 * side)))
            )
        self._result = PoseResult()
        self._roi = None
        self._candidate_roi = None
        self._slot = None
        self._min_seq = self._submitted + 1
        self._reset_tracking()
        self._detector.reset()

    def reset_detection(self):
        """Release the current crop and search for a person on the next frame."""
        with self._cond:
            # A fresh search must also consider the person in the previous crop.
            self._candidate_roi = None
            self._rejected_regions.clear()
            self._drop_tracking()

    def reject_pose(self, result):
        """Release an unverified crop so the detector can try another person."""
        with self._cond:
            if result is not self._result or self._roi is None:
                return False
            self._candidate_roi = self._roi
            self._drop_tracking()
            return True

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
        try:
            self._detector.close()
        except Exception:
            pass


# ---------- same names/signatures the ClimbTrics app already uses ----------
def create_pose_landmarker():
    return MxPoseLandmarker()


def detect_pose(frame, landmarker, timestamp_ms=None):
    return landmarker.detect(frame, timestamp_ms)
