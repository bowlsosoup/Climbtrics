"""
compare_models.py - is the jitter / wrong-joint problem the chip model or the crop?

Runs the SAME fixed crops of a still person through
  A) the landmark model on the CPU (pose_landmarks_detector.tflite), and
  B) the landmark model on the MemryX chip (your DFP),
then reports jitter, systematic offset and left/right swaps.

Because both models see identical pixels, the crop/ROI logic cannot explain any
difference between them.

Usage (stand still, full body in view, while it captures):
    unzip pose_landmarker_lite.task pose_landmarks_detector.tflite pose_detector.tflite
    python compare_models.py
    python compare_models.py --cam 0 --frames 40 --dfp pose_landmark_lite.dfp

Use the tflite from the SAME bundle variant (lite/full/heavy) your DFP was built from.
Needs pose_detector.tflite (CPU detector) next to it to place the crop.
"""

import argparse
import sys

import cv2
import numpy as np

PAIRS = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]
NAMES = ["nose", "l_eye_in", "l_eye", "l_eye_out", "r_eye_in", "r_eye", "r_eye_out",
         "l_ear", "r_ear", "mouth_l", "mouth_r", "l_shoulder", "r_shoulder", "l_elbow",
         "r_elbow", "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index",
         "l_thumb", "r_thumb", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle",
         "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def split_outputs(arrs):
    """Pick landmarks (39,5), pose-present probability and heatmap (64,64,39) from the outputs."""
    lm, flag, hm = None, None, None
    for o in arrs:
        a = np.asarray(o).reshape(-1)
        if a.size == 195:
            lm = a.reshape(39, 5)
        elif a.size == 1:
            flag = float(sigmoid(a[0]))
        elif a.size == 64 * 64 * 39:
            hm = a.reshape(64, 64, 39)
    return lm, flag, hm


def analyze(cpu, mx, visible=None):
    """
    cpu, mx: (T, 33, 2) landmark positions in crop pixels (0..256).
    visible: optional (33,) bool mask of landmarks the CPU model can actually see;
             unseen joints (cut off / hidden) are guesses, so models disagree on them.
    """
    T = min(len(cpu), len(mx))
    cpu, mx = cpu[:T], mx[:T]
    jit_cpu = np.linalg.norm(cpu.std(axis=0), axis=-1)          # (33,)
    jit_mx = np.linalg.norm(mx.std(axis=0), axis=-1)
    cm, mm = cpu.mean(axis=0), mx.mean(axis=0)
    bias = np.linalg.norm(mm - cm, axis=-1)                     # (33,)
    if visible is None:
        visible = np.ones(33, dtype=bool)
    vb = bias[visible] if visible.any() else bias
    bias_vis = (float(vb.mean()), float(vb.max()), int(visible.sum()))
    swaps = []
    for a, b in PAIRS:
        same = np.linalg.norm(mm[a] - cm[a]) + np.linalg.norm(mm[b] - cm[b])
        cross = np.linalg.norm(mm[a] - cm[b]) + np.linalg.norm(mm[b] - cm[a])
        if cross < same:
            swaps.append((a, b))
    return dict(frames=T, jit_cpu=jit_cpu, jit_mx=jit_mx, bias=bias, swaps=swaps,
                bias_vis=bias_vis, visible=visible)


def load_interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=2)
    it.allocate_tensors()
    return it


def run_cpu(path, crops):
    it = load_interpreter(path)
    inp = it.get_input_details()[0]["index"]
    outs = it.get_output_details()
    res = []
    for c in crops:
        it.set_tensor(inp, c[np.newaxis])
        it.invoke()
        res.append(split_outputs([it.get_tensor(o["index"]) for o in outs]))
    return res


def run_mx(dfp, crops):
    from memryx import AsyncAccl
    res, idx, printed = [], [0], [False]

    def on_input():
        if idx[0] >= len(crops):
            return None                      # ends the stream
        t = crops[idx[0]][np.newaxis]
        idx[0] += 1
        return t

    def on_output(*outs):
        if not printed[0]:
            print("MX output shapes:", [np.asarray(o).shape for o in outs])
            printed[0] = True
        res.append(split_outputs(outs))

    accl = AsyncAccl(dfp)
    accl.connect_input(on_input)
    accl.connect_output(on_output)
    accl.wait()
    return res


def draw(img, pts, color):
    for a, b in EDGES:
        cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 1)
    for p in pts[:33]:
        cv2.circle(img, (int(p[0]), int(p[1])), 2, color, -1)


def main():
    from pose_mx_backend import CpuDetector, roi_from_kps, SIZE, DFP

    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--dfp", default=DFP)
    ap.add_argument("--tflite", default="pose_landmarks_detector.tflite")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Could not open webcam")
    for _ in range(15):                      # let exposure settle
        cap.read()
    print(f"Capturing {args.frames} frames - stand still, full body in view...")
    frames = []
    while len(frames) < args.frames:
        ok, f = cap.read()
        if not ok:
            sys.exit("Could not read frame")
        frames.append(f)
    cap.release()
    h, w = frames[0].shape[:2]

    det = CpuDetector()
    kps = None
    for f in frames:
        det.submit(f)
        kps = det.take()
        if kps is not None:
            break
    if kps is None:
        sys.exit("Detector found nobody - step back so your full body is visible")
    M = roi_from_kps(kps[0], kps[1], w, h)
    if M is None:
        sys.exit("Detector gave a degenerate ROI")
    print("ROI side (px in frame):", round(float(np.hypot(M[0, 0], M[1, 0])) * SIZE))

    crops, crops_bgr = [], []
    for f in frames:                         # fixed crop: isolates model noise from tracking
        c = cv2.warpAffine(f, M, (SIZE, SIZE), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        crops_bgr.append(c)
        crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)

    print("Running CPU model...")
    cpu_res = run_cpu(args.tflite, crops)
    print("Running chip model...")
    mx_res = run_mx(args.dfp, crops)

    cpu_ok = [r for r in cpu_res if r[0] is not None]
    mx_ok = [r for r in mx_res if r[0] is not None]
    if not cpu_ok or not mx_ok:
        sys.exit(f"No landmarks decoded (cpu {len(cpu_ok)}, chip {len(mx_ok)}); "
                 f"check the output shapes printed above")
    cpu_xy = np.array([r[0][:33, :2] for r in cpu_ok])
    mx_xy = np.array([r[0][:33, :2] for r in mx_ok])
    cpu_flag = np.mean([r[1] for r in cpu_ok if r[1] is not None] or [float("nan")])
    mx_flag = np.mean([r[1] for r in mx_ok if r[1] is not None] or [float("nan")])

    cpu_vis = np.mean([sigmoid(r[0][:33, 3]) for r in cpu_ok], axis=0)   # (33,)
    r = analyze(cpu_xy, mx_xy, visible=cpu_vis > 0.5)
    pct = 100.0 / SIZE
    print(f"\nframes compared: {r['frames']}  (units: crop pixels, crop = {SIZE}px)")
    print(f"pose-present prob   CPU {cpu_flag:.2f}   chip {mx_flag:.2f}")
    print(f"jitter (std, mean)  CPU {r['jit_cpu'].mean():.2f}px ({r['jit_cpu'].mean() * pct:.2f}%)"
          f"   chip {r['jit_mx'].mean():.2f}px ({r['jit_mx'].mean() * pct:.2f}%)")
    print(f"offset chip vs CPU  mean {r['bias'].mean():.2f}px   max {r['bias'].max():.2f}px")
    vm, vx, nv = r["bias_vis"]
    print(f"visible joints only ({nv}/33 with CPU visibility > 0.5):  "
          f"mean {vm:.2f}px   max {vx:.2f}px")
    hidden = [NAMES[i] for i in range(33) if not r["visible"][i]]
    if hidden:
        print("not visible to CPU: " + ", ".join(hidden))
    worst = np.argsort(r["bias"])[::-1][:5]
    print("worst offsets:      " + ", ".join(
        f"{NAMES[i]} {r['bias'][i]:.1f}px{'' if r['visible'][i] else ' (hidden)'}"
        for i in worst))
    print("left/right swaps:   " + (", ".join(f"{NAMES[a]}<->{NAMES[b]}" for a, b in r["swaps"])
                                    or "none"))

    # ---- heatmap decode: does the chip's convolutional branch survive better? ----
    from pose_mx_backend import decode_heatmap          # same decoder the backend uses
    hm_ok = all(x[2] is not None for x in cpu_ok) and all(x[2] is not None for x in mx_ok)
    mx_hm_xy = None
    if hm_ok:
        cpu_dec = [decode_heatmap(x[2]) for x in cpu_ok]
        mx_dec = [decode_heatmap(x[2]) for x in mx_ok]
        cpu_hm_all = np.array([d[0] for d in cpu_dec])          # (T, 39, 2)
        mx_hm_all = np.array([d[0] for d in mx_dec])
        mx_conf = np.mean([d[1] for d in mx_dec], axis=0)       # (39,) peak probability
        cpu_hm_xy, mx_hm_xy = cpu_hm_all[:, :33], mx_hm_all[:, :33]
        ref = cpu_xy.mean(axis=0)                                  # CPU regression = reference
        vis = r["visible"] if r["visible"].any() else np.ones(33, dtype=bool)
        off_cpu_hm = np.linalg.norm(cpu_hm_xy.mean(axis=0) - ref, axis=-1)[vis].mean()
        off_mx_hm = np.linalg.norm(mx_hm_xy.mean(axis=0) - ref, axis=-1)[vis].mean()
        jit_mx_hm = np.linalg.norm(mx_hm_xy.std(axis=0), axis=-1).mean()
        print("\nHeatmap decode (offsets vs CPU regression, visible joints):")
        print(f"  CPU heatmap  {off_cpu_hm:.2f}px   <- sanity check, should be small "
              f"(if not, channel order assumption is wrong)")
        print(f"  chip heatmap {off_mx_hm:.2f}px   jitter {jit_mx_hm:.2f}px   "
              f"(chip regression was {vm:.2f}px, jitter {r['jit_mx'].mean():.2f}px)")
        # points 33/34 set the next crop's centre and rotation, so they matter most
        aux_ref = np.mean([x[0][33:35, :2] for x in cpu_ok], axis=0)      # CPU regression
        aux_off = np.linalg.norm(mx_hm_all[:, 33:35].mean(axis=0) - aux_ref, axis=-1)
        print(f"  ROI points 33/34: chip heatmap offset {aux_off[0]:.1f}px / {aux_off[1]:.1f}px, "
              f"peak conf {mx_conf[33]:.2f} / {mx_conf[34]:.2f}")
        print(f"  chip peak conf, visible joints: mean {mx_conf[:33][vis].mean():.2f}, "
              f"min {mx_conf[:33][vis].min():.2f}   (backend trusts a joint above HEATMAP_MIN_CONF)")
    else:
        print("\nNo heatmap output found; skipping heatmap decode.")

    print("\nReading it (rough thresholds):")
    if nv < 12:
        print("- Fewer than 12 joints are visible to the CPU model, so this test is unreliable: "
              "stand further back with your whole body, feet included, in frame and rerun.")
    elif r["swaps"] or vm > 6:
        print("- Chip output differs from CPU on the same pixels -> the chip model/compile is the "
              "problem (wrong variant, input normalization, or quantization). Not the crop.")
    elif r["jit_mx"].mean() > 2 * max(r["jit_cpu"].mean(), 0.3):
        print("- Positions agree but the chip is much noisier -> quantization noise. "
              "Smoothing helps; recalibrating the compile would help more.")
    else:
        print("- Chip and CPU agree and are similarly steady -> the models are not the issue; "
              "look at the crop/ROI and the rest of the pipeline.")

    if hm_ok and off_cpu_hm < 6 and off_mx_hm < 6:
        print("- The chip's HEATMAP branch agrees with the CPU even though its regression does "
              "not. pose_mx_backend.py already decodes joints from the heatmap "
              "(USE_HEATMAP = True), so the app benefits from this.")

    last = crops_bgr[min(len(crops_bgr), r["frames"]) - 1].copy()
    draw(last, cpu_xy[-1], (0, 255, 0))      # green = CPU regression
    draw(last, mx_xy[-1], (0, 0, 255))       # red = chip regression
    if mx_hm_xy is not None:
        draw(last, mx_hm_xy[-1], (0, 255, 255))   # yellow = chip heatmap decode
    cv2.imwrite("compare_overlay.png", cv2.resize(last, None, fx=3, fy=3))
    print("\nSaved compare_overlay.png (green = CPU, red = chip regression, "
          "yellow = chip heatmap)")


if __name__ == "__main__":
    main()