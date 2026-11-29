"""
Step-by-step MXA test with the synchronous API. No camera, no web server.

    python -u test_sync.py local     # talk to the chip directly (like mx_bench seems to)
    python -u test_sync.py shared    # go through the mxa_manager service

Every step prints immediately, so if it stalls you can see which step it was.
"""
import sys
import time

import numpy as np
from pathlib import Path
import os
from memryx import SyncAccl

RPI5 = Path(__file__).resolve().parent.parent          # test_files -> rpi5
DFP = os.environ.get("POSE_DFP", str(RPI5 / "mx_models" / "pose_landmark_lite.dfp"))

# DFP = "pose_landmark_lite.dfp"
mode = sys.argv[1] if len(sys.argv) > 1 else "local"
N = 30

print("mode:", mode, flush=True)
print("1. loading DFP...", flush=True)
accl = SyncAccl(DFP, local_mode=(mode == "local"))
print("2. DFP loaded", flush=True)

frame = np.random.rand(1, 256, 256, 3).astype(np.float32)

try:
    print("3. sending first frame...", flush=True)
    accl.send(frame, timeout=10000)
    print("4. waiting for first result...", flush=True)
    outs = accl.receive(timeout=10000)
    items = outs if isinstance(outs, (list, tuple)) else [outs]
    print("5. got result, shapes:", [np.asarray(o).shape for o in items], flush=True)

    t0 = time.time()
    for _ in range(N):
        accl.run(frame)
    dt = time.time() - t0
    print(f"6. {N} frames in {dt:.2f}s ({N / dt:.1f} FPS)", flush=True)
except TimeoutError:
    print("TIMED OUT at the step printed above", flush=True)
finally:
    if hasattr(accl, "shutdown"):
        accl.shutdown()
    print("done", flush=True)