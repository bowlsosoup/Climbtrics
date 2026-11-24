"""
Minimal MXA sanity test: send random frames to the DFP and print what comes back.
No camera, no web server.   Run:  python test_mx.py
"""
import time

import numpy as np
from memryx import AsyncAccl

DFP = "pose_landmark_lite.dfp"
N = 30

sent = 0
recv = 0


def inp():
    global sent
    if sent >= N:
        return None  # tells the accelerator the stream is finished
    sent += 1
    return np.random.rand(1, 256, 256, 3).astype(np.float32)


def out(*outs):
    global recv
    recv += 1
    if recv <= 3:
        print(f"result {recv}:", [np.asarray(o).shape for o in outs])


t0 = time.time()
accl = AsyncAccl(DFP)
accl.connect_input(inp)
accl.connect_output(out)
accl.wait()
dt = time.time() - t0
print(f"sent {sent}, received {recv} in {dt:.2f}s")