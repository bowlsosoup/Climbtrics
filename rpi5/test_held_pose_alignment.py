import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from .held_pose_alignment import HeldPoseAlignment, JOINTS, POSES, rotation, unit
else:
    from held_pose_alignment import HeldPoseAlignment, JOINTS, POSES, rotation, unit


def multiply(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:],
                 a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


class HeldPoseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calibration.json"
        self.path.write_text(json.dumps({"version": 1, "lengths": {"left_calf": .36},
                                         "alignments": {"waist": {"existing": True}}}))
        self.guide = HeldPoseAlignment(path=self.path)
        self.now = 10.
        self.landmarks = [SimpleNamespace(visibility=.99, presence=.99) for _ in range(33)]

    def pose(self, name, step):
        side, kind = name.split("_")
        v = POSES[kind][step][1]
        direction = unit(np.array(v) * [1 if side == "left" else -1, 1, -1])
        # Synthetic sensor mounted obliquely, with a rotated reference frame.
        mapping = rotation(unit(np.array([1., .2, -.15, .1])))
        local = mapping.T @ direction
        down = np.array([0., 1., 0.])
        q = multiply(unit(np.r_[1 + down @ local, np.cross(down, local)]),
                     unit(np.array([.7, -.5, .15, .2])))
        xyz = np.zeros((33, 3))
        xyz[11], xyz[12] = [.2, -.5, 0], [-.2, -.5, 0]
        xyz[23], xyz[24] = [.14, 0, 0], [-.14, 0, 0]
        prox, distal = JOINTS[name]
        xyz[distal] = xyz[prox] + direction * .3
        return xyz, q

    def hold(self, name, step, *, cached=False, ready=True, wrong_imu=False, frames=27):
        xyz, q = self.pose(name, step)
        if wrong_imu:
            _, q = self.pose(name, 0)
        start = self.now
        for i in range(frames):
            self.now += .05
            sample = {"clock_ready": ready, "device_timestamp_us": int(self.now * 1e6),
                      "host_aligned_time": self.now, "quaternion": q if i % 2 else -q}
            self.guide.update(start if cached else self.now, self.now, self.landmarks,
                              xyz, {name: [sample]}, set())

    def sequence(self, name, *, wrong_check=False):
        for step in range(5):
            self.hold(name, step, wrong_imu=(wrong_check and step == 4))
            self.now += 1.3  # allow the captured-pose message to finish

    def test_independent_holds_validation_and_reload(self):
        self.sequence("left_calf")
        self.assertTrue(self.guide.limbs["left_calf"].saved)
        self.assertEqual(self.guide.limbs["left_forearm"].pairs, [])
        self.sequence("left_forearm")
        data = json.loads(self.path.read_text())
        self.assertEqual(data["lengths"], {"left_calf": .36})
        self.assertEqual(data["alignments"]["waist"], {"existing": True})
        self.assertLess(data["alignments"]["left_forearm"]["validation_error_degrees"], 3)
        reopened = HeldPoseAlignment(path=self.path)
        self.assertTrue(all(g.saved for g in reopened.limbs.values()))
        self.assertFalse(self.guide.camera_locked)
        reopened.restart()
        self.assertFalse(any(g.saved for g in reopened.limbs.values()))

    def test_wrong_pose_cached_frames_and_unmatched_imu(self):
        self.hold("left_forearm", 2)
        self.hold("left_forearm", 0, cached=True)
        self.hold("left_forearm", 0, ready=False)
        self.assertFalse(self.guide.limbs["left_forearm"].pairs)
        self.hold("left_forearm", 0)
        self.now += 1.3
        self.hold("left_forearm", 0)
        self.assertEqual(len(self.guide.limbs["left_forearm"].pairs), 1)

    def test_overlay_reports_the_actual_time_match_for_the_source_pose(self):
        name = "left_forearm"
        xyz, q = self.pose(name, 0)
        ready = dict(clock_ready=True, host_aligned_time=9.98, received_monotonic=10.07,
                     quaternion=q, device_timestamp_us=9980000)
        unready = dict(ready, clock_ready=False, host_aligned_time=10., clock_jitter_s=.18)
        timing = {name: dict(nearest=unready, connected=True, handshake=False, batches_needed=0)}
        self.guide.update(10., 10.2, self.landmarks, xyz, {name: [unready, ready]}, set())
        self.assertIn("+20 ms | in window", self.guide.timing_lines(timing)[1])

        self.guide.update(10.01, 10.21, self.landmarks, xyz, {name: [unready]}, set())
        self.assertIn("+10 ms | clock pending | spread 180 ms", self.guide.timing_lines(timing)[1])
        self.assertEqual(self.guide.limbs[name].status, "Waiting for synchronized IMU")

        timing[name].update(nearest=ready, handshake=True)
        self.guide.update(10.40, 10.45, self.landmarks, xyz, {}, set())
        self.assertIn("+420 ms | outside window | to Pi 90 ms", self.guide.timing_lines(timing)[1])
        self.assertEqual(self.guide.limbs[name].status, "Waiting for synchronized IMU")
        self.guide.update(10.40, 10.80, self.landmarks, xyz, {}, set())
        self.assertIn("pose age 400 ms", self.guide.timing_lines(timing)[0])
        self.assertEqual(self.guide.limbs[name].status, "Waiting for a fresh camera pose")

        # A completed guide should still draw the diagnostic.
        for guide in self.guide.limbs.values():
            guide.saved = True
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.guide.draw(frame, 11., timing)
        self.assertTrue(np.any(frame > 25))

    def test_bad_validation_preserves_prior_file(self):
        before = self.path.read_bytes()
        self.sequence("left_forearm", wrong_check=True)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIn("repeat", self.guide.limbs["left_forearm"].status)

    def test_mirrored_right_limb_configuration(self):
        self.guide = HeldPoseAlignment(("right_forearm", "right_calf"), path=self.path)
        for name in self.guide.limbs:
            self.sequence(name)
            self.assertTrue(self.guide.limbs[name].saved)


if __name__ == "__main__":
    unittest.main()
