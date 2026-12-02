import sys
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    from fusion import LimbFusion
    from held_pose_alignment import HeldPoseAlignment
    from pose_cpu import draw_pose
    import sensors


class LiveFusionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.fusion = LimbFusion(enabled=True)
        self.fusion.guide = HeldPoseAlignment(path=Path(temp.name) / "calibration.json")
        self.fit = {"axis_sensor": [1., 0., 0.], "reference_to_camera": np.eye(3).tolist()}
        for guide in self.fusion.guide.limbs.values():
            guide.fit = self.fit
            guide.saved = True
        self.landmarks = [SimpleNamespace(visibility=.99, presence=.99) for _ in range(33)]
        self.points = [(220, 210)] * 33
        for index, xy in {
            11: (200, 100), 12: (260, 100), 23: (200, 200), 24: (260, 200),
            13: (190, 140), 15: (190, 180), 17: (193, 185),
            25: (200, 250), 27: (200, 305), 31: (205, 310),
        }.items():
            self.points[index] = xy
        self.world = [SimpleNamespace(x=x, y=y, z=0.) for x, y in self.points]
        self.assertEqual(self.fuse(10.), self.points)

    def fuse(self, now, *, unstable=(), sample_time=None, pose_time=None, world=True, wait=False):
        timestamp = now if sample_time is None else sample_time
        imu = {limb: [{"clock_ready": True, "host_aligned_time": timestamp,
                       "quaternion": (1., 0., 0., 0.)}]
               for limb in ("left_forearm", "left_calf")}
        return self.fusion.fuse(self.points, self.landmarks, self.world if world else None,
                                imu, now, (640, 480), unstable_joints=unstable,
                                pose_time=pose_time, wait_for_imu=wait)

    def test_occluded_wrist_reaches_wireframe_when_angles_agree(self):
        self.landmarks[15].visibility = .1
        self.points[15] = (238, 144)
        self.world[15] = SimpleNamespace(x=238., y=144., z=2.)
        self.assertEqual(self.fuse(10.05), self.points)
        corrected = self.fuse(10.10)
        self.assertEqual(corrected[13], self.points[13])
        self.assertEqual(corrected[15], (230, 140))
        self.assertEqual(corrected[17], (233, 145))
        self.assertEqual(corrected[27], self.points[27])
        self.assertEqual(self.fusion.last_metadata[15]["reason"], "occlusion")
        frame = draw_pose(np.zeros((480, 640, 3), dtype=np.uint8), corrected)
        self.assertTrue(frame[140, 230].any())

    def test_both_forearm_joints_occluded_use_recent_shoulder_offset(self):
        self.landmarks[13].visibility = .1
        self.landmarks[15].visibility = .1
        self.points[11] = (215, 100)
        self.points[23] = (215, 200)
        self.points[13] = (330, 160)
        self.points[15] = (370, 160)
        self.world[13] = SimpleNamespace(x=330., y=160., z=0.)
        self.world[15] = SimpleNamespace(x=370., y=160., z=0.)
        self.fuse(10.05)
        corrected = self.fuse(10.10)
        self.assertEqual(corrected[13], (205, 140))
        self.assertEqual(corrected[15], (245, 140))
        self.assertEqual(self.fuse(12.), self.points)

    def test_calf_corrects_for_local_jitter_with_fresh_imu_only(self):
        self.landmarks[27].visibility = .1
        self.points[27] = (270, 254)
        self.world[27] = SimpleNamespace(x=270., y=254., z=0.)
        self.assertEqual(self.fuse(10.05), self.points)
        self.assertEqual(self.fuse(10.1), self.points)
        expected = self.fuse(10.15, unstable=(27,))
        self.assertEqual(expected[27], (255, 250))
        self.assertEqual(expected[31], (260, 255))
        self.assertEqual(expected[15], self.points[15])
        self.assertEqual(self.fusion.last_metadata[27]["reason"], "jitter")
        self.assertEqual(self.fuse(10.20, unstable=(27,), sample_time=10.17), self.points)
        self.assertEqual(self.fuse(10.6, unstable=(27,), sample_time=10.15), self.points)
        self.assertEqual(self.fuse(10.7, unstable=(27,), pose_time=10.15), self.points)

    def test_large_depth_or_projected_disagreement_keeps_cv(self):
        self.points[15] = (230, 140)
        self.world[15] = SimpleNamespace(x=230., y=140., z=8.)
        self.assertEqual(self.fuse(10.05, unstable=(15,)), self.points)
        self.world[15].z = 0.
        self.points[15] = (230, 148)
        self.assertEqual(self.fuse(10.10, unstable=(15,)), self.points)
        self.points[15] = (238, 144)
        self.assertEqual(self.fuse(10.15, unstable=(15,), world=False), self.points)

    def test_wait_only_for_eligible_limb(self):
        self.points[15] = (238, 144)
        self.world[15] = SimpleNamespace(x=238., y=144., z=0.)
        sample = {"clock_ready": True, "host_aligned_time": 10.10, "quaternion": (1., 0., 0., 0.)}
        with patch("fusion.wait_for_imu_samples", return_value={"left_forearm": sample}) as wait:
            self.assertEqual(self.fuse(10.05, wait=True), self.points)
            wait.assert_not_called()
            self.assertEqual(self.fuse(10.10, unstable=(15,), wait=True)[15][1], 140)
            self.assertEqual(self.fusion.last_metadata[15]["source"], "imu")
        self.assertEqual(set(wait.call_args.args[0]), {"left_forearm"})

    def test_imu_wait_picks_later_arrival_and_leaves_out_stale_sample(self):
        name, limb = "climbtrics-imu-1", "left_forearm"
        history = deque([{"clock_ready": True, "host_aligned_time": 0.94}])
        with (patch.dict(sensors.imu_history, {name: history}),
              patch.dict(sensors.stats, {name: {"connected": True}}),
              patch.object(sensors.imu_changed, "wait") as wait):
            def receive(remaining):
                history.extend([{"clock_ready": True, "host_aligned_time": 0.993},
                                {"clock_ready": True, "host_aligned_time": 1.003}])
            wait.side_effect = receive
            matches = sensors.wait_for_imu_samples(
                (limb,), 1., deadline=time.monotonic() + .15, max_delta_s=.020, target_delta_s=.005)
            wait.assert_called_once()
            self.assertEqual(matches[limb]["host_aligned_time"], 1.003)
            matches = sensors.wait_for_imu_samples(
                (limb,), 2., deadline=time.monotonic(), max_delta_s=.020, target_delta_s=.005)
            self.assertFalse(matches)


if __name__ == "__main__":
    unittest.main()
