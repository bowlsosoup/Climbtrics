import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    from fusion import LimbFusion
    from held_pose_alignment import HeldPoseAlignment
    from pose_cpu import draw_pose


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
        self.assertEqual(self.fuse(10.), self.points)

    def fuse(self, now, *, unstable=(), sample_time=None, pose_time=None):
        timestamp = now if sample_time is None else sample_time
        imu = {limb: [{"clock_ready": True, "host_aligned_time": timestamp,
                       "quaternion": (1., 0., 0., 0.)}]
               for limb in ("left_forearm", "left_calf")}
        return self.fusion.fuse(self.points, self.landmarks, None, imu, now, (640, 480),
                                unstable_joints=unstable, pose_time=pose_time)

    def test_occluded_wrist_reaches_wireframe_without_world_landmarks(self):
        self.landmarks[15].visibility = .1
        self.points[15] = (160, 180)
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
        self.fuse(10.05)
        corrected = self.fuse(10.10)
        self.assertEqual(corrected[13], (205, 140))
        self.assertEqual(corrected[15], (245, 140))
        self.assertEqual(self.fuse(12.), self.points)

    def test_calf_corrects_for_local_jitter_with_fresh_imu_only(self):
        self.landmarks[27].visibility = .1
        self.points[27] = (100, 390)
        self.assertEqual(self.fuse(10.05), self.points)
        self.assertEqual(self.fuse(10.1), self.points)
        expected = self.fuse(10.15, unstable=(27,))
        self.assertEqual(expected[27], (255, 250))
        self.assertEqual(expected[31], (260, 255))
        self.assertEqual(expected[15], self.points[15])
        self.assertEqual(self.fusion.last_metadata[27]["reason"], "jitter")
        self.assertEqual(self.fuse(10.6, unstable=(27,), sample_time=10.15), self.points)
        self.assertEqual(self.fuse(10.7, unstable=(27,), pose_time=10.15), self.points)


if __name__ == "__main__":
    unittest.main()
