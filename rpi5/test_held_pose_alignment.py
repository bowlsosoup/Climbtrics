import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if __package__:
    from .held_pose_alignment import HeldPoseAlignment, JOINTS, POSES, pose_reference, rotation, unit
else:
    from held_pose_alignment import HeldPoseAlignment, JOINTS, POSES, pose_reference, rotation, unit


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
        # The reference frame has +Z up. The upright synthetic camera sees -Z
        # reference gravity as +Y, with an arbitrary heading around gravity.
        mapping = (rotation(unit(np.array([1., 1., 0., 0.]))) @
                   rotation(unit(np.array([1., 0., 0., .23]))))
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

    def sequence(self, name, *, wrong_imu=False):
        self.hold(name, 0)
        self.now += 1.3  # allow the captured-pose message to finish
        self.assertEqual(len(POSES[name.split("_")[1]]), 2)
        self.assertIsNone(self.guide.limbs[name].fit)
        self.assertFalse(self.guide.limbs[name].saved)
        self.hold(name, 1, wrong_imu=wrong_imu)
        self.now += 1.3

    def test_both_limbs_save_after_two_holds_and_reload(self):
        self.sequence("left_calf")
        self.assertTrue(self.guide.limbs["left_calf"].saved)
        self.assertEqual(self.guide.limbs["left_forearm"].pairs, [])
        self.sequence("left_forearm")
        data = json.loads(self.path.read_text())
        self.assertEqual(data["lengths"], {"left_calf": .36})
        self.assertEqual(data["alignments"]["waist"], {"existing": True})
        self.assertLess(data["alignments"]["left_forearm"]["fit_error_degrees"], 3)
        reopened = HeldPoseAlignment(path=self.path)
        self.assertTrue(all(g.saved for g in reopened.limbs.values()))
        self.assertFalse(self.guide.camera_locked)
        reopened.restart()
        self.assertFalse(any(g.saved for g in reopened.limbs.values()))

    def test_wrong_pose_cached_frames_and_unmatched_imu(self):
        self.hold("left_forearm", 1)
        self.hold("left_forearm", 0, cached=True)
        self.hold("left_forearm", 0, ready=False)
        self.assertFalse(self.guide.limbs["left_forearm"].pairs)
        self.hold("left_forearm", 0)
        self.now += 1.3
        self.hold("left_forearm", 0)
        self.assertEqual(len(self.guide.limbs["left_forearm"].pairs), 1)

    def test_live_camera_between_imu_batches_keeps_the_pose_cue(self):
        name = "left_forearm"
        guide = self.guide.limbs[name]
        wrong, _ = self.pose(name, 1)
        correct, q = self.pose(name, 0)

        def update(capture, device_time, xyz, aligned_time):
            sample = dict(clock_ready=True, host_aligned_time=aligned_time,
                          quaternion=q, device_timestamp_us=device_time)
            self.guide.update(capture, capture, self.landmarks, xyz, {name: [sample]}, set())

        update(10.00, 1, wrong, 10.00)
        update(10.05, 1, wrong, 10.00)
        self.assertEqual(guide.status, "Move into the indicated pose")
        self.assertGreater(guide.pose_error_deg, 24)

        update(10.10, 2, correct, 10.10)
        update(10.20, 2, correct, 10.10)
        self.assertEqual(guide.status, "Hold still  0.0 / 1.0 s")
        self.assertEqual(len(guide.hold), 1)
        self.assertIsNone(guide.pose_error_deg)

        # The sample was initially ahead of the camera and is still in the
        # symmetric timing window. Its unchanged device stamp reveals the stall.
        update(10.30, 3, correct, 10.40)
        update(10.61, 3, correct, 10.40)
        self.assertEqual(guide.status, "Waiting for a new IMU batch")
        self.assertEqual(guide.hold, [])

    def test_straight_down_uses_projected_pose_for_both_limbs(self):
        for name in ("left_forearm", "left_calf"):
            with self.subTest(limb=name):
                xyz, q = self.pose(name, 0)
                prox, distal = JOINTS[name]
                image_points = xyz[:, :2] * 200 + [320, 240]
                # The wireframe is vertical even when the world landmarks
                # estimate a 70-degree tilt out of the image plane.
                angle = np.radians(70)
                xyz[distal] = xyz[prox] + .3 * np.array([0, np.cos(angle), np.sin(angle)])
                sideways = image_points.copy()
                sideways[distal] = sideways[prox] + [60, 0]
                for i in range(24):
                    self.now += .05
                    sample = dict(clock_ready=True, host_aligned_time=self.now,
                                  device_timestamp_us=round(self.now * 1e6), quaternion=q)
                    pixels = sideways if i == 0 else image_points
                    self.guide.update(self.now, self.now, self.landmarks, xyz,
                                      {name: [sample]}, set(), image_points=pixels)
                    if i == 0:
                        guide = self.guide.limbs[name]
                        self.assertTrue(guide.pose_error_in_image)
                        self.assertAlmostEqual(guide.pose_error_deg, 90)
                self.assertEqual(len(self.guide.limbs[name].pairs), 1)

    def test_side_on_pose_uses_visible_direction_and_skips_short_jitter(self):
        for name, screen_direction in (("left_forearm", [-60, 0]), ("left_calf", [60, 18])):
            with self.subTest(limb=name):
                guide = self.guide.limbs[name]
                xyz, q = self.pose(name, 0)
                # Pose 1 is already captured. Bad 3D depth still reports the
                # limb pointing down while the profile wireframe is correct.
                guide.pairs.append((q, np.array([0., 1., 0.])))
                prox, distal = JOINTS[name]
                image_points = xyz[:, :2] * 200 + [320, 240]
                image_points[distal] = image_points[prox] + screen_direction
                for i in range(19):
                    self.now += .05
                    sample = dict(clock_ready=True, host_aligned_time=self.now,
                                  device_timestamp_us=round(self.now * 1e6), quaternion=q)
                    self.guide.update(self.now, self.now, self.landmarks, xyz,
                                      {name: [sample]}, {prox} if i in (8, 9) else set(),
                                      image_points=image_points)
                    if i == 9:
                        self.assertEqual(guide.status, "Hold paused: wireframe jitter")
                        self.assertEqual(len(guide.hold), 8)
                self.assertEqual(len(guide.hold), 17)

    def test_image_plane_fit_rejects_across_chest_and_accepts_a_side_on_hold(self):
        name = "left_forearm"
        down, q_down = self.pose(name, 0)
        _, q_side = self.pose(name, 1)
        prox, distal = JOINTS[name]
        front_points = down[:, :2] * 200 + [320, 240]

        def update(q, points):
            self.now += .05
            sample = dict(clock_ready=True, host_aligned_time=self.now,
                          device_timestamp_us=round(self.now * 1e6), quaternion=q)
            self.guide.update(self.now, self.now, self.landmarks, None, {name: [sample]},
                              set(), image_points=points)

        for _ in range(24):
            update(q_down, front_points)
        self.now += 1.3
        across_chest = front_points.copy()
        across_chest[distal] = across_chest[prox] + [-60, 0]
        update(q_side, across_chest)
        arm = self.guide.limbs[name]
        self.assertEqual(arm.status, "Turn your left side toward the camera")
        self.assertEqual(arm.hold, [])

        profile = across_chest.copy()
        profile[[12, 24], 0] = profile[[11, 23], 0] - 8
        for _ in range(24):
            update(q_side, profile)
        self.assertIsNotNone(arm.fit)
        self.assertTrue(arm.saved)
        self.assertEqual(arm.fit["method"], "guided_projected_gravity_v3")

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
        annotated = self.guide.draw(frame, 11., timing)
        self.assertTrue(np.array_equal(annotated[:480], frame))
        self.assertTrue(np.any(annotated[480:] > 25))
        self.assertEqual(self.guide.draw(frame, 12.).shape, annotated.shape)

    def test_parallel_imu_holds_preserve_prior_file(self):
        before = self.path.read_bytes()
        self.sequence("left_forearm", wrong_imu=True)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIn("repeat", self.guide.limbs["left_forearm"].status)

    def test_pose_reference_pictures_follow_each_limbs_current_hold(self):
        front = pose_reference("left_forearm", 0)
        arm_profile = pose_reference("left_forearm", 1)
        calf_profile = pose_reference("left_calf", 1)
        self.assertIsNotNone(front)
        self.assertIsNotNone(arm_profile)
        self.assertIsNotNone(calf_profile)
        np.testing.assert_array_equal(front, pose_reference("left_calf", 0))
        np.testing.assert_array_equal(arm_profile[:, ::-1], pose_reference("right_forearm", 1))

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        first = self.guide.draw(frame, 10.)
        self.guide.limbs["left_forearm"].pairs.append(None)
        second = self.guide.draw(frame, 11.)
        self.assertEqual(first.shape, second.shape)
        np.testing.assert_array_equal(second[:480], frame)
        self.assertTrue(np.any(first[500:620, 416:] > 25))
        self.assertFalse(np.array_equal(first[500:620, 416:528], second[500:620, 416:528]))
        np.testing.assert_array_equal(first[500:620, 528:], second[500:620, 528:])

    def test_save_failure_allows_second_hold_to_be_retried(self):
        name = "left_forearm"
        guide = self.guide.limbs[name]
        before = self.path.read_bytes()
        with patch.object(self.guide, "_save", side_effect=OSError("write failed")):
            self.sequence(name)
        self.assertIn("repeat pose 2", guide.status)
        self.assertFalse(guide.saved)
        self.assertEqual(len(guide.pairs), 1)
        self.assertEqual(self.path.read_bytes(), before)
        self.hold(name, 1)
        self.assertTrue(guide.saved)

    def test_mirrored_right_limb_configuration(self):
        self.guide = HeldPoseAlignment(("right_forearm", "right_calf"), path=self.path)
        for name in self.guide.limbs:
            self.sequence(name)
            self.assertTrue(self.guide.limbs[name].saved)


if __name__ == "__main__":
    unittest.main()
