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
        self.guide = HeldPoseAlignment(limbs=tuple(JOINTS), path=self.path)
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

    def test_default_calibration_only_requires_both_arms(self):
        guide = HeldPoseAlignment(path=self.path)
        self.assertEqual(set(guide.limbs), {'left_forearm', 'right_forearm'})

    def test_all_four_limbs_save_independent_holds_and_reload(self):
        self.sequence("left_calf")
        self.assertTrue(self.guide.limbs["left_calf"].saved)
        self.assertEqual(self.guide.limbs["left_forearm"].pairs, [])
        self.sequence("left_forearm")
        data = json.loads(self.path.read_text())
        self.assertEqual(data["lengths"], {"left_calf": .36})
        self.assertEqual(data["alignments"]["waist"], {"existing": True})
        self.assertLess(data["alignments"]["left_forearm"]["fit_error_degrees"], 3)
        self.assertFalse(self.guide.limbs["right_forearm"].saved)
        self.assertFalse(self.guide.limbs["right_calf"].saved)
        self.sequence("right_forearm")
        self.sequence("right_calf")
        reopened = HeldPoseAlignment(limbs=tuple(JOINTS), path=self.path)
        self.assertEqual(set(reopened.limbs), {"left_forearm", "right_forearm", "left_calf", "right_calf"})
        self.assertTrue(all(g.saved for g in reopened.limbs.values()))
        self.assertFalse(self.guide.camera_locked)
        reopened.restart()
        self.assertFalse(any(g.saved for g in reopened.limbs.values()))

    def test_reassigned_imu_requires_new_calibration(self):
        self.sequence("left_forearm")
        data = json.loads(self.path.read_text())
        self.assertEqual(data["imu_devices"]["left_forearm"], 1)
        data["imu_devices"]["left_forearm"] = 4
        self.path.write_text(json.dumps(data))
        reopened = HeldPoseAlignment(path=self.path)
        self.assertFalse(reopened.limbs["left_forearm"].saved)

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

    def test_duplicate_packet_without_capture_time_waits_for_new_sample(self):
        name = "left_forearm"
        guide = self.guide.limbs[name]
        xyz, q = self.pose(name, 0)
        guide.last_device_time = 1
        self.assertIsNone(guide.last_sample_capture)
        for capture in (10., 10.05):
            sample = dict(clock_ready=True, host_aligned_time=capture,
                          quaternion=q, device_timestamp_us=1)
            self.guide.update(capture, capture, self.landmarks, xyz, {name: [sample]}, set())
            self.assertEqual(guide.status, "Waiting for a new IMU batch")
            self.assertEqual(guide.hold, [])
        sample = dict(clock_ready=True, host_aligned_time=10.1,
                      quaternion=q, device_timestamp_us=2)
        self.guide.update(10.1, 10.1, self.landmarks, xyz, {name: [sample]}, set())
        self.assertEqual(guide.last_sample_capture, 10.1)
        self.assertEqual(len(guide.hold), 1)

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
        self.assertIn("retry side pose 2", self.guide.limbs["left_forearm"].status)
        self.assertEqual(len(self.guide.limbs["left_forearm"].pairs),1)

    def test_failed_side_fit_can_retry_successfully_without_repeating_down(self):
        name='left_forearm'
        self.sequence(name,wrong_imu=True)
        guide=self.guide.limbs[name]
        reference=guide.pairs[0]
        self.assertEqual(len(guide.pairs),1)
        self.hold(name,1)
        self.assertTrue(guide.saved)
        np.testing.assert_allclose(guide.pairs[0][0],reference[0])
        np.testing.assert_allclose(guide.pairs[0][1],reference[1])

    def test_observation_timeout_preserves_down_reference(self):
        name='left_forearm'
        self.hold(name,0);self.now+=4
        reference=self.guide.limbs[name].pairs[0]
        self.guide.update(self.now,self.now,(),None,{},set())
        guide=self.guide.limbs[name]
        self.assertEqual(len(guide.pairs),1)
        self.assertIs(guide.pairs[0],reference)
        self.assertIn('retry pose 2',guide.status)
        self.hold(name,1)
        self.assertTrue(guide.saved)

    def test_shared_fit_rejection_is_not_saved_and_only_retries_side_pose(self):
        name='left_forearm'
        self.hold(name,0);self.now+=1.3
        reference=self.guide.limbs[name].pairs[0]
        self.guide.fit_validator=lambda limb,fit:'Shared check failed; retry side pose 2'
        with patch.object(self.guide,'_save') as save:
            self.hold(name,1)
            save.assert_not_called()
        guide=self.guide.limbs[name]
        self.assertFalse(guide.saved)
        self.assertIs(guide.pairs[0],reference)
        self.now+=1.3;self.guide.fit_validator=None
        self.hold(name,1)
        self.assertTrue(guide.saved)

    def test_sensor_clock_restart_requests_new_shared_reference(self):
        name='left_forearm'
        self.hold(name,0);self.now+=1.3
        self.guide.limbs[name].last_device_time=10**12
        self.hold(name,1)
        guide=self.guide.limbs[name]
        self.assertTrue(guide.needs_shared_hold)
        self.assertEqual(guide.pairs,[])
        self.assertIn('new arms-down reference required',guide.status)
        self.guide.restart()
        self.assertFalse(self.guide.limbs[name].needs_shared_hold)

    def test_saved_limb_clock_restart_also_invalidates_reference(self):
        name='left_forearm';self.sequence(name)
        self.assertTrue(self.guide.limbs[name].saved)
        self.guide.limbs[name].last_device_time=10**12
        self.hold(name,1,frames=1)
        self.assertFalse(self.guide.limbs[name].saved)
        self.assertTrue(self.guide.limbs[name].needs_shared_hold)

    def test_older_matched_packet_does_not_invalidate_saved_reference(self):
        name='left_forearm';self.sequence(name)
        guide=self.guide.limbs[name]
        guide.last_aligned_time=self.now+100
        guide.last_device_time=10**12
        self.hold(name,1,frames=1)
        self.assertTrue(guide.saved)
        self.assertFalse(guide.needs_shared_hold)
        self.assertEqual(guide.last_device_time,10**12)

    def test_forearm_twist_does_not_reset_steady_axis_hold(self):
        guide=self.guide.limbs['left_forearm']
        guide.pairs=[(np.array([1.,0.,0.,0.]),np.array([0.,1.,0.]))]
        side=np.array([np.cos(np.pi/4),np.sin(np.pi/4),0.,0.])
        for i in range(16):
            angle=np.radians(i*5)
            twist=np.array([np.cos(angle/2),0.,0.,np.sin(angle/2)])
            q=multiply(side,twist)
            self.guide._hold('left_forearm',guide,20+i*.04,20+i*.04,q,np.array([1.,0.,0.]),None)
        self.assertEqual(len(guide.hold),16)
        self.assertLess(guide.axis_travel_deg,.001)
        self.assertGreater(guide.quaternion_rotation_deg,60.)
        self.assertIn('twist ignored',guide.stability_reason)
        # Swing of the bone axis still resets the current hold, keeping pose1.
        swing=np.array([np.cos(np.radians(30)/2),np.sin(np.radians(30)/2),0.,0.])
        q=multiply(swing,q)
        self.guide._hold('left_forearm',guide,20.64,20.64,q,np.array([1.,0.,0.]),None)
        self.assertEqual(len(guide.hold),1)
        self.assertEqual(len(guide.pairs),1)
        self.assertIn('axis moved',guide.stability_reason)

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


class QuaternionSweepFitTests(unittest.TestCase):
    def observations(self):
        base=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        a=np.radians(30.)
        mapping=base@np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
        observations=[]
        from held_pose_alignment import rotation,unit
        for stage,phi in [('overhead',0.),('forward',40.)]:
            for theta in np.linspace(-150,150,80):
                t=np.radians(theta)/2.;p=np.radians(phi)
                q=np.array([np.cos(t),-np.sin(p)*np.sin(t),np.cos(p)*np.sin(t),0.])
                camera=unit((mapping@rotation(q)@np.array([0.,0.,-1.]))[:2])
                observations.append(dict(stage=stage,time=len(observations)*.04,
                                         quaternion=q.tolist(),camera_direction=camera.tolist()))
        return observations

    def test_multi_pose_fit_recovers_heading_without_flattening_depth(self):
        from held_pose_alignment import fit_sweep_orientation
        down=(np.array([1.,0.,0.,0.]),np.array([0.,1.,0.]))
        fit=fit_sweep_orientation(down,self.observations())
        self.assertAlmostEqual(fit['sweep_heading_deg'],30.,places=2)
        self.assertLess(fit['sweep_validation_p90_deg'],.01)
        np.testing.assert_allclose(fit['axis_sensor'],[0.,0.,-1.])
        self.assertAlmostEqual(np.linalg.det(fit['reference_to_camera']),1.)

    def test_single_stage_and_inconsistent_pairs_cannot_be_accepted(self):
        from held_pose_alignment import fit_sweep_orientation
        down=(np.array([1.,0.,0.,0.]),np.array([0.,1.,0.]))
        with self.assertRaises(ValueError):fit_sweep_orientation(down,self.observations()[:80])
        observations=self.observations()
        rng=np.random.default_rng(12)
        for o in observations:
            angle=rng.uniform(-np.pi,np.pi)
            o['camera_direction']=[np.cos(angle),np.sin(angle)]
        with self.assertRaises(ValueError):fit_sweep_orientation(down,observations)


if __name__ == "__main__":
    unittest.main()
