"""Calibration endpoint counting must tolerate staggered BLE batches."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from arm_acceleration import ArmAcceleration


class CalibrationPacketTests(unittest.TestCase):
    def setUp(self):
        self.arm = ArmAcceleration(); self.arm.stage = 'forward'
        self.xy = np.zeros((33, 2))
        for name in ('_update_waveforms', '_observe_training'):
            mocker = patch.object(self.arm, name); mocker.start(); self.addCleanup(mocker.stop)
        mocker = patch.object(self.arm, '_endpoint_reached', return_value=True)
        mocker.start(); self.addCleanup(mocker.stop)

    def observe(self, stamp, limbs):
        samples = {limb: [{'clock_ready': True, 'host_aligned_time': stamp, 'accel': (0.,0.,9.8)}]
                   for limb in limbs}
        features = {limb: (np.zeros(6), 0.) for limb in limbs}
        with patch.object(self.arm, '_features', return_value=features):
            self.arm.observe_sweeps(self.xy, stamp, samples, 60.)

    def test_staggered_streams_confirm_one_endpoint(self):
        self.observe(10., ['left_forearm'])
        self.assertEqual(self.arm._endpoint, 0)
        self.observe(10.04, ['right_forearm'])
        self.assertEqual(self.arm._endpoint, 1)
        self.assertEqual(self.arm._observe_training.call_count, 2)

    def test_missing_or_expired_stream_blocks_progress(self):
        self.observe(10., ['left_forearm'])
        self.observe(10.04, ['left_forearm'])
        self.assertEqual(self.arm._endpoint, 0)
        self.observe(10.40, ['right_forearm'])
        self.observe(10.44, ['right_forearm'])
        self.assertEqual(self.arm._endpoint, 0)

    def test_camera_gap_needs_a_new_confirmation(self):
        self.observe(10., ['left_forearm', 'right_forearm'])
        self.observe(10.40, ['left_forearm', 'right_forearm'])
        self.assertEqual(self.arm._endpoint, 0)
        self.observe(10.44, [])
        self.assertEqual(self.arm._endpoint, 1)
        self.assertEqual(self.arm._observe_training.call_count, 4)  # Missing batches never train.


class SharedStandingCaptureTests(unittest.TestCase):
    def run_hold(self, *, invalid_quaternion=False, clock_reset=False, yaw_twist=False,
                 relaxed_pose=False, bent_pose=False, arm=None, frames=51):
        from wireframe_calibration import StandingCalibration
        from types import SimpleNamespace
        capture = StandingCalibration()
        if arm is None:
            arm = ArmAcceleration()
        xy=np.zeros((33,2))
        for indices,x,ys in [((11,13,15),200,(80,130,180)),((12,14,16),260,(80,130,180)),
                             ((23,25,27),210,(200,280,360)),((24,26,28),250,(200,280,360))]:
            for index,y in zip(indices,ys):xy[index]=(x,y)
        xy[29:33]=[(205,370),(245,370),(225,375),(265,375)]
        lm=[SimpleNamespace(visibility=.99,presence=.99) for _ in range(33)]
        result=None
        for i in range(frames):
            t=10+i*.04
            angle=i*.01 if yaw_twist else 0.
            q=(np.cos(angle/2),0.,0.,np.sin(angle/2))
            packets={name:[dict(clock_ready=True,host_aligned_time=t,
                                device_timestamp_us=i if not clock_reset or i<25 else i-25,
                                quaternion=q if not invalid_quaternion else (0,0,0,0),
                                accel=(0.,0.,9.81))] for name in ('left_forearm','right_forearm')}
            observed = xy.copy()
            if relaxed_pose:
                # Natural outward arms and ten pixels of model sway over the hold.
                observed[[13,14],0] += 20
                observed[[15,16],0] += 45
                observed[:,0] += 5 * np.sin(i * .2)
                for index in (13,14,15,16):
                    lm[index].visibility = .62
            if bent_pose:
                observed[13] = (240,130)
                observed[15] = (200,135)
            result=capture.observe(observed,t,t,640,480,arm,packets,landmarks=lm)
        return capture,arm,result

    def test_named_profile_reuses_models_and_alignment_after_fresh_hold(self):
        from calibration_profile import load_profile, save_profile
        from fusion import (named_fusion_calibration, restart_fusion_calibration,
                            sync_fusion_quaternion_sweeps, sync_fusion_standing_hold,
                            verified_fusion_alignments)
        from held_pose_alignment import ACTIVE_LIMBS, METHOD

        trained = ArmAcceleration()
        trained.stage = "ready"
        trained._models["left_forearm"] = (np.zeros(6), np.ones(6), np.ones((6, 4)))
        trained._velocity_models["left_forearm"] = (
            np.zeros(6), np.ones(6), np.zeros((9, 6)), np.ones((9, 2, 2)),
        )
        trained._y_polarity["left_forearm"] = -1
        fit = dict(method=METHOD, axis_sensor=[0, 0, -1],
                   reference_to_camera=[[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        alignments = dict.fromkeys(ACTIVE_LIMBS, fit)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration_test"
            save_profile(path, trained, alignments)
            self.assertNotIn("emg", json.loads(path.read_text()))
            arm, saved_alignments = load_profile(path)
            self.assertEqual(arm.export_sweeps(), trained.export_sweeps())
            with named_fusion_calibration(saved_alignments):
                capture, _, result = self.run_hold(arm=arm, frames=50)
                self.assertIsNone(result)
                self.assertFalse(arm.ready)
                self.assertEqual(verified_fusion_alignments(), {})

                capture, _, result = self.run_hold(arm=arm)
                self.assertIsNotNone(result)
                self.assertTrue(arm.ready)
                self.assertIn("left_forearm", arm.baseline)
                hold = dict(capture.accepted_hold, landmarks=())
                sync_fusion_standing_hold(hold)
                sync_fusion_quaternion_sweeps(arm)
                self.assertEqual(verified_fusion_alignments(), alignments)

                restart_fusion_calibration(keep_alignments=True)
                self.assertEqual(verified_fusion_alignments(), {})
                sync_fusion_standing_hold(hold)
                self.assertEqual(verified_fusion_alignments(), alignments)

                restart_fusion_calibration()
                self.assertEqual(verified_fusion_alignments(), {})
                self.assertEqual(load_profile(path)[1], alignments)

            legacy = dict(json.loads(path.read_text()), emg={"left_forearm": 10.})
            path.write_text(json.dumps(legacy))
            legacy_arm, legacy_alignments = load_profile(path)
            self.assertEqual(legacy_arm.export_sweeps(), trained.export_sweeps())
            self.assertEqual(legacy_alignments, alignments)
            save_profile(path, legacy_arm, legacy_alignments)
            self.assertNotIn("emg", json.loads(path.read_text()))

    def test_both_consumers_use_the_same_full_hold_packets(self):
        capture,arm,result=self.run_hold(yaw_twist=True)
        self.assertIsNotNone(result)
        hold=capture.accepted_hold
        self.assertEqual(arm.stage,'overhead')
        for name,packets in hold['imu_samples'].items():
            self.assertGreater(packets[-1]['host_aligned_time']-packets[0]['host_aligned_time'],1.9)
            self.assertEqual(set(arm._baseline_samples[name]),{p['host_aligned_time'] for p in packets})
            quats=np.asarray([p['quaternion'] for p in packets]);mean=quats.mean(axis=0);mean/=np.linalg.norm(mean)
            np.testing.assert_allclose(hold['pairs'][name][0],mean)
        self.assertGreater(len(hold['camera_observations']),40)

    def test_relaxed_arms_and_small_sway_complete_shared_hold(self):
        capture, arm, result = self.run_hold(relaxed_pose=True)
        self.assertIsNotNone(result)
        self.assertIsNotNone(capture.accepted_hold)
        self.assertEqual(arm.stage, 'overhead')

    def test_obviously_bent_arm_still_blocks_capture(self):
        capture, arm, result = self.run_hold(bent_pose=True)
        self.assertIsNone(result)
        self.assertIsNone(capture.accepted_hold)
        self.assertEqual(arm.stage, 'baseline')

    def test_invalid_rotation_blocks_validator_and_fusion_together(self):
        capture,arm,result=self.run_hold(invalid_quaternion=True)
        self.assertIsNone(result)
        self.assertIsNone(capture.accepted_hold)
        self.assertEqual(arm.stage,'baseline')

    def test_clock_change_during_reference_blocks_shared_acceptance(self):
        capture,arm,result=self.run_hold(clock_reset=True)
        self.assertIsNone(result)
        self.assertIn('clock changed',capture.capture_status)
        self.assertEqual(arm.stage,'baseline')


if __name__ == '__main__':
    unittest.main()
