"""Calibration endpoint counting must tolerate staggered BLE batches."""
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
    def run_hold(self, *, invalid_quaternion=False, clock_reset=False, yaw_twist=False, relaxed_pose=False, bent_pose=False):
        from wireframe_calibration import StandingCalibration
        from types import SimpleNamespace
        capture=StandingCalibration();arm=ArmAcceleration()
        xy=np.zeros((33,2))
        for indices,x,ys in [((11,13,15),200,(80,130,180)),((12,14,16),260,(80,130,180)),
                             ((23,25,27),210,(200,280,360)),((24,26,28),250,(200,280,360))]:
            for index,y in zip(indices,ys):xy[index]=(x,y)
        xy[29:33]=[(205,370),(245,370),(225,375),(265,375)]
        lm=[SimpleNamespace(visibility=.99,presence=.99) for _ in range(33)]
        result=None
        for i in range(51):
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
