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


if __name__ == '__main__':
    unittest.main()
