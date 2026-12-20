import unittest
from conditions import EMGActivation, ConditionDetector


class EMGActivationTests(unittest.TestCase):
    def feed(self, channel, value, start, duration):
        for i in range(round(duration / .05)):
            channel.update(value, start + i * .05)
        return channel.state

    def test_different_resting_levels_are_inactive_and_contractions_detected(self):
        for calf, quiet, active, expected in [(False, .8, 6., 'TRUE'),
                                              (False, 3.7, 12., 'TRUE'),
                                              (True, 60., 100., 'SUPPORT'),
                                              (True, 1., 40., 'PUSH')]:
            with self.subTest(calf=calf, quiet=quiet):
                c = EMGActivation(calf)
                self.assertEqual(self.feed(c, quiet, 0., 3.), 'FALSE')
                self.assertEqual(self.feed(c, active, 3., .5), expected)
                self.assertEqual(self.feed(c, quiet, 3.5, .5), 'FALSE')

    def test_spike_does_not_activate_or_poison_future_threshold(self):
        c = EMGActivation()
        self.feed(c, 1., 0., 3.)
        c.update(1800., 3.)
        self.assertEqual(c.state, 'FALSE')
        self.feed(c, 1., 3.05, .5)
        self.assertLess(c.on, 5.)
        self.assertEqual(self.feed(c, 8., 3.55, .5), 'TRUE')

    def test_sustained_hold_is_not_learned_as_rest(self):
        c = EMGActivation()
        self.feed(c, 1., 0., 3.)
        self.assertEqual(self.feed(c, 10., 3., 80.), 'TRUE')
        self.assertLess(c.on, 5.)

    def test_missing_data_expires_and_reconnect_requires_confirmation(self):
        c = EMGActivation()
        self.feed(c, 1., 0., 3.)
        self.feed(c, 10., 3., .5)
        self.assertEqual(c.update(None, 5.), 'UNKNOWN')
        self.assertEqual(c.update(10., 5.1), 'UNKNOWN')
        self.assertEqual(self.feed(c, 10., 5.15, .5), 'TRUE')

    def quality_feed(self, channel, value, dc, start, duration):
        for i in range(round(duration / .05)):
            t = start + i * .05
            channel.update(value, t, dict(status='ok', dc=dc, sample_time=t))
        return channel.state

    def test_contact_background_shift_recovers_after_burst(self):
        c = EMGActivation()
        self.quality_feed(c, 1., 185., 0., 3.)
        self.quality_feed(c, 300., 800., 3., 1.)
        self.assertEqual(c.state, 'TRUE')
        self.assertEqual(self.quality_feed(c, 12., 210., 4., 1.), 'UNKNOWN')
        self.assertEqual(self.quality_feed(c, 12., 210., 5., 2.), 'FALSE')
        self.assertAlmostEqual(c.baseline, 12.)
        self.assertEqual(self.quality_feed(c, 100., 400., 7., 1.), 'TRUE')

    def test_held_contraction_without_contact_shift_is_not_relearned(self):
        c = EMGActivation()
        self.quality_feed(c, 1., 185., 0., 3.)
        self.quality_feed(c, 300., 185., 3., 1.)
        self.assertEqual(self.quality_feed(c, 12., 185., 4., 10.), 'TRUE')
        self.assertLess(c.baseline, 2.)

    def test_clipping_immediately_cancels_activation(self):
        c = EMGActivation()
        self.quality_feed(c, 1., 185., 0., 3.)
        self.quality_feed(c, 100., 400., 3., 1.)
        self.assertEqual(c.update(1400., 4., dict(status='clipped', dc=800.)), 'UNKNOWN')
        self.assertEqual(c.quality_status, 'clipped')
        self.assertEqual(self.quality_feed(c, 1., 185., 4.1, .5), 'FALSE')

    def test_repeated_packet_does_not_confirm_activation(self):
        c = EMGActivation()
        self.quality_feed(c, 1., 185., 0., 3.)
        q = dict(status='ok', dc=185., sample_time=3.)
        for i in range(10):
            c.update(100., 3. + i * .05, q)
        self.assertEqual(c.state, 'FALSE')
        self.assertEqual(self.quality_feed(c, 100., 185., 3.5, .5), 'TRUE')

    def test_adc_rails_are_invalid_but_regular_waveforms_are_not(self):
        from sensors import emg_window_features
        for values in ([185., 186., 4095., 185., 186.], [0., 180., 185., 180., 183.]):
            f = emg_window_features(values)
            self.assertEqual(f['status'], 'clipped')
            self.assertIsNotNone(f['rms'])  # Retained for diagnosis.
        self.assertEqual(emg_window_features([180., 200., 175., 210., 185.])['status'], 'ok')

    def test_resting_sensor_offset_does_not_create_leg_dominance(self):
        detector = ConditionDetector(feedback_enabled=False)
        for i in range(100):
            result = {'active_conditions': []}
            readings = dict(left_calf=60., right_calf=1.)
            detector.check_activation(readings, i * .05, result)
            detector.check_dominant_leg(readings, i * .05, result)
        self.assertEqual(result['dominant_leg'], 'BALANCED')
        self.assertEqual(result['active_conditions'], [])


class BilateralEMGConditionTests(unittest.TestCase):
    def setUp(self):
        self.detector = ConditionDetector(feedback_enabled=False)
        self.now = 0.

    def step(self, duration, *, left_arm='FALSE', right_arm='FALSE',
             left_calf='FALSE', right_calf='FALSE', moving_up=False):
        for _ in range(round(duration / .05)):
            result = dict(active_conditions=[], left_arm_activation=left_arm,
                          right_arm_activation=right_arm,
                          left_calf_activation=left_calf, right_calf_activation=right_calf)
            self.detector.check_pull_before_push(self.now, result, moving_up=moving_up)
            self.detector.check_repeated_pull_before_push(self.now, result)
            self.now += .05
        return result

    def pulse(self, side):
        self.step(.4, **{side + '_arm': 'TRUE'})
        return self.step(.4)

    def test_recent_arm_activation_matches_upward_tilt(self):
        r = self.step(.1, right_arm='TRUE', left_arm='UNKNOWN')
        self.assertEqual(r['active_conditions'], [])
        self.step(.4)
        r = self.step(.1, moving_up=True, left_calf='SUPPORT')
        self.assertEqual(r['active_conditions'][0]['sides'], ['right'])
        r = self.step(1.1, moving_up=True)
        self.assertEqual(r['active_conditions'], [])

    def test_recent_upward_tilt_can_precede_arm_activation(self):
        r = self.step(.1, moving_up=True)
        self.assertEqual(r['active_conditions'], [])
        self.step(.4)
        r = self.step(.1, left_arm='TRUE', right_arm='TRUE')
        self.assertEqual(len(r['active_conditions']), 1)
        self.assertEqual(r['active_conditions'][0]['sides'], ['left', 'right'])

    def test_either_calf_push_vetoes_both_arms_for_two_seconds(self):
        for side in ('left', 'right'):
            with self.subTest(side=side):
                self.detector.reset_state()
                r = self.step(.1, left_arm='TRUE', moving_up=True, **{side + '_calf': 'PUSH'})
                self.assertEqual(r['active_conditions'], [])
                r = self.step(1.8, left_arm='TRUE', moving_up=True)
                self.assertEqual(r['active_conditions'], [])
                r = self.step(.3, left_arm='TRUE', moving_up=True)
                self.assertEqual(r['active_conditions'][0]['id'], 'pull_before_push')

    def test_shift_weight_requires_one_second_of_dominance_and_misalignment(self):
        from conditions import HIP_KNEE_MARGIN

        aligned = dict(hip=(0, 0), knee=(0, 10))
        misaligned = dict(hip=(0, 0), knee=(HIP_KNEE_MARGIN + 1, 10))
        self.detector.dominant_leg = "LEFT"
        self.detector.dominant_start = 0.
        for now, leg in ((0., misaligned), (.9, misaligned), (.95, aligned),
                         (1., misaligned), (1.9, misaligned), (2., misaligned)):
            result = dict(active_conditions=[])
            self.detector.check_shift_weight(leg, aligned, now, result)
            self.assertEqual(bool(result["active_conditions"]), now == 2.)

    def test_flag_foot_requires_either_arm_active(self):
        self.detector.barn_door_last_event = 10.
        for left, right, expected in (("FALSE", "UNKNOWN", False), ("TRUE", "FALSE", True),
                                      ("UNKNOWN", "TRUE", True)):
            result = dict(active_conditions=[], left_arm_activation=left, right_arm_activation=right)
            self.detector.check_barn_door((), 10.1, result)
            self.assertEqual(bool(result["active_conditions"]), expected)

    def test_unknown_calf_does_not_count_as_absence_of_push(self):
        r = self.step(.1, right_arm='TRUE', moving_up=True, left_calf='UNKNOWN')
        self.assertEqual(r['pull_before_push'], 'UNKNOWN')
        self.assertEqual(r['active_conditions'], [])

    def test_right_repeated_pulls_trigger_move_legs_first(self):
        for _ in range(4):
            r = self.pulse('right')
        self.assertEqual(r['arm_before_leg_counts'], dict(left=0, right=4))
        self.assertEqual(r['active_conditions'][0]['sides'], ['right'])
        self.assertEqual(r['active_conditions'][0]['message'], 'MOVE LEGS FIRST')
        r = self.step(.1, right_calf='PUSH')
        self.assertEqual(r['arm_before_leg_counts']['right'], 0)
        self.assertEqual(r['active_conditions'], [])

    def test_alternating_sides_do_not_combine_repetition_counts(self):
        for side in ('left', 'right', 'left', 'right'):
            r = self.pulse(side)
        self.assertEqual(r['arm_before_leg_counts'], dict(left=2, right=2))
        self.assertEqual(r['active_conditions'], [])

    def test_unknown_and_reset_clear_right_counter(self):
        self.pulse('right')
        r = self.step(.1, right_arm='UNKNOWN')
        self.assertEqual(r['arm_before_leg_counts']['right'], 0)
        self.step(.5, right_arm='TRUE')
        self.assertEqual(len(self.detector.repeated_pull['right']['events']), 0)
        self.detector.reset_state()
        self.assertFalse(self.detector.repeated_pull['right']['events'])


class EMGConnectionTests(unittest.TestCase):
    def test_all_five_must_stay_connected_before_one_time_start(self):
        from emg_calibration import EMGCalibration
        from wearable_layout import DEVICE_BY_LIMB

        calibration = EMGCalibration()
        connections = dict.fromkeys(DEVICE_BY_LIMB, True)
        calibration.check_connections(0., connections)
        calibration.check_connections(1.9, connections)
        self.assertFalse(calibration.active)
        connections["waist"] = False
        calibration.check_connections(2., connections)
        connections["waist"] = True
        calibration.check_connections(3., connections)
        calibration.check_connections(4.99, connections)
        self.assertFalse(calibration.active)
        calibration.check_connections(5., connections)
        self.assertTrue(calibration.active)
        calibration.update(12., {})
        calibration.update(19., {})
        self.assertTrue(calibration.finished)
        calibration.check_connections(20., {})
        calibration.check_connections(21., connections)
        calibration.check_connections(23., connections)
        self.assertEqual(calibration.started, 12.)


if __name__ == '__main__':
    unittest.main()
