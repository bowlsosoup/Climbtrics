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
             left_calf='FALSE', right_calf='FALSE'):
        for _ in range(round(duration / .05)):
            result = dict(active_conditions=[], left_arm_activation=left_arm,
                          right_arm_activation=right_arm,
                          left_calf_activation=left_calf, right_calf_activation=right_calf)
            self.detector.check_pull_before_push(self.now, result)
            self.detector.check_repeated_pull_before_push(self.now, result)
            self.now += .05
        return result

    def pulse(self, side):
        self.step(.4, **{side + '_arm': 'TRUE'})
        return self.step(.4)

    def test_right_arm_sustained_pull_triggers_with_left_sensors_unknown(self):
        r = self.step(1., right_arm='TRUE', left_arm='UNKNOWN', left_calf='UNKNOWN')
        cue = next(c for c in r['active_conditions'] if c['id'] == 'pull_before_push')
        self.assertEqual(cue['sides'], ['right'])
        self.assertEqual(r['pull_before_push_sides']['left'], 'UNKNOWN')

    def test_both_sides_produce_one_shared_cue(self):
        r = self.step(1., left_arm='TRUE', right_arm='TRUE')
        cues = [c for c in r['active_conditions'] if c['id'] == 'pull_before_push']
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]['sides'], ['left', 'right'])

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
        self.assertEqual(self.detector.pull_before_push_start, dict(left=None, right=None))
        self.assertFalse(self.detector.repeated_pull['right']['events'])

    def test_right_push_resets_only_right_hold(self):
        self.step(.5, left_arm='TRUE', right_arm='TRUE')
        r = self.step(.5, left_arm='TRUE', right_arm='TRUE', right_calf='PUSH')
        self.assertEqual(r['pull_before_push_sides'], dict(left='YES', right='NO'))
        self.assertEqual(r['active_conditions'][0]['sides'], ['left'])


if __name__ == '__main__':
    unittest.main()
