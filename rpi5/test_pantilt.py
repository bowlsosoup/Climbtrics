"""Deterministic controller tests; no GPIO or servo hardware is accessed."""

import math
import time
import unittest
from unittest.mock import patch

from pantilt import PanTilt, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, _Axis


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now


class PWM:
    def __init__(self, **kwargs):
        self.values = []
        self.stopped = True

    def start(self, duty):
        self.stopped = False
        self.values.append(duty)

    def change_duty_cycle(self, duty):
        if self.stopped:
            raise AssertionError("PWM duty changed while output was off")
        self.values.append(duty)

    def stop(self):
        self.stopped = True


class PanTiltTests(unittest.TestCase):
    def make_controller(self, **kwargs):
        clock = Clock()
        kwargs.setdefault("pan_enabled",True)
        kwargs.setdefault("pan_continuous",False)
        controller = PanTilt(pwm_factory=PWM, clock=clock, start_thread=False, **kwargs)
        self.addCleanup(controller.close, recenter=False)
        return controller, clock

    @staticmethod
    def tick(controller, clock, count=1):
        for _ in range(count):
            clock.now += .02
            with controller._lock:
                controller._tick(clock.now, .02)

    def test_upward_tilt_status_follows_tracking_command(self):
        controller, clock = self.make_controller(error_tau=0, kd_tilt=0)
        controller.update(0, -.5)
        self.tick(controller, clock, 10)
        self.assertTrue(controller.tilt_command_up)

        controller.update(0, .5)
        previous_pulse = controller.tilt_us
        self.tick(controller, clock)
        self.assertGreater(controller.tilt_us, previous_pulse)
        self.assertFalse(controller.tilt_command_up)

        controller.update(0, -.5)
        self.tick(controller, clock)
        self.assertTrue(controller.tilt_command_up)
        clock.now += controller.target_timeout
        self.assertFalse(controller.tilt_command_up)

    def test_tracking_does_not_depend_on_observation_rate(self):
        results = []
        for fps in (5, 15, 30, 100):
            controller, clock = self.make_controller()
            next_observation = clock.now
            for _ in range(100):
                if clock.now + 1e-8 >= next_observation:
                    controller.update(.4, -.3, timestamp=clock.now)
                    next_observation += 1 / fps
                self.tick(controller, clock)
            results.append((controller.pan_us, controller.tilt_us))
        for result in results:
            self.assertAlmostEqual(result[0], results[0][0], places=6)
            self.assertAlmostEqual(result[1], results[0][1], places=6)

    def test_updates_do_not_write_pwm_or_refresh_duplicate_timestamps(self):
        controller, clock = self.make_controller()
        stamp = clock.now
        self.assertTrue(controller.update(.9, .8, timestamp=stamp))
        for _ in range(100):
            self.assertFalse(controller.update(.9, .8, timestamp=stamp))
        self.assertEqual(len(controller._pan.values), 1)
        self.tick(controller, clock, 30)
        held = (controller.pan_us, controller.tilt_us)
        self.tick(controller, clock, 30)
        self.assertEqual(held, (controller.pan_us, controller.tilt_us))
        self.assertEqual(controller._mode, "hold")
        self.assertFalse(controller.update(.5, 0, timestamp=clock.now - 1))
        self.assertFalse(controller.update(.5, 0, timestamp=clock.now + .1))

    def test_hold_cancels_tracking_and_position_targets(self):
        controller, clock = self.make_controller()
        controller.set_target(PAN_MAX, TILT_MAX)
        self.tick(controller, clock, 10)
        controller.hold()
        held = (controller.pan_us, controller.tilt_us)
        self.tick(controller, clock, 100)
        self.assertEqual(held, (controller.pan_us, controller.tilt_us))
        self.assertEqual(controller._pan_axis.velocity, 0)

    def test_speed_acceleration_and_physical_endpoint_braking(self):
        axis = _Axis(1500., 300., 600.)
        for desired in ([300.] * 500 + [-300.] * 500 + [300.] * 500):
            before, velocity = axis.position, axis.velocity
            axis.advance(desired, .02, PAN_MIN, PAN_MAX)
            self.assertLessEqual(abs(axis.velocity), 300. + 1e-7)
            self.assertLessEqual(abs(axis.velocity - velocity), 600. * .02 + 1e-7)
            self.assertLessEqual(abs(axis.position - before), 300. * .02 + 1e-7)
            self.assertTrue(PAN_MIN <= axis.position <= PAN_MAX)

    def test_search_runs_independently_and_stops_when_heartbeat_expires(self):
        controller, clock = self.make_controller()
        reversals, previous_direction = 0, None
        for n in range(1600):
            if n % 5 == 0:
                controller.search(speed=180., margin=25.)
            self.tick(controller, clock)
            if previous_direction is not None and controller._search_direction != previous_direction:
                reversals += 1
                self.assertLess(abs(controller._pan_axis.velocity), 15)
            previous_direction = controller._search_direction
            self.assertTrue(PAN_MIN <= controller.pan_us <= PAN_MAX)
            self.assertTrue(TILT_MIN <= controller.tilt_us <= TILT_MAX)
            self.assertLessEqual(abs(controller._pan_axis.velocity), 180. + 1e-7)
        self.assertGreaterEqual(reversals, 3)
        self.tick(controller, clock, 30)
        held = controller.pan_us
        self.tick(controller, clock, 100)
        self.assertEqual(held, controller.pan_us)
        self.assertEqual(controller._mode, "hold")

    def test_all_command_paths_clamp_and_partial_targets_are_preserved(self):
        controller, clock = self.make_controller()
        controller.set_target(pan_us=99999)
        controller.set_target(tilt_us=-99999)
        self.assertEqual(controller.pan_target, PAN_MAX)
        self.assertEqual(controller.tilt_target, TILT_MIN)
        self.tick(controller, clock, 500)
        self.assertAlmostEqual(controller.pan_us, PAN_MAX, delta=.01)
        self.assertAlmostEqual(controller.tilt_us, TILT_MIN, delta=.01)
        controller.move_to(-9999, 9999)
        self.assertEqual((controller.pan_us, controller.tilt_us), (PAN_MIN, TILT_MAX))
        for duty in controller._pan.values:
            self.assertTrue(PAN_MIN / 200 <= duty <= PAN_MAX / 200)
        for duty in controller._tilt.values:
            self.assertTrue(TILT_MIN / 200 <= duty <= TILT_MAX / 200)
        controller.close(recenter=False)
        controller.close(recenter=False)
        self.assertTrue(controller._pan.stopped and controller._tilt.stopped)

    def test_approaching_center_brakes_before_arrival(self):
        controller, clock = self.make_controller()
        controller.update(.6, 0, timestamp=clock.now)
        base = controller._tracking_speed(0, controller.kp_pan, controller.kd_pan, 0.)
        clock.now += .1
        controller.update(.3, 0, timestamp=clock.now)
        braking = controller._tracking_speed(0, controller.kp_pan, controller.kd_pan, .05)
        self.assertLess(braking, base)
        self.assertGreaterEqual(braking, 0.)

    def test_invalid_inputs_never_reach_pwm(self):
        controller, _ = self.make_controller()
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                controller.update(value, 0)
            with self.assertRaises(ValueError):
                controller.set_target(value)
            with self.assertRaises(ValueError):
                controller.move_to(value)
        self.assertEqual(len(controller._pan.values), 1)

    def test_low_latency_filters_respond_faster_without_raising_motion_limits(self):
        baseline, before_clock = self.make_controller(error_tau=.08, derivative_tau=.12)
        fast, fast_clock = self.make_controller(error_tau=.04, derivative_tau=.06, target_timeout=.20)
        for controller, clock in ((baseline, before_clock), (fast, fast_clock)):
            controller.update(0., 0.)
            clock.now += .067
            controller.update(.8, 0.)
        self.assertGreater(fast._filtered[0], baseline._filtered[0])
        self.assertEqual(fast._pan_axis.speed_limit, baseline._pan_axis.speed_limit)
        self.assertEqual(fast._pan_axis.acceleration, baseline._pan_axis.acceleration)
        self.tick(fast, fast_clock, 11)
        self.assertEqual(fast._mode, "hold")

    def test_background_thread_has_no_camera_triggered_bursts(self):
        controller = PanTilt(pwm_factory=PWM, rate_hz=50, pan_enabled=True, pan_continuous=False)
        try:
            started = time.monotonic()
            while time.monotonic() - started < .15:
                controller.update(.8, 0)
                time.sleep(.0005)
            elapsed = time.monotonic() - started
            self.assertGreater(len(controller._pan.values), 2)
            self.assertLessEqual(len(controller._pan.values), math.ceil(elapsed * 50) + 2)
        finally:
            controller.close(recenter=False)


if __name__ == "__main__":
    unittest.main()


class DisabledPanTests(unittest.TestCase):
    def test_disabled_pan_never_outputs_a_position_pulse(self):
        controller=PanTilt(pwm_factory=PWM,clock=Clock(),start_thread=False,pan_enabled=False,pan_continuous=False)
        try:
            controller.move_to(pan_us=PAN_MAX,tilt_us=1500)
            controller.center()
            self.assertEqual(controller._pan.values,[])
            self.assertTrue(controller._pan.stopped)
            self.assertTrue(controller._tilt.values)
        finally:
            controller.close(recenter=False)

class ContinuousPanTests(unittest.TestCase):
    def make_controller(self):
        clock=Clock()
        controller=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,pan_continuous=True)
        self.addCleanup(controller.close,recenter=False)
        return controller,clock

    def tick(self,p,c,n):
        for _ in range(n):
            c.now+=.02;p._tick(c.now,.02)

    def test_start_hold_and_center_leave_pan_pwm_off(self):
        p, c = self.make_controller()
        self.assertTrue(p._pan.stopped)
        p.set_pan_neutral(1490)
        p.move_to(tilt_us=1600)
        self.assertEqual(p._pan.values, [])

        p.update(.8, 0., timestamp=c.now)
        self.tick(p, c, 4)
        self.assertFalse(p._pan.stopped)
        p.hold()
        self.assertTrue(p._pan.stopped)
        p.pulse_pan(-20, .2)
        self.assertFalse(p._pan.stopped)
        p.center()
        self.assertTrue(p._pan.stopped)

    def test_control_loop_disables_pan_pwm_on_error(self):
        p, _ = self.make_controller()
        p.pulse_pan(120, .1)
        self.assertFalse(p._pan.stopped)
        with patch.object(p, "_tick", side_effect=RuntimeError("control error")):
            with self.assertRaisesRegex(RuntimeError, "control error"):
                p._loop()
        self.assertTrue(p._pan.stopped)

    def test_stale_camera_and_timed_test_stop_pan(self):
        p,c=self.make_controller()
        p.update(.8,0.,timestamp=c.now);self.tick(p,c,25)
        self.assertTrue(p._pan.stopped)
        p.pulse_pan(20,.1);self.tick(p,c,8)
        self.assertTrue(p._pan.stopped)

    def test_position_and_search_commands_are_rejected(self):
        p,c=self.make_controller()
        with self.assertRaises(ValueError):p.move_to(pan_us=1300)
        with self.assertRaises(ValueError):p.set_target(pan_us=1300)
        with self.assertRaises(ValueError):p.search()
        with self.assertRaises(ValueError):p.pulse_pan(200,1.)
        p.set_pan_neutral(1490)
        self.assertEqual(p.pan_us,1490)

class ManualContinuousPulseTests(unittest.TestCase):
    def test_manual_pulse_starts_immediately_and_can_be_repeated(self):
        clock=Clock();p=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,pan_continuous=True)
        try:
            p.pulse_pan(20,.5)
            self.assertEqual(p.pan_us,1520.)
            self.assertAlmostEqual(p._pan.values[-1],7.6)
            for _ in range(28):clock.now+=.02;p._tick(clock.now,.02)
            self.assertEqual(p.pan_us,1500.)
            p.pulse_pan(-20,.2)
            self.assertEqual(p.pan_us,1480.)
            with self.assertRaises(ValueError):p.pulse_pan(20,.6)
        finally:p.close(recenter=False)


class BidirectionalPanPulseTests(unittest.TestCase):
    def test_positive_and_negative_offsets_are_symmetric_about_calibrated_stop(self):
        clock=Clock();p=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,pan_continuous=True)
        try:
            p.set_pan_neutral(1400)
            p.pulse_pan(120,.2)
            self.assertEqual(p.pan_us,1520.)
            self.assertAlmostEqual(p._pan.values[-1],7.6)
            p.pulse_pan(-120,.2)
            self.assertEqual(p.pan_us,1280.)
            self.assertAlmostEqual(p._pan.values[-1],6.4)
            p.hold();self.assertEqual(p.pan_us,1400.)
            p.set_pan_neutral(1800);p.pulse_pan(200,.2)
            self.assertEqual(p.pan_us,2000.)
        finally:p.close(recenter=False)


class TrackingPanWorkingPulseTests(unittest.TestCase):
    def test_camera_tracking_uses_the_physically_verified_pulses(self):
        for error,expected in [(.6,1620.),(-.6,1380.)]:
            clock=Clock();p=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,pan_continuous=True)
            try:
                p.update(error,0.,timestamp=clock.now)
                clock.now+=.02;p._tick(clock.now,.02)
                self.assertEqual(p.pan_us,expected)
                p.hold();self.assertEqual(p.pan_us,1500.)
            finally:p.close(recenter=False)

    def test_pulse_tracking_continues_after_multiple_seconds_of_motion(self):
        clock = Clock()
        p = PanTilt(pwm_factory=PWM, clock=clock, start_thread=False,
                    pan_continuous=True, pan_pulse_tracking=True)
        self.addCleanup(p.close, recenter=False)

        def track(errors):
            for error in errors:
                clock.now += .02
                p.update(error, 0., timestamp=clock.now)
                p._tick(clock.now, .02)

        track([.8] * 150)
        self.assertGreater(len(p._pan.values), 10)
        self.assertTrue(all(d > 7.5 for d in p._pan.values))
        previous_count = len(p._pan.values)
        track([-.8] * 100)
        self.assertTrue(any(d < 7.5 for d in p._pan.values[previous_count:]))


class SettledPanTrackingTests(unittest.TestCase):
    def test_pulses_stop_and_wait_for_new_camera_observation(self):
        clock=Clock();p=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,
                              pan_continuous=True,pan_pulse_tracking=True,deadband=.08)
        try:
            p.update(.3,0.,timestamp=clock.now)
            clock.now+=.02;p._tick(clock.now,.02)
            self.assertEqual(p.pan_us,1620.)
            for _ in range(5):clock.now+=.02;p._tick(clock.now,.02)
            self.assertEqual(p.pan_us,1500.)
            for _ in range(7):clock.now+=.02;p._tick(clock.now,.02)
            self.assertEqual(p.pan_us,1500.)  # Old observation cannot start another pulse.
            p.update(.3,0.,timestamp=clock.now);clock.now+=.02;p._tick(clock.now,.02)
            self.assertEqual(p.pan_us,1620.)
        finally:p.close(recenter=False)

    def test_delayed_stationary_target_converges_without_repeated_reversals(self):
        from collections import deque
        clock=Clock();p=PanTilt(pwm_factory=PWM,clock=clock,start_thread=False,pan_sign=-1,
                              pan_continuous=True,pan_pulse_tracking=True,deadband=.08)
        error=.5;delayed=deque([error]*5,maxlen=5);directions=[]
        try:
            for _ in range(400):
                p.update(delayed[0],0.,timestamp=clock.now)
                clock.now+=.02;p._tick(clock.now,.02)
                error+=p._pan_offset*.01*.02
                delayed.append(error)
                direction=1 if p._pan_offset>0 else -1 if p._pan_offset<0 else 0
                if direction and (not directions or direction!=directions[-1]):directions.append(direction)
            self.assertLess(abs(error),.12)
            self.assertLessEqual(len(directions),3)
            self.assertEqual(p.pan_us,1500.)
        finally:p.close(recenter=False)
