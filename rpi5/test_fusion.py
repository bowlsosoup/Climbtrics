import sys
import json
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
    from fusion import LimbFusion, fuse_pose, stable_imu_sample, axis_window
    from held_pose_alignment import HeldPoseAlignment
    from pose_cpu import draw_pose
    import sensors


class LiveFusionTest(unittest.TestCase):
    def test_disabled_holds_use_camera_without_prompt_or_capture(self):
        import fusion
        guide = self.fusion.guide
        guide.capture_holds = False
        guide.restart()
        self.fusion.shared_hold_time = 10.
        with patch.object(fusion, "_default_engine", self.fusion), patch.object(guide, "draw") as draw:
            fusion.update_fusion_calibration(self.landmarks, None, {}, 11., 11., self.points)
            frame = object()
            self.assertIs(fusion.draw_fusion_calibration(frame, 11.), frame)
            draw.assert_not_called()
            for status in fusion.fusion_calibration_status().values():
                self.assertFalse(status["ready"])
                self.assertTrue(status["camera_fallback"])
            self.assertTrue(all(not limb.hold for limb in guide.limbs.values()))

    def test_clock_reset_requests_common_standing_calibration(self):
        import fusion
        with patch.object(fusion, "_default_engine", self.fusion):
            self.assertFalse(fusion.fusion_needs_standing_reference())
            self.fusion.guide.limbs["left_forearm"].needs_shared_hold=True
            self.assertTrue(fusion.fusion_needs_standing_reference())
            fusion.restart_fusion_calibration()
            self.assertFalse(fusion.fusion_needs_standing_reference())
            self.assertIsNone(self.fusion.shared_hold_time)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.fusion = LimbFusion(enabled=True)
        self.fusion.guide = HeldPoseAlignment(limbs=("left_forearm", "right_forearm", "left_calf", "right_calf"), path=Path(temp.name) / "calibration.json")
        self.fit = {"axis_sensor": [1., 0., 0.], "reference_to_camera": np.eye(3).tolist()}
        for guide in self.fusion.guide.limbs.values():
            guide.fit = self.fit
            guide.saved = True
        self.fusion.verified_fits={name:repr(self.fit) for name in self.fusion.guide.limbs}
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

    def test_wrapper_uses_validated_points_and_keeps_raw_input_unchanged(self):
        raw = list(self.points)
        approved = list(self.points); approved[15] = (205, 170)
        with patch('fusion._default_engine', self.fusion):
            self.fusion.enabled = False
            output = fuse_pose(raw, self.landmarks, {}, 11., validated_points=approved,
                               unstable_joints=(15,), image_size=(640, 480))
        self.assertEqual(output, approved)
        self.assertEqual(raw, self.points)
        self.assertEqual(approved[15], (205, 170))

    def test_missing_validated_pose_never_falls_back_to_raw(self):
        with patch('fusion._default_engine', self.fusion):
            self.assertIsNone(fuse_pose(self.points, self.landmarks, {}, 11.,
                                       validated_points=None, image_size=(640, 480)))

    def stable_samples(self):
        return [{"clock_ready": True, "host_aligned_time": stamp, "quaternion": (1., 0., 0., 0.)}
                for stamp in (10.01, 10.04, 10.08, 10.10)]

    def test_stable_imu_overrides_wrong_camera_direction(self):
        self.landmarks[15].visibility = .1
        # Camera points downward, aligned IMU points right: old 10-degree veto fails.
        corrected = self.fusion.fuse(self.points, self.landmarks, self.world,
                                    {'left_forearm': self.stable_samples()}, 10.12,
                                    (640, 480), unstable_joints=(), pose_time=10.12)
        self.assertEqual(corrected[15], (230, 140))
        self.assertEqual(self.fusion.last_metadata[15]['decision'], 'applied stable IMU override')
        self.assertEqual(corrected[13], self.points[13])
        # A direction-rejected camera point cannot contaminate learned lengths.
        self.assertEqual(len(self.fusion.geometry['left_forearm']['lengths']), 1)

    def test_stability_requires_fresh_distinct_consistent_samples(self):
        samples = self.stable_samples()
        self.assertIsNotNone(stable_imu_sample(self.fit, samples, 10.12))
        self.assertIsNone(stable_imu_sample(self.fit, samples, 10.5))
        self.assertIsNone(stable_imu_sample(self.fit, [samples[-1]] * 10, 10.12))
        samples[0]['quaternion'] = (0., 0., 0., 1.)
        self.assertIsNone(stable_imu_sample(self.fit, samples, 10.12))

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
        self.assertEqual(self.fuse(10.1)[27], (255, 250))
        self.assertEqual(self.fusion.last_metadata[27]["reason"], "occlusion")
        expected = self.fuse(10.15, unstable=(27,))
        self.assertEqual(expected[27], (255, 250))
        self.assertEqual(expected[31], (260, 255))
        self.assertEqual(expected[15], self.points[15])
        self.assertEqual(self.fusion.last_metadata[27]["reason"], "jitter")
        self.assertEqual(self.fuse(10.20, unstable=(27,), sample_time=10.17), self.points)
        self.assertEqual(self.fuse(10.6, unstable=(27,), sample_time=10.15), self.points)
        self.assertEqual(self.fuse(10.7, unstable=(27,), pose_time=10.15), self.points)

    def test_right_limbs_correct_with_their_own_sensors(self):
        for name, (anchor, proximal, distal, attached), offsets in [
            ("right_forearm", (12, 14, 16, (18, 20, 22)), {14:(270,140), 16:(270,180), 18:(273,185)}),
            ("right_calf", (24, 26, 28, (30, 32)), {26:(260,250), 28:(260,305), 32:(265,310)})]:
            with self.subTest(limb=name):
                engine = LimbFusion(enabled=True); engine.guide = self.fusion.guide
                engine.verified_fits=dict(self.fusion.verified_fits)
                points = list(self.points)
                for index, point in offsets.items(): points[index] = point
                landmarks = [SimpleNamespace(visibility=.99, presence=.99) for _ in range(33)]
                world = [SimpleNamespace(x=x, y=y, z=0.) for x,y in points]
                sample = {"clock_ready": True, "host_aligned_time": 20., "quaternion": (1.,0.,0.,0.)}
                engine.fuse(points, landmarks, world, {name:[sample]}, 20., (640,480), unstable_joints=())
                landmarks[distal].visibility = .1
                points[distal] = (points[proximal][0]+70, points[proximal][1]+4)
                world[distal] = SimpleNamespace(x=points[distal][0],y=points[distal][1],z=0.)
                for stamp in [20.05,20.10]:
                    sample = dict(sample, host_aligned_time=stamp)
                    output = engine.fuse(points,landmarks,world,{name:[sample]},stamp,(640,480),unstable_joints=())
                self.assertEqual(output[distal], (points[proximal][0]+(40 if name.endswith('forearm') else 55),points[proximal][1]))
                self.assertEqual(engine.last_metadata[distal]['source'], 'imu')
                self.assertEqual(output[15], points[15])
                wrong = engine.fuse(points,landmarks,world,{'left_forearm':[sample]},20.15,(640,480),unstable_joints=())
                self.assertEqual(wrong[distal], points[distal])

    def test_occluded_wrist_uses_validated_elbow_and_holds_brief_imu_gap(self):
        self.landmarks[13].visibility = .1
        self.landmarks[15].visibility = .1
        samples = {'left_forearm': [{'clock_ready': True, 'host_aligned_time': stamp,
                                    'quaternion': (1.,0.,0.,0.)} for stamp in (10.02,10.06,10.10)]}
        def run(stamp, imu, reliable=(13,)):
            return self.fusion.fuse(self.points, self.landmarks, None, imu, stamp, (640,480),
                                    unstable_joints=(15,), occluded_wrists=(15,), reliable_joints=reliable)
        self.assertEqual(run(10.12, samples)[15], (230,140))
        # Elbow is reliable according to validator, despite its raw visibility.
        held = run(10.30, {})
        self.assertEqual(held[15], (230,140))
        self.assertTrue(self.fusion.last_metadata[15]['imu_held'])
        # Repeated old packets cannot extend the hold or introduce a downward short extension.
        self.assertEqual(run(10.36, samples)[15], (230,140))
        self.assertTrue(self.fusion.last_metadata[15]['imu_gap_prediction'])
        self.assertEqual(run(10.59, samples)[15], (230,140))
        self.assertEqual(run(10.61, samples)[15], self.points[15])
        self.assertEqual(self.fusion.last_metadata[15]['source'], 'uncertain')
        self.assertIn('expired', self.fusion.last_metadata[15]['decision'])
        self.assertEqual(run(11.2, {}, reliable=())[15], self.points[15])
        self.assertIn('elbow anchor', self.fusion.last_metadata[15]['decision'])

    def test_occluded_imu_preserves_vertical_and_constrains_horizontal(self):
        raw=list(self.points);raw[15]=(220,170)
        self.landmarks[15].visibility=.1
        self.fusion.axis_history.clear()
        imu={'left_forearm':[{'clock_ready':True,'host_aligned_time':stamp,'quaternion':(0.,0.,0.,1.)} for stamp in (10.02,10.06,10.10)]}
        result=self.fusion.fuse(raw,self.landmarks,None,imu,10.12,(640,480),
                                unstable_joints=(15,),occluded_wrists=(15,),reliable_joints=(13,),raw_points=raw)
        self.assertEqual(result[15],(220,140))
        self.assertEqual(self.fusion.last_metadata[15]['source'],'imu')
        self.assertEqual(self.fusion.last_metadata[15]['vertical_source'],'imu')
        json.dumps(self.fusion.last_metadata)  # Live CSV must accept fusion diagnostics directly.

    def test_occluded_downward_imu_wins_over_raw_wrist_above_elbow(self):
        from fusion import constrain_occluded_horizontal
        torso=np.asarray(self.points,float)
        origin=np.array([190.,140.])
        tip=np.array([160.,170.])  # IMU down/outside, camera wrist remains up/inside.
        result=constrain_occluded_horizontal(torso,origin,tip,50.,220.)
        self.assertIsNotNone(result)
        self.assertEqual(result[1],170.)
        self.assertGreater(result[0],190.)
        self.assertLessEqual(np.linalg.norm(result-origin),50.)
        bounded=constrain_occluded_horizontal(torso,origin,np.array([160.,500.]),50.,220.)
        self.assertIsNotNone(bounded)
        self.assertLessEqual(np.linalg.norm(bounded-origin),50.00001)
        self.assertGreater(bounded[1],origin[1])
        above=constrain_occluded_horizontal(torso,np.array([220.,120.]),np.array([220.,40.]),80.,220.)
        self.assertIsNotNone(above)
        self.assertLess(above[1],120.)
        self.assertGreater(above[1],40.)

    def test_visible_arms_keep_validator_points_even_with_jump_flags(self):
        for name, elbow, wrist in [('left_forearm',13,15),('right_forearm',14,16)]:
            with self.subTest(limb=name):
                imu={name:self.stable_samples()}
                with patch('fusion.wait_for_imu_samples') as wait:
                    output=self.fusion.fuse(self.points,self.landmarks,self.world,imu,10.12,(640,480),
                                            unstable_joints=(elbow,wrist),occluded_wrists=(wrist,),
                                            reliable_joints=(),wait_for_imu=True)
                self.assertEqual(output,self.points)
                self.assertEqual(self.fusion.last_metadata[wrist]['decision'],'visible arm: IMU override disabled')
                self.assertEqual(self.fusion.last_metadata[elbow]['source'],'camera')
                wait.assert_not_called()

    def test_low_presence_arm_can_still_use_imu(self):
        self.landmarks[15].presence=.1
        output=self.fusion.fuse(self.points,self.landmarks,self.world,
                                {'left_forearm':self.stable_samples()},10.12,(640,480),unstable_joints=(15,))
        self.assertEqual(output[15],(230,140))
        self.assertEqual(self.fusion.last_metadata[15]['source'],'imu')

    def test_live_guide_cannot_capture_independent_down_reference(self):
        import fusion
        with patch.object(fusion,'_default_engine',self.fusion), patch.object(self.fusion.guide,'update') as update:
            self.fusion.shared_hold_time=None
            fusion.update_fusion_calibration(self.landmarks,None,{},10.,10.,self.points)
            update.assert_not_called()
            self.fusion.shared_hold_time=9.
            fusion.update_fusion_calibration(self.landmarks,None,{},10.,10.,self.points)
            update.assert_called_once()

    def standing_hold(self):
        points=np.array(self.points,dtype=float)
        points[13],points[15]=[200,140],[200,180]
        points[14],points[16]=[260,140],[260,180]
        # Identity sensor orientation, sensor axis maps straight down.
        packets=[{'clock_ready':True,'host_aligned_time':10.+n*.01,
                  'quaternion':(1.,0.,0.,0.)} for n in range(11)]
        return dict(pose_time=10.1,started=8.,points=points,landmarks=self.landmarks,
                    imu_samples={'left_forearm':packets,'right_forearm':packets},
                    pairs={name:(np.array([1.,0.,0.,0.]),np.array([0.,1.,0.]))
                           for name in ('left_forearm','right_forearm')})

    def test_shared_down_hold_validates_fit_and_seeds_failed_limb(self):
        self.fusion.verified_fits.clear()
        fit=dict(self.fit,axis_sensor=[0.,1.,0.])
        self.fusion.guide.limbs['left_forearm'].fit=fit
        self.fusion.accept_standing_hold(self.standing_hold())
        self.assertTrue(self.fusion.alignment_ready('left_forearm'))
        self.assertFalse(self.fusion.alignment_ready('right_forearm'))
        guide=self.fusion.guide.limbs['right_forearm']
        self.assertFalse(guide.saved)
        self.assertEqual(len(guide.pairs),1)
        self.assertTrue(guide.projected_fit)
        self.assertAlmostEqual(self.fusion.alignment_checks['right_forearm']['error_deg'],90.)
        status=self.fusion.calibration_status()
        self.assertTrue(status['left_forearm']['ready'])
        self.assertFalse(status['right_forearm']['ready'])
        # A subsequently saved side-on fit must still agree with this same down reference.
        guide.fit=fit;guide.saved=True
        self.assertTrue(self.fusion.alignment_ready('right_forearm'))

    def test_shared_check_failure_returns_saved_fit_to_side_pose_retry(self):
        self.fusion.verified_fits.clear()
        self.fusion.accept_standing_hold(self.standing_hold())
        name='left_forearm';guide=self.fusion.guide.limbs[name]
        reference=self.fusion.shared_pairs[name]
        guide.saved=True;guide.fit=self.fit
        self.assertFalse(self.fusion.alignment_ready(name))
        self.assertFalse(guide.saved)
        self.assertIsNone(guide.fit)
        self.assertIs(guide.pairs[0],reference)
        self.assertIn('retry side pose 2',guide.status)
        self.assertIsNotNone(self.fusion._check_proposed_fit(name,self.fit))

    def test_unverified_saved_alignment_cannot_override_occluded_arm(self):
        self.fusion.verified_fits.clear();self.landmarks[15].visibility=.1
        output=self.fusion.fuse(self.points,self.landmarks,self.world,
                               {'left_forearm':self.stable_samples()},10.12,(640,480),unstable_joints=(15,))
        self.assertEqual(output,self.points)
        self.assertIn('unverified',self.fusion.last_metadata[15]['decision'])

    def test_missing_shared_rotation_data_does_not_verify_saved_fit(self):
        self.fusion.verified_fits.clear();hold=self.standing_hold();hold['imu_samples']={};hold['pairs']={}
        self.fusion.accept_standing_hold(hold)
        self.assertFalse(self.fusion.alignment_ready('left_forearm'))
        self.assertIn('unavailable',self.fusion.calibration_status()['left_forearm']['status'])

    def axis_packets(self,angles):
        return [dict(clock_ready=True,host_aligned_time=20+i*.04,
                     quaternion=(np.cos(np.radians(angle)/2),0.,0.,np.sin(np.radians(angle)/2)))
                for i,angle in enumerate(angles)]

    def test_axis_window_distinguishes_smooth_sweep_from_jitter(self):
        self.assertEqual(axis_window(self.fit,self.axis_packets([0,0,0,0]),20.13)['mode'],'stable')
        self.assertEqual(axis_window(self.fit,self.axis_packets([0,10,20,30]),20.13)['mode'],'moving')
        self.assertEqual(axis_window(self.fit,self.axis_packets([0,20,-20,20]),20.13)['mode'],'unstable')
        twist=[dict(clock_ready=True,host_aligned_time=20+i*.04,
                    quaternion=(np.cos(np.radians(i*30)/2),np.sin(np.radians(i*30)/2),0.,0.)) for i in range(4)]
        self.assertEqual(axis_window(self.fit,twist,20.13)['mode'],'stable')
        self.assertEqual(axis_window(self.fit,[twist[0]]*8,20.13)['mode'],'insufficient')

    def test_csv_json_preserves_numpy_diagnostic_types(self):
        from wireframe_csv import numpy_json_value
        payload=dict(flag=np.bool_(True),count=np.int64(3),value=np.float32(.5),point=np.array([1,2]))
        restored=json.loads(json.dumps(payload,default=numpy_json_value))
        self.assertIs(restored['flag'],True)
        self.assertEqual(restored['count'],3)
        self.assertEqual(restored['point'],[1,2])
        with self.assertRaises(TypeError):
            json.dumps(object(),default=numpy_json_value)

    def test_moving_orientation_has_shorter_gap_limit(self):
        self.landmarks[15].visibility=.1
        self.fusion.axis_history.clear()
        def run(stamp,packets):
            return self.fusion.fuse(self.points,self.landmarks,None,{'left_forearm':packets},
                                    stamp,(640,480),unstable_joints=(15,),occluded_wrists=(15,),reliable_joints=(13,))
        run(20.13,self.axis_packets([0,10,20,30]))
        self.assertEqual(self.fusion.last_metadata[15]['imu_last_accepted_axis_mode'],'moving')
        run(20.30,[])
        self.assertEqual(self.fusion.last_metadata[15]['source'],'imu')
        self.assertEqual(self.fusion.last_metadata[15]['imu_prediction_horizon_s'],.2)
        self.assertTrue(self.fusion.last_metadata[15]['imu_orientation_uncertain'])
        run(20.33,[])
        self.assertEqual(self.fusion.last_metadata[15]['source'],'uncertain')
        self.assertIn('expired',self.fusion.last_metadata[15]['decision'])

    def test_short_fresh_batch_refreshes_only_consistent_history(self):
        self.landmarks[15].visibility=.1
        self.fusion.axis_history.clear()
        def packets(times,angle=0.):
            q=(np.cos(np.radians(angle)/2),0.,0.,np.sin(np.radians(angle)/2))
            return [dict(clock_ready=True,host_aligned_time=t,quaternion=q) for t in times]
        def run(t,batch):
            return self.fusion.fuse(self.points,self.landmarks,None,{'left_forearm':batch},t,(640,480),
                                    unstable_joints=(15,),occluded_wrists=(15,),reliable_joints=(13,))
        first=run(10.12,packets([10.02,10.06,10.10]))
        refreshed=run(10.34,packets([10.24,10.25,10.26,10.27,10.28],4.))
        self.assertTrue(self.fusion.last_metadata[15]['axis_stability']['short_batch_accepted'])
        self.assertEqual(self.fusion.last_metadata[15]['source'],'imu')
        moved=list(self.points);self.points=moved;self.points[13]=(190,130)
        held=run(12.,[])
        self.assertEqual(held[13],self.points[13])
        self.assertEqual(held[15],self.points[15])
        self.assertEqual(self.fusion.last_metadata[15]['source'],'uncertain')
        # A large isolated direction change cannot refresh a short-batch hold.
        run(12.12,packets([12.02,12.06,12.10]))
        run(12.34,packets([12.24,12.25,12.26,12.27,12.28],90.))
        self.assertEqual(self.fusion.last_metadata[15]['source'],'imu')
        self.assertNotIn('short_batch_accepted',self.fusion.last_metadata[15]['axis_stability'])
        self.landmarks[15].visibility=.99
        self.landmarks[13].visibility=.99
        self.assertEqual(run(12.4,[]),self.points)

    def test_unstable_axis_cannot_start_an_occluded_override(self):
        self.landmarks[15].visibility=.1
        self.fusion.axis_history.clear()
        output=self.fusion.fuse(self.points,self.landmarks,None,{'left_forearm':self.axis_packets([0,20,-20,20])},
                                20.13,(640,480),unstable_joints=(15,),occluded_wrists=(15,),reliable_joints=(13,))
        self.assertEqual(output[15],self.points[15])
        self.assertNotEqual(self.fusion.last_metadata[15]['source'],'imu')
        self.assertEqual(self.fusion.last_metadata[15]['axis_stability']['mode'],'unstable')

    def test_persistent_visible_disagreement_does_not_block_alignment(self):
        raw=np.array(self.points,dtype=float)
        evidence=dict(direction=np.array([1.,0.,0.]))
        for i in range(10):
            self.fusion._check_visible_axis('left_forearm',raw,13,15,evidence,20+i*.1,set())
        self.assertTrue(self.fusion.alignment_ready('left_forearm'))
        self.assertTrue(self.fusion.calibration_status()['left_forearm']['ready'])
        self.assertGreater(self.fusion.last_metadata[15]['axis_camera_error_deg'],45)
        self.assertNotIn('drift_suspected',self.fusion.last_metadata[15])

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
        self.landmarks[15].visibility = .1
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
        limb = "left_forearm"
        name = sensors.DEVICE_BY_LIMB[limb]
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
