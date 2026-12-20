"""Occluded wrist camera rejection and recovery, independent of torso filtering."""
import unittest
from types import SimpleNamespace
import numpy as np
from pose_motion import JumpCheck
from wireframe_validation import WireframeValidator
from wireframe_calibration import inside_torso

class WristOcclusionTests(unittest.TestCase):
    def fixture(self):
        v = WireframeValidator(); v.shoulder_width = 60
        v.proportions = {'left_forearm': .4, 'right_forearm': .4}
        points = np.zeros((33,2)); points[11],points[12],points[23],points[24] = [80,60],[140,60],[80,160],[140,160]
        points[13],points[15],points[14],points[16] = [100,100],[105,108],[140,100],[140,140]
        v.wireframes.last_good = points.copy()
        lm = [SimpleNamespace(visibility=.99, presence=.99) for _ in range(33)]
        rejected = np.zeros(33,dtype=bool)
        return v,points,lm,rejected

    def test_occluded_wrist_never_builds_short_extension(self):
        v,points,lm,rejected=self.fixture(); lm[15].visibility=.1
        v._update_wrist_occlusion(lm,points,rejected)
        checks={i:JumpCheck('still','long',60,60,False,False,prediction_limit=60) for i in range(33)}
        result=v._filter_forearms(points,points.copy(),rejected,checks,10.)
        self.assertIn(15,v.occluded_wrists)
        self.assertFalse(result[15].accepted)
        self.assertIsNone(result[15].corrected_wrist)
        self.assertIsNone(checks[15].comparison_position)

    def test_four_reliable_returns_required_and_flicker_resets_count(self):
        v,points,lm,rejected=self.fixture();lm[15].visibility=.1
        v._update_wrist_occlusion(lm,points,rejected)
        lm[15].visibility=.99
        for _ in range(3): v._update_wrist_occlusion(lm,points,rejected)
        self.assertIn(15,v.occluded_wrists)
        lm[15].visibility=.5;v._update_wrist_occlusion(lm,points,rejected)
        lm[15].visibility=.99
        for _ in range(3):v._update_wrist_occlusion(lm,points,rejected)
        self.assertIn(15,v.occluded_wrists)
        v._update_wrist_occlusion(lm,points,rejected)
        self.assertNotIn(15,v.occluded_wrists)

    def test_recovery_does_not_get_stuck_on_old_wrist_jump_rejection(self):
        v,points,lm,rejected=self.fixture();lm[15].visibility=.1
        v._update_wrist_occlusion(lm,points,rejected)
        lm[15].visibility=.99;rejected[15]=True
        for _ in range(4):returned=v._update_wrist_occlusion(lm,points,rejected)
        self.assertEqual(returned,{15})
        self.assertNotIn(15,v.occluded_wrists)

    def test_elbow_recovery_does_not_require_valid_occluded_wrist_at_30fps(self):
        v,points,lm,rejected=self.fixture()
        v.proportions.update(shoulder_width=.6,left_upper_arm=.4,right_upper_arm=.4)
        v.occluded_wrists={15};rejected[13]=True;points[15]=points[13]
        checks={i:JumpCheck('still','long',60,60,False,False) for i in range(33)}
        recovered=set()
        for n in range(5):
            recovered.update(v._reacquire_occluded_elbows(points,rejected,checks,10+n/30))
        self.assertIn(13,recovered)
        self.assertFalse(rejected[13])
        self.assertTrue(checks[13].camera_reacquired)

    def test_consistent_elbow_can_escape_wrong_recent_anchor_without_wrist_recovery(self):
        v,points,lm,rejected=self.fixture()
        v.proportions.update(shoulder_width=.6,left_upper_arm=.4,right_upper_arm=.4)
        v.wireframes.last_good[13]=[180,100]
        v._joint_good_times[13]=10.
        v.occluded_wrists={15};points[15]=points[13]
        checks={i:JumpCheck('still','long',60,60,False,False) for i in range(33)}
        recovered=set()
        for n in range(5):
            recovered.update(v._reacquire_occluded_elbows(points,rejected,checks,10+n/30))
        self.assertIn(13,recovered)
        self.assertTrue(checks[13].camera_reacquired)

    def test_head_occlusion_extends_upward_without_widening_sides(self):
        v,points,lm,rejected=self.fixture()
        self.assertTrue(inside_torso(points,np.array([110.,35.])))  # 25px above shoulder, 100px torso.
        self.assertFalse(inside_torso(points,np.array([150.,35.]))) # Outside lateral bound.
        self.assertFalse(inside_torso(points,np.array([110.,20.]))) # Beyond 35% extension.

    def test_reset_clears_occlusion_state(self):
        v,points,lm,rejected=self.fixture();lm[15].visibility=.1
        v._update_wrist_occlusion(lm,points,rejected)
        v._reset_tracking()
        self.assertEqual(v.occluded_wrists,set())

class TorsoRecoveryTests(unittest.TestCase):
    def fixture(self):
        from wireframe_calibration import BODY_SEGMENTS,torso_geometry
        v=WireframeValidator();p=np.zeros((33,2))
        for i,point in {11:(200,100),12:(280,100),23:(210,220),24:(270,220),
                        13:(180,160),14:(300,160),15:(170,210),16:(310,210),
                        25:(210,300),26:(270,300),27:(210,380),28:(270,380),
                        29:(205,390),30:(265,390),31:(225,395),32:(285,395)}.items():p[i]=point
        span=torso_geometry(p)[2]
        v.proportions={name:np.linalg.norm(p[b]-p[a])/span for name,(a,b) in BODY_SEGMENTS.items()}
        v.shoulder_width=80.
        v.wireframes.raw=p.copy();v._seed(p,1.,1.)
        return v,p

    def landmarks(self,p,hidden=()):
        lm=[SimpleNamespace(x=float(x/640),y=float(y/480),visibility=.99,presence=.99) for x,y in p]
        for i in hidden:lm[i].visibility=.1
        return lm

    def test_manual_refind_accepts_first_fresh_plausible_pose(self):
        v, p = self.fixture()
        v.begin_refind()
        self.assertFalse(v.update((), 2., 2., 640, 480))
        self.assertIsNone(v.detected_points)
        pose = self.landmarks(p + [30, 0])
        self.assertFalse(v.update(pose, 2.05, 2.50, 640, 480))
        self.assertTrue(v.refinding)
        self.assertIsNone(v.approved_points)
        self.assertTrue(v.update(pose, 2.55, 2.55, 640, 480))
        self.assertEqual(v.approved_points[11], (230, 100))
        self.assertFalse(v.refinding)

    def test_recovery_accepts_different_proportions_before_red_dot_timeout(self):
        v, p = self.fixture()
        startup = v.proportions.copy()
        hold = v.shared_standing_hold = {"pose_time": 1.}
        imu = v.arm_imu = SimpleNamespace(stage="ready", guiding=False, repetitions=3)
        v.update((), 2., 2., 640, 480)
        self.assertFalse(v.red_dot_reset_due(2., True))
        self.assertFalse(v.red_dot_reset_due(3.99, True))
        p[25, 1] -= 30
        p[15] = (175, 110)  # The climber can already have an arm raised.
        self.assertTrue(v.update(self.landmarks(p), 3.99, 3.99, 640, 480))
        self.assertEqual(v.approved_points[15], (175, 110))
        self.assertFalse(v.calibrating)
        self.assertEqual(v.proportions, startup)
        self.assertIs(v.arm_imu, imu)
        self.assertIs(v.shared_standing_hold, hold)

    def test_continuous_red_dot_requests_one_arms_down_restart(self):
        v, _ = self.fixture()
        v.begin_refind()
        self.assertFalse(v.red_dot_reset_due(2., True))
        self.assertFalse(v.red_dot_reset_due(3., False))
        self.assertFalse(v.red_dot_reset_due(4., True))
        self.assertFalse(v.red_dot_reset_due(5.99, True))
        self.assertTrue(v.red_dot_reset_due(6., True))
        self.assertFalse(v.red_dot_reset_due(6.1, True))
        v.restart_calibration(None)
        self.assertTrue(v.calibrating)
        self.assertIsNone(v.last_good_center)

    def test_recovery_rejects_off_center_and_implausible_poses(self):
        v, p = self.fixture()
        self.assertFalse(v.update((), 1.1, 1.1, 640, 480))
        invalid = [p + [-200, 0]]
        for index, point in ((11, (200, 230)), (13, (100, 160)), (16, (450, 210)),
                             (25, (210, 355)), (28, (270, 440))):
            malformed = p.copy()
            malformed[index] = point
            invalid.append(malformed)
        for i, points in enumerate(invalid):
            stamp = 2 + i * .05
            self.assertFalse(v.update(self.landmarks(points), stamp, stamp, 640, 480))
            self.assertTrue(v.recovering)

    def test_recovery_selects_most_centered_plausible_candidate(self):
        v, p = self.fixture()
        v.begin_refind()
        centered = p + [80, 80]
        overlong = centered.copy()
        overlong[15, 0] -= 110
        candidates = [self.landmarks(overlong), self.landmarks(p), self.landmarks(centered)]
        self.assertEqual(v.select_pose(candidates, 640, 480), 2)

    def test_hip_collapse_is_rejected_but_coherent_profile_is_allowed(self):
        v,p=self.fixture();collapsed=p.copy();collapsed[24]=collapsed[23]+[2,0]
        self.assertIn('collapse',v._torso_inconsistency(collapsed))
        profile=p.copy()
        for a,b in [(11,12),(23,24)]:
            center=(p[a]+p[b])/2
            profile[a]=center+(p[a]-center)*.25
            profile[b]=center+(p[b]-center)*.25
        self.assertEqual(v._torso_inconsistency(profile),'')
        self.assertIsNotNone(v._recovery_torso(profile,2.)[0])
        for t in [1.05,1.10,1.15,1.20]:v.update(self.landmarks(collapsed),t,t,640,480)
        self.assertIn(24,v.jump_joints)
        used=np.asarray(v.approved_points)
        self.assertGreater(np.linalg.norm(used[24]-used[23]),30.)

    def test_turn_grace_needs_camera_motion_and_does_not_need_imu(self):
        v,p=self.fixture()
        active=False
        for t,width in [(1.05,50),(1.10,35),(1.15,20)]:
            turn=p.copy();turn[23,0]=240-width/2;turn[24,0]=240+width/2
            active=v._observe_torso_turn(turn,t,{})
        self.assertTrue(active)
        self.assertFalse(v._turn_imu_support)
        self.assertIn('collapse',v._torso_inconsistency(turn))
        for i in range(1,35):
            active=v._observe_torso_turn(turn,1.15+i*.05,{})
        self.assertFalse(active)  # Constant collapsed geometry cannot renew turn grace.

    def test_acceleration_alone_cannot_disable_collapse_detection(self):
        v,p=self.fixture()
        for t in [1.05,1.10,1.15,1.20]:
            packets={name:[dict(clock_ready=True,host_aligned_time=t-.04+j*.01,
                               accel=(j*.5,0.,9.81)) for j in range(5)]
                     for name in ('left_forearm','right_forearm')}
            self.assertFalse(v._observe_torso_turn(p,t,packets))
        self.assertTrue(v._turn_imu_support)

    def test_turn_rejection_does_not_lose_person_with_pending_limbs(self):
        v,p=self.fixture()
        for t in [1.02,1.06,1.10,1.14,1.18]:v.update(self.landmarks(p),t,t,640,480)
        v._pending_limbs=set((13,14,15,16,25,26,27,28,29,30,31,32))
        for t,width in [(1.22,50),(1.26,35),(1.30,20)]:
            turn=p.copy();turn[23,0]=240-width/2;turn[24,0]=240+width/2
            result=v.update(self.landmarks(turn,(13,14,15,16,25,26,27,28,29,30,31,32)),t,t,640,480)
        self.assertTrue(result)
        self.assertFalse(v._lost)
        self.assertIn(24,v.jump_joints)
        self.assertGreater(np.linalg.norm(np.asarray(v.approved_points)[24]-np.asarray(v.approved_points)[23]),30.)

    def test_pending_wrist_follows_camera_instead_of_old_prediction(self):
        v,p=self.fixture()
        v._pending_limbs={15}
        previous=None
        for t,x in [(1.05,170),(1.10,174),(1.15,178),(1.20,182)]:
            moved=p.copy();moved[15,0]=x
            self.assertTrue(v.update(self.landmarks(moved,(15,)),t,t,640,480))
            self.assertEqual(v.approved_points[15],(x,210))
            self.assertIn(15,v.jump_joints)  # Still excluded from trusted measurement history.
            previous=v.approved_points[15]
        self.assertFalse(v._measured_history[15])

    def test_conflicting_torso_side_labels_cannot_reseed_tracking(self):
        v,p=self.fixture();v._lose_pose();p[[23,24]]=p[[24,23]]
        for t in [2.,2.05,2.10,2.15,2.20]:result=v.update(self.landmarks(p),t,t,640,480)
        self.assertFalse(result)
        self.assertTrue(v._lost)

if __name__=='__main__':unittest.main()
