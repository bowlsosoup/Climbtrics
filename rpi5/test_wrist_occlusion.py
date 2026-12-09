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

if __name__=='__main__':unittest.main()
