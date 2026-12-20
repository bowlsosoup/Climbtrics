"""Filter a camera pose into a smooth wireframe using synchronized arm IMUs."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from pose_layout import BODY_INDICES, TORSO
from pose_motion import JumpCheck
from wireframe_calibration import (
    ARMS, LEGS, BODY_SEGMENTS, MAX_SAMPLE_GAP_S, MIN_SHARED_ARM_VISIBILITY,
    StandingCalibration, torso_geometry, upright, inside_torso,
)

HISTORY_WINDOW_S = 0.10
LIMB_REACQUIRE_DELAY_S = 0.30
RECOVERY_FRAMES = 4
RECOVERY_MIN_SPAN_S = 0.12
RECOVERY_MAX_GAP_S = 0.15
RECOVERY_SHAPE_TOLERANCE = 0.30
RECOVERY_TORSO_TOLERANCE = 0.30
RECOVERY_CENTER_MARGIN = 0.30  # fraction of each frame dimension from center
RECOVERY_JOINTS = sorted({joint for limb in ARMS + LEGS for joint in limb})
PREDICTION_HORIZON_S = 0.20
TORSO_RATIO_TOLERANCE = 0.15
MOVING_SPEED_PX_S = 100
STILL_WIDTH_FRACTION = 1.0
MOVING_WIDTH_FRACTION = 3 / 5
ARM_TURN_GRACE_S = 1.0
HIP_ORDER_MARGIN_FRACTION = 0.04
HIP_ORDER_MAX_GAP_S = 0.50
SHORT_FOREARM_FRACTION = 0.5
LONG_FOREARM_FRACTION = 1.5
FOREARM_HISTORY_S = 4.0
MAX_SEGMENT_LENGTH_RATIO = 1.5
MAX_FOOT_LENGTH_RATIO = 3.0
BODY_ROWS = list(BODY_INDICES)
# Require several real camera velocities before protecting an arm trajectory.
ARM_DIRECTION_SAMPLES = 3
ARM_DIRECTION_MEMORY_S = 0.30
ARM_DIRECTION_CONFIRM_SAMPLES = 2
IMU_DIRECTION_MEMORY_S = 0.35


@dataclass
class Wireframes:
    raw: np.ndarray | None = None
    average: np.ndarray | None = None
    last_good: np.ndarray | None = None
    prediction: np.ndarray | None = None
    smooth: np.ndarray | None = None


@dataclass
class ForearmLengthCheck:
    length: float
    average_length: float
    previous_length: float
    jump: bool
    corrected_wrist: np.ndarray | None
    reason: str
    accepted: bool = False


@dataclass
class PoseFrame:
    number: int
    window_start_number: int
    time: float
    status: str
    points: np.ndarray | None
    joint_labels: tuple[str, ...]
    forearm_checks: dict[int, ForearmLengthCheck] = field(default_factory=dict)


class WireframeValidator:
    def __init__(self, *, log_frame=None, arm_imu=None):
        self.log_frame = log_frame
        self.arm_imu = arm_imu
        self.imu_modes = {}
        self.proportions = None
        self.shared_standing_hold = None
        self.shoulder_width = None
        self.last_good_time = None
        self.last_good_center = None
        self.detected_points = None
        self.approved_points = None
        self.jump_joints = ()
        self.wireframes = Wireframes()
        self._calibration = StandingCalibration()
        self._frame_number = 0
        self._last_pose_time = None
        self._red_since = None
        self._refinding = False
        self._lost = False
        self.recovery_status = ""
        self._smooth_history = deque(maxlen=2)
        self._measured_history = {index: deque(maxlen=4) for index in BODY_INDICES}
        self._good_history = deque()
        self._frame_times = deque()
        self._joint_good_times = np.full(33, -np.inf)
        self._previous_shorts = {}
        self._forearm_lengths = {wrist: deque() for _, _, wrist in ARMS}
        self._arm_velocities = {wrist: deque(maxlen=ARM_DIRECTION_SAMPLES) for arm in ARMS for wrist in arm[1:]}
        self._protected_arms = {}
        self._direction_evidence = {}
        self._recovery_candidates = {}
        self._pending_limbs = set()
        self._turn_observations = deque(maxlen=20)
        self._torso_turn_until = float("-inf")
        self._torso_turn_cooldown = float("-inf")
        self._turn_imu_support = False
        self._hip_order = 0
        self._hip_order_time = None
        self._arm_turn_until = float("-inf")
        self.occluded_wrists = set()
        self._wrist_recovery = {}
        self._wrist_occlusion_time = None

    @property
    def calibrating(self):
        return self.proportions is None

    @property
    def recovering(self):
        return self._lost and not self.calibrating and not (self.arm_imu and self.arm_imu.guiding)

    @property
    def refinding(self):
        return self._refinding and self.recovering

    def red_dot_reset_due(self, frame_time, visible):
        """Request an arms-down restart once per continuous red dot."""
        if not visible or not self.recovering:
            self._red_since = None
        elif self._red_since is None:
            self._red_since = frame_time
        elif frame_time - self._red_since >= 2.0:
            self._red_since = float("inf")
            return True
        return False

    def begin_refind(self):
        if not self.calibrating and not (self.arm_imu and self.arm_imu.guiding):
            self._lose_pose()
            self._refinding = True
            self._last_pose_time = None

    @staticmethod
    def _recovery_score(landmarks, raw, width, height):
        """Return distance from center for a geometrically plausible camera pose."""
        if raw is None or any(
            min(getattr(landmarks[i], "visibility", 0) or 0,
                getattr(landmarks[i], "presence", 1) or 0) < MIN_SHARED_ARM_VISIBILITY
            for i in RECOVERY_JOINTS
        ):
            return float("inf")

        shoulders, hips, span, widths = torso_geometry(raw)
        if (span <= 8 or min(widths) <= 3 or np.any(raw[[11, 12], 1] >= raw[[23, 24], 1])
                or WireframeValidator._torso_sides_conflict(raw, widths[0])):
            return float("inf")
        frame_size = np.array([width, height])
        offset = (shoulders + hips) / (2 * frame_size) - .5
        if np.any(np.abs(offset) > RECOVERY_CENTER_MARGIN):
            return float("inf")

        for limbs, limit in ((ARMS, widths[0]), (LEGS, span)):
            for root, middle, tip in limbs:
                lengths = np.linalg.norm(np.diff(raw[[root, middle, tip]], axis=0), axis=1)
                if np.any((lengths <= 0) | (lengths > limit)):
                    return float("inf")
        return float(np.linalg.norm(offset))

    def select_pose(self, poses, width, height):
        """Prefer the most centered plausible pose during recovery."""
        if not poses:
            return None
        if self.recovering and len(poses) > 1:
            return min(range(len(poses)), key=lambda i: self._recovery_score(
                poses[i], self._camera_points(poses[i], width, height), width, height))
        if len(poses) > 1 and self.last_good_center is not None:
            return min(range(len(poses)), key=lambda i: np.linalg.norm(
                np.mean([(poses[i][j].x * width, poses[i][j].y * height) for j in TORSO], axis=0)
                - self.last_good_center))
        return 0

    def last_good_age(self, frame_time):
        if self.last_good_time is None:
            return None
        return max(0.0, frame_time - self.last_good_time)

    def restart_calibration(self, arm_imu):
        self.arm_imu = arm_imu
        self.proportions = None
        self.shared_standing_hold = None
        self.shoulder_width = None
        self._calibration = StandingCalibration()
        self.reset_tracking()

    def reset_tracking(self):
        """Forget the current pose while keeping calibration."""
        self._reset_tracking()
        self._last_pose_time = None
        self.wireframes.raw = None
        self.detected_points = None

    def _reset_tracking(self):
        self.recovery_status = ""
        self.last_good_time = None
        self.last_good_center = None
        self.approved_points = None
        self.jump_joints = ()
        self.imu_modes = {}
        self._red_since = None
        self._refinding = False
        self._lost = False
        self._smooth_history.clear()
        for history in self._measured_history.values():
            history.clear()
        self._good_history.clear()
        self._joint_good_times.fill(-np.inf)
        self._previous_shorts.clear()
        self._recovery_candidates.clear()
        self._pending_limbs.clear()
        self._turn_observations = deque(maxlen=20)
        self._torso_turn_until = float("-inf")
        self._torso_turn_cooldown = float("-inf")
        self._turn_imu_support = False
        self._hip_order = 0
        self._hip_order_time = None
        self._arm_turn_until = float("-inf")
        self.occluded_wrists = set()
        self._wrist_recovery = {}
        self._wrist_occlusion_time = None
        for history in self._arm_velocities.values():
            history.clear()
        self._protected_arms.clear()
        self._direction_evidence.clear()
        for lengths in self._forearm_lengths.values():
            lengths.clear()
        self.wireframes = Wireframes(raw=self.wireframes.raw)

    def update(self, landmarks, pose_time, frame_time, width, height, *, imu_samples=None, emg_rms=None, emg_scales=None, pause_sweeps=False):
        raw = self._camera_points(landmarks, width, height)
        self.wireframes.raw = raw
        self.detected_points = self._pixels(raw) if raw is not None else None
        imu_samples = imu_samples or {}
        stage = self.arm_imu.stage if self.arm_imu is not None else ""
        self._log_context = dict(pose_time=pose_time if landmarks else None, imu_samples=imu_samples,
                                 imu_stage=stage, imu_repetitions=self.arm_imu.repetitions if self.arm_imu else None,
                                 emg_rms=emg_rms, emg_scales=emg_scales, image_size=(width, height))
        self._average(frame_time)
        if self.calibrating:
            calibration = self._calibration.observe(
                raw, pose_time, frame_time, width, height,
                self.arm_imu, imu_samples, landmarks=landmarks,
            )
            if calibration is None:
                return self._hide(frame_time, "bad" if landmarks else "null")
            self.proportions, self.shoulder_width = calibration
            self.shared_standing_hold = self._calibration.accepted_hold
            if self.shared_standing_hold is not None:
                self.shared_standing_hold['landmarks']=tuple(landmarks)
            if self.arm_imu is not None and self.arm_imu.guiding:
                return self._hide(frame_time, "bad")
            return self._seed(raw, pose_time, frame_time)

        if self.arm_imu is not None and self.arm_imu.guiding:
            if not pause_sweeps and raw is not None and upright(raw):
                self.arm_imu.observe_sweeps(raw, pose_time, imu_samples, self.shoulder_width, landmarks=landmarks)
                if self.arm_imu.ready:
                    return self._seed(raw, pose_time, frame_time)
            return self._hide(frame_time, "bad" if landmarks else "null")

        # The accelerator may return the same inference on consecutive camera frames.
        if landmarks and pose_time == self._last_pose_time:
            return self.approved_points is not None
        if landmarks:
            self._last_pose_time = pose_time
        if self.recovering:
            return self._recover_person(landmarks, raw, pose_time, frame_time, width, height)

        if raw is None or not upright(raw):
            return self._hide(frame_time, "bad" if landmarks else "null")

        self._update_hip_order(raw, pose_time)
        turn_active=self._observe_torso_turn(raw,pose_time,imu_samples)
        torso_scale, _ = self._recovery_torso(raw, pose_time)
        torso_ready = False
        if torso_scale is not None:
            torso_ready = self._recovery_consistent("torso", raw, pose_time, TORSO, torso_scale)
        else:
            # Elbow-only recovery validates its shoulder/upper-arm geometry
            # independently; an occluded torso-width mismatch must not erase it.
            for key in list(self._recovery_candidates):
                if not key.startswith("occluded_elbow"):
                    self._recovery_candidates.pop(key, None)
        self.imu_modes = self.arm_imu.motion(imu_samples, pose_time, self.shoulder_width) if self.arm_imu else {}
        prediction, moving, velocity = self._predict(pose_time)
        self._bound_proportions(prediction)
        self.wireframes.prediction = prediction
        rejected, checks, distances = self._filter(raw, prediction, moving)
        collapse=self._torso_inconsistency(raw)
        if collapse or (turn_active and rejected[list(TORSO)].any()):
            self._recovery_candidates.pop('torso',None)
            torso_ready=False
            trusted=self.wireframes.last_good
            if trusted is not None:
                translation=np.median(raw[list(TORSO)]-trusted[list(TORSO)],axis=0)
                prediction[list(TORSO)]=trusted[list(TORSO)]+translation
            for index in TORSO:
                rejected[index]=True
                checks[index].prediction_rejected=True
                checks[index].rejection_reason=("turn grace: trusted torso preserved" if turn_active else collapse)
        wrist_returns = self._update_wrist_occlusion(landmarks, raw, rejected)
        for wrist in wrist_returns:
            rejected[wrist] = False
            checks[wrist].camera_reacquired = True
            checks[wrist].prediction_rejected = False
            checks[wrist].rejection_reason = ""
        forearms = self._filter_forearms(raw, prediction, rejected, checks, frame_time)
        self._reject_long_segments(raw, prediction, rejected, checks, forearms)
        recovered = self._reacquire_limbs(
            raw, rejected, checks, forearms, pose_time, torso_scale if torso_ready else None,
        )
        recovered.update(self._reacquire_occluded_elbows(raw, rejected, checks, pose_time))
        recovered.update(self._recover_pending_limbs(raw,landmarks,rejected,checks,pose_time,torso_ready))
        for index in self._pending_limbs:
            if index in forearms:
                forearms[index].accepted=False
                forearms[index].corrected_wrist=None
        for wrist in self.occluded_wrists:
            rejected[wrist] = True
            checks[wrist].prediction_rejected = True
            checks[wrist].rejection_reason = "occluded wrist: short extension disabled; awaiting IMU or reliable camera"
            if wrist in forearms:
                forearms[wrist].accepted = False
                forearms[wrist].corrected_wrist = None
        velocity[list(recovered)] = 0
        if np.count_nonzero(rejected) > len(BODY_INDICES) / 2 and not (turn_active or (torso_ready and not rejected[list(TORSO)].any())):
            self._record(frame_time, "bad", rejected, checks, distances, forearms)
            return self._lose_pose()

        smooth = raw.copy()
        for index in BODY_INDICES:
            if rejected[index]:
                # Rejection excludes measurements from history, but must not pin
                # a limb to an obsolete prediction. Follow the current camera
                # point for display; calibrated geometry bounds still apply below.
                smooth[index] = prediction[index] if index in TORSO else raw[index]
                checks[index].display_position = tuple(smooth[index])
                checks[index].trajectory_used = bool(moving[index])
            elif (not checks[index].camera_reacquired and not moving[index]
                  and np.all(np.isfinite(self.wireframes.average[index]))):
                smooth[index] = (raw[index] + self.wireframes.average[index]) / 2
                checks[index].display_position = tuple(smooth[index])
        for wrist, forearm in forearms.items():
            if forearm.accepted:
                smooth[wrist] = forearm.corrected_wrist

        for _, elbow, wrist in ARMS:
            if wrist in self.occluded_wrists and inside_torso(raw, raw[wrist]):
                side = "left" if wrist == 15 else "right"
                limit = MAX_SEGMENT_LENGTH_RATIO * self.proportions[f"{side}_forearm"] * self.shoulder_width / self.proportions["shoulder_width"]
                if np.linalg.norm(raw[wrist] - smooth[elbow]) <= limit:
                    # A plausible short point is display evidence, not a measured
                    # velocity, learned length, or last-good prediction anchor.
                    smooth[wrist] = raw[wrist]
                    checks[wrist].display_position = tuple(raw[wrist])
                    checks[wrist].rejection_reason = "occluded wrist: plausible raw display only; no extension"
        bounded = self._bound_proportions(smooth, checks)
        for index in bounded:
            rejected[index] = True
            checks[index].prediction_rejected = True
            if not checks[index].rejection_reason:
                checks[index].rejection_reason = "display constrained by calibrated proportions"
            checks[index].display_position = tuple(smooth[index])
            if index in forearms:
                forearms[index].accepted = False
        self._accept(smooth, rejected, forearms, pose_time)
        tracking_velocity = self._velocity()
        for index, check in checks.items():
            check.predicted_velocity = tuple(velocity[index])
            check.tracking_velocity = tuple(tracking_velocity[index])
        self._record(frame_time, "good", rejected, checks, distances, forearms)
        self._save_good(smooth, rejected, forearms, frame_time)
        return True

    def _recover_person(self, landmarks, raw, pose_time, frame_time, width, height):
        if (not 0 <= frame_time - pose_time <= MAX_SAMPLE_GAP_S
                or not np.isfinite(self._recovery_score(landmarks, raw, width, height))):
            self._record(frame_time, "bad" if landmarks else "null")
            return False

        self._reset_tracking()
        self.shoulder_width = float(np.linalg.norm(raw[11] - raw[12]))
        return self._seed(raw, pose_time, frame_time, recovered=True)

    @staticmethod
    def _camera_points(landmarks, width, height):
        if len(landmarks) != 33:
            return None
        points = np.zeros((33, 2))
        points[BODY_ROWS] = [(landmarks[i].x * width, landmarks[i].y * height) for i in BODY_ROWS]
        return points if np.all(np.isfinite(points)) else None

    @staticmethod
    def _pixels(points):
        return [tuple(map(int, point)) for point in points]

    def _seed(self, raw, pose_time, frame_time, *, recovered=False):
        rejected = np.zeros(33, dtype=bool)
        if recovered:
            rejected[list(self._pending_limbs)]=True
        smooth = raw.copy()
        if not recovered:
            for index in self._bound_proportions(smooth):
                rejected[index] = True
        self._last_pose_time = pose_time
        self._accept(smooth, rejected, {}, pose_time)
        checks = None
        if recovered:
            checks = {index: JumpCheck(
                "recovery", "camera reacquired", self.shoulder_width, self.shoulder_width,
                False, False, camera_reacquired=not rejected[index],
                prediction_rejected=bool(rejected[index]),
                rejection_reason="limb awaiting independent recovery" if rejected[index] else "",
                display_position=tuple(smooth[index]),
            ) for index in BODY_INDICES}
        self._record(frame_time, "good", rejected, checks)
        self._save_good(smooth, rejected, {}, frame_time)
        return True

    def _hide(self, frame_time, status):
        self._record(frame_time, status)
        return self._lose_pose()

    def _lose_pose(self):
        self._previous_shorts.clear()
        self._recovery_candidates.clear()
        for history in self._arm_velocities.values():
            history.clear()
        self._protected_arms.clear()
        self._direction_evidence.clear()
        self._lost = True
        self.recovery_status = "Move toward the center of the frame"
        for history in self._measured_history.values():
            history.clear()
        self.imu_modes = {}
        self.approved_points = None
        self.jump_joints = ()
        return False

    def _update_hip_order(self, raw, pose_time):
        """A horizontal hip-order reversal gives occluded arms a brief grace period."""
        if self._hip_order_time is not None and pose_time - self._hip_order_time > HIP_ORDER_MAX_GAP_S:
            self._hip_order = 0
        self._hip_order_time = pose_time
        difference = raw[23, 0] - raw[24, 0]
        # Keep the previous order while nearly side-on to avoid jitter retriggers.
        margin = max(1.0, HIP_ORDER_MARGIN_FRACTION * self.shoulder_width)
        if abs(difference) <= margin:
            return
        order = 1 if difference > 0 else -1
        if self._hip_order and order != self._hip_order:
            self._arm_turn_until = pose_time + ARM_TURN_GRACE_S
        self._hip_order = order

    def _observe_torso_turn(self,raw,pose_time,imu_samples):
        """Camera motion is required; bilateral acceleration only supports a turn."""
        shoulders,hips,span,widths=torso_geometry(raw)
        center=(shoulders+hips)/2
        history=self._turn_observations
        if history and not 0<pose_time-history[-1][0]<=.20:
            history.clear()
        while history and pose_time-history[0][0]>.6:
            history.popleft()
        # Compare sensor-frame acceleration changes; do not equate activity to yaw.
        supported=[]
        for limb in ('left_forearm','right_forearm'):
            packets={}
            for packet in imu_samples.get(limb,()):
                t=packet.get('host_aligned_time')
                a=np.asarray(packet.get('accel',()),float)
                if (packet.get('clock_ready') and t is not None and 0<=pose_time-t<=.30
                        and a.shape==(3,) and np.all(np.isfinite(a))):
                    packets[t]=a
            values=[packets[t] for t in sorted(packets)]
            supported.append(len(values)>=3 and max(np.linalg.norm(a-values[0]) for a in values)>.8)
        self._turn_imu_support=all(supported)
        history.append((pose_time,center.copy(),span,widths.copy(),
                        float(raw[12,0]-raw[11,0]),float(raw[24,0]-raw[23,0])))
        stable_location=(span>8 and len(history)>=3 and
                         all(np.linalg.norm(b[1]-a[1])<.35*self.shoulder_width for a,b in zip(history,list(history)[1:]))
                         and all(.8<=span/max(item[2],1.)<=1.25 for item in history))
        if not stable_location:
            return False
        if pose_time<=self._torso_turn_until:
            return True
        if pose_time<self._torso_turn_cooldown or pose_time-history[0][0]<.06:
            return False
        width_series=np.asarray([item[3] for item in history])
        declines=np.sum(np.diff(width_series,axis=0)<-.015*self.shoulder_width,axis=0)
        narrowing=np.max(width_series,axis=0)-widths>.12*self.shoulder_width
        order_change=any(history[0][j]*history[-1][j]<0
                         and abs(history[0][j])>.08*self.shoulder_width for j in (4,5))
        camera_evidence=order_change or bool(np.any(narrowing & (declines>=2)))
        # Acceleration can confirm a smaller multi-frame narrowing, never a static collapse.
        assisted=self._turn_imu_support and bool(np.any((np.max(width_series,axis=0)-widths>.08*self.shoulder_width)&(declines>=2)))
        if camera_evidence or assisted:
            self._torso_turn_until=pose_time+1.2
            self._torso_turn_cooldown=pose_time+1.4
            self._arm_turn_until=max(self._arm_turn_until,self._torso_turn_until)
            return True
        return False

    @staticmethod
    def _torso_sides_conflict(raw, shoulder_width):
        shoulder_order = raw[12, 0] - raw[11, 0]
        hip_order = raw[24, 0] - raw[23, 0]
        return (shoulder_order * hip_order < 0
                and min(abs(shoulder_order), abs(hip_order)) > .15 * shoulder_width)

    def _torso_inconsistency(self, raw):
        _,_,span,widths=torso_geometry(raw)
        if span<=8 or not np.all(np.isfinite(raw[list(TORSO)])):
            return 'invalid torso geometry'
        expected=np.array([self.proportions['shoulder_width'],self.proportions['hip_width']])
        relative=widths/span/expected
        if min(relative)<.05 or max(relative)>1.8:
            return 'torso width collapsed or implausibly expanded'
        if min(relative)/max(relative)<.40:
            return 'inconsistent hip/shoulder collapse'
        if self._torso_sides_conflict(raw, self.shoulder_width):
            return 'inconsistent torso left/right assignment'
        for side,shoulder,hip in [('left',11,23),('right',12,24)]:
            ratio=np.linalg.norm(raw[hip]-raw[shoulder])/span
            if not .55<=ratio<=1.6:
                return 'inconsistent torso side geometry'
        return ''

    def _recover_pending_limbs(self,raw,landmarks,rejected,checks,pose_time,torso_ready):
        recovered=set()
        parents={b:a for name,(a,b) in BODY_SEGMENTS.items() if name not in ('shoulder_width','hip_width','left_torso','right_torso')}
        for index in list(BODY_INDICES):
            if index not in self._pending_limbs:
                continue
            parent=parents.get(index)
            lm=landmarks[index]
            eligible=(torso_ready and parent is not None and parent not in self._pending_limbs
                      and not rejected[parent] and index not in self.occluded_wrists
                      and min(float(getattr(lm,'visibility',0.) or 0.),float(getattr(lm,'presence',1.) or 0.))>=.65
                      and self._recovery_geometry(raw,(index,),self.shoulder_width))
            key=f'pending{index}'
            if eligible and self._recovery_consistent(key,raw,pose_time,(parent,index),self.shoulder_width):
                self._pending_limbs.remove(index)
                self._clear_joint_history((index,))
                rejected[index]=False
                checks[index].camera_reacquired=True
                checks[index].prediction_rejected=False
                checks[index].rejection_reason=''
                recovered.add(index)
            else:
                if not eligible:self._recovery_candidates.pop(key,None)
                rejected[index]=True
                checks[index].prediction_rejected=True
                checks[index].rejection_reason='limb awaiting independent recovery'
        return recovered

    def _recovery_torso(self, raw, pose_time):
        """Match the original torso shape at a new translation and scale."""
        _, _, span, widths = torso_geometry(raw)
        if span <= 1 or not upright(raw):
            return None, "invalid torso"
        reason=self._torso_inconsistency(raw)
        if reason:
            return None,reason
        expected=np.array([self.proportions['shoulder_width'],self.proportions['hip_width']])
        ratios=widths/span/expected
        # Both widths may foreshorten coherently in a profile view.
        if np.any(ratios<.08) or np.any(ratios>1.5):
            return None,'torso aspect ratios differ from initial calibration'
        reference_span=np.mean([self.proportions['left_torso'],self.proportions['right_torso']])
        scale=span*self.proportions['shoulder_width']/reference_span
        if not .35<=scale/self.shoulder_width<=3.:
            return None,'torso scale changed too far'
        if self.last_good_center is not None:
            center = np.mean(raw[list(TORSO)], axis=0)
            age = self.last_good_age(pose_time) or 0.
            # Continuity is a preference, not a permanent screen-coordinate lock.
            radius = min(6., 3. + 2. * age) * self.shoulder_width
            if np.linalg.norm(center - self.last_good_center) > radius:
                return None, "torso too far from the previously tracked person"
        return scale, ""

    def _recovery_consistent(self, key, raw, pose_time, indices, scale):
        center = np.mean(raw[list(TORSO)], axis=0)
        normalized = (raw[list(indices)] - center) / scale
        history = self._recovery_candidates.setdefault(key, deque(maxlen=32))
        while history and pose_time - history[0][0] > max(.30, 2 * RECOVERY_MIN_SPAN_S):
            history.popleft()
        if history and (not 0 < pose_time - history[-1][0] <= RECOVERY_MAX_GAP_S
                        or any(np.max(np.linalg.norm(normalized - before, axis=1)) > RECOVERY_SHAPE_TOLERANCE
                               for _, before in history)):
            history.clear()
        history.append((pose_time, normalized.copy()))
        return len(history) >= RECOVERY_FRAMES and pose_time - history[0][0] >= RECOVERY_MIN_SPAN_S

    def _recovery_geometry(self, raw, indices, scale):
        selected = set(indices)
        factor = scale / self.proportions["shoulder_width"]
        for name, (a, b) in BODY_SEGMENTS.items():
            if b not in selected or name not in self.proportions:
                continue
            expected = self.proportions[name] * factor
            ratio = np.linalg.norm(raw[b] - raw[a]) / max(expected, 1e-6)
            maximum = MAX_FOOT_LENGTH_RATIO if b in (29, 30, 31, 32) else MAX_SEGMENT_LENGTH_RATIO
            # Recovery needs a plausible chain, not merely a short-enough one.
            if not (.10 if b in (29, 30, 31, 32) else .25) <= ratio <= maximum:
                return False
        return True

    def _clear_joint_history(self, indices):
        selected = list(indices)
        for index in selected:
            self._measured_history[index].clear()
            if index in self._arm_velocities:
                self._arm_velocities[index].clear()
            if index in self._forearm_lengths:
                self._forearm_lengths[index].clear()
            self._previous_shorts.pop(index, None)
            self._protected_arms.pop(index, None)
            self._direction_evidence.pop(index, None)
        for _, _, good in self._good_history:
            good[selected] = False
        if self.wireframes.average is not None:
            self.wireframes.average[selected] = np.nan

    def _reacquire_occluded_elbows(self, raw, rejected, checks, pose_time):
        """An occluded wrist must not prevent a plausible elbow from recovering."""
        recovered = set()
        for root, elbow, wrist in ARMS:
            key = f"occluded_elbow{elbow}"
            anchor = self.wireframes.last_good
            separated = (anchor is not None and
                         np.linalg.norm(raw[elbow] - anchor[elbow]) > .3 * self.shoulder_width)
            stale = rejected[elbow] and pose_time - self._joint_good_times[elbow] >= LIMB_REACQUIRE_DELAY_S
            eligible = (wrist in self.occluded_wrists and (stale or separated)
                        and not rejected[root]
                        and self._recovery_geometry(raw, (elbow,), self.shoulder_width))
            if not eligible:
                self._recovery_candidates.pop(key, None)
                continue
            if self._recovery_consistent(key, raw, pose_time, (root, elbow), self.shoulder_width):
                self._clear_joint_history((elbow,))
                rejected[elbow] = False
                checks[elbow].camera_reacquired = True
                checks[elbow].prediction_rejected = False
                checks[elbow].rejection_reason = ""
                recovered.add(elbow)
                self._recovery_candidates.pop(key, None)
        return recovered

    def _reacquire_limbs(self, raw, rejected, checks, forearms, pose_time, scale):
        recovered = set()
        if scale is None or rejected[list(TORSO)].any():
            for key in ("limb0", "limb1", "limb2", "limb3"):
                self._recovery_candidates.pop(key, None)
            return recovered
        for number, (root, middle, endpoint) in enumerate(ARMS + LEGS):
            indices = (middle, endpoint)
            if endpoint == 27:
                indices += (29, 31)
            elif endpoint == 28:
                indices += (30, 32)
            key = f"limb{number}"
            stale = any(rejected[i] and pose_time - self._joint_good_times[i] >= LIMB_REACQUIRE_DELAY_S
                        for i in indices)
            if not stale or rejected[root] or not self._recovery_geometry(raw, indices, scale):
                self._recovery_candidates.pop(key, None)
                continue
            if not self._recovery_consistent(key, raw, pose_time, (root,) + indices, scale):
                continue
            self._clear_joint_history(indices)
            for index in indices:
                rejected[index] = False
                checks[index].prediction_rejected = False
                checks[index].rejection_reason = ""
                checks[index].camera_reacquired = True
                if index in forearms:
                    forearms[index].accepted = False
                    forearms[index].jump = False
                    forearms[index].reason = ""
                    forearms[index].corrected_wrist = None
            recovered.update(indices)
            self._recovery_candidates.pop(key, None)
        return recovered

    def _average(self, frame_time):
        cutoff = frame_time - HISTORY_WINDOW_S
        while self._good_history and self._good_history[0][0] < cutoff:
            self._good_history.popleft()
        total = np.zeros((33, 2))
        count = np.zeros(33)
        for _, points, good in self._good_history:
            total[good] += points[good]
            count[good] += 1
        self.wireframes.average = np.divide(
            total, count[:, None], out=np.full_like(total, np.nan), where=count[:, None] > 0,
        )

    def _velocity(self):
        """Velocity of consecutive accepted camera observations, never display corrections."""
        velocity = np.zeros((33, 2))
        now = self._smooth_history[-1][0] if self._smooth_history else float("inf")
        for index, history in self._measured_history.items():
            if len(history) >= 2 and now - history[-1][0] <= PREDICTION_HORIZON_S:
                slopes = [(after - before) / (end - start)
                          for (start, before), (end, after) in zip(history, list(history)[1:])
                          if 0 < end - start <= PREDICTION_HORIZON_S]
                if slopes:
                    velocity[index] = np.median(slopes, axis=0)
        return velocity

    def _predict(self, pose_time):
        velocity = self._velocity()
        self._protected_arms = {}
        for index, history in self._arm_velocities.items():
            while history and pose_time - history[0][0] > ARM_DIRECTION_MEMORY_S:
                history.popleft()
            hint = self.imu_modes.get(index)
            if hint is None or not hint.moving or hint.coasting:
                continue
            evidence = int(np.sign(hint.velocity[1])) if hint.velocity is not None else hint.turn_direction
            if evidence:
                self._direction_evidence[index] = (pose_time, evidence)
            stamp, direction = self._direction_evidence.get(index, (-np.inf, 0))
            if (pose_time - stamp > IMU_DIRECTION_MEMORY_S
                    or len(history) < ARM_DIRECTION_CONFIRM_SAMPLES):
                continue
            recent = np.array([v for _, v in list(history)[-ARM_DIRECTION_CONFIRM_SAMPLES:]])
            supported = recent[-1].copy()
            speed = np.linalg.norm(supported)
            if speed < 15 or abs(supported[1]) < 0.5 * speed:
                continue
            # A reversal needs two real camera intervals agreeing with recent
            # IMU evidence. Acceleration sign alone never establishes direction.
            if np.all(recent[:, 1] * direction >= 15):
                velocity[index] = supported
                if hint.velocity is not None and hint.velocity[1] * direction > 0:
                    velocity[index, 1] = .75 * supported[1] + .25 * hint.velocity[1]
                self._protected_arms[index] = velocity[index].copy()
        moving = np.linalg.norm(velocity, axis=1) >= MOVING_SPEED_PX_S
        acceleration = np.zeros_like(velocity)
        for index, hint in self.imu_modes.items():
            moving[index] |= hint.moving
            if hint.acceleration is not None:
                acceleration[index] = hint.acceleration
            # Retain the existing turn brake unless two measured intervals
            # have already established a supported trajectory.
            if index not in self._protected_arms:
                direction = hint.turn_direction
                if direction and velocity[index, 1] * direction < 0:
                    velocity[index, 1] = 0.0
                    if acceleration[index, 1] * direction < 0:
                        acceleration[index, 1] = 0.0

        previous_time, previous = self._smooth_history[-1]
        dt = pose_time - previous_time
        if self._lost or not 0 < dt <= PREDICTION_HORIZON_S:
            return self.wireframes.last_good.copy(), moving, np.zeros_like(velocity)
        prediction = previous.copy()
        for index, supported in self._protected_arms.items():
            direction = np.sign(supported[1])
            if (velocity[index, 1] + acceleration[index, 1] * dt) * direction < 0:
                # Permit braking, but do not let a noisy acceleration estimate
                # reverse a camera/IMU-supported trajectory within one step.
                acceleration[index, 1] = -velocity[index, 1] / dt
        stale = pose_time - self._joint_good_times > PREDICTION_HORIZON_S
        active = moving & ~stale
        prediction[active] += velocity[active] * dt + 0.5 * acceleration[active] * dt**2
        prediction[stale] = self.wireframes.last_good[stale]
        velocity[active] += acceleration[active] * dt
        velocity[stale] = 0
        return prediction, moving, velocity

    def _filter(self, raw, prediction, moving):
        average = self.wireframes.average
        last_good = self.wireframes.last_good
        average_distance = np.linalg.norm(raw - average, axis=1)
        last_distance = np.linalg.norm(raw - last_good, axis=1)
        prediction_distance = np.linalg.norm(raw - prediction, axis=1)
        still_limit = STILL_WIDTH_FRACTION * self.shoulder_width
        normal_moving_limit = MOVING_WIDTH_FRACTION * self.shoulder_width
        turn_active = self._last_pose_time is not None and self._last_pose_time < self._arm_turn_until
        rejected = np.zeros(33, dtype=bool)
        checks = {}
        for index in BODY_INDICES:
            turn_grace = turn_active and index in (13, 14, 15, 16)
            moving_limit = still_limit if turn_grace else normal_moving_limit
            reference = "last good" if self._lost or not np.isfinite(average_distance[index]) else "long"
            if self._lost:
                bad = last_distance[index] > (moving_limit if moving[index] else still_limit)
            elif moving[index]:
                bad = prediction_distance[index] > moving_limit
            elif reference == "last good":
                bad = last_distance[index] > still_limit
            else:
                bad = average_distance[index] > still_limit
            reason = ("last-good distance exceeds limit" if self._lost or reference == "last good"
                      else "prediction distance exceeds limit" if moving[index]
                      else "average distance exceeds limit")
            short_limit = moving_limit if moving[index] else still_limit
            alternate = self._previous_shorts.get(index)
            alternate_distance = None
            if alternate is not None:
                alternate_distance = float(np.linalg.norm(raw[index] - alternate))
            if index in self._protected_arms:
                step = raw[index] - self.wireframes.last_good[index]
                supported = self._protected_arms[index]
                step_length = np.linalg.norm(step)
                if step_length > 0.08 * self.shoulder_width:
                    aligned = step[1] * supported[1] > 0
                    if not aligned:
                        bad = True
                        reason = "camera step opposes IMU-supported direction"
                    elif step_length <= 1.5 * self.shoulder_width:
                        # Permit acceleration along the supported path; the
                        # forearm geometry check still validates the endpoint.
                        bad = False
            rejected[index] = bad
            hint = self.imu_modes.get(index)
            checks[index] = JumpCheck(
                "moving" if moving[index] else "still", reference,
                still_limit, short_limit if alternate is not None else still_limit,
                bool(average_distance[index] > still_limit), bool(last_distance[index] > (
                    short_limit if alternate is not None else still_limit
                )),
                prediction_distance=float(prediction_distance[index]),
                prediction_limit=moving_limit if moving[index] else still_limit,
                predicted_position=tuple(prediction[index]),
                prediction_rejected=bool(bad),
                turn_grace=turn_grace,
                rejection_reason=reason if bad else "",
                imu_assisted=index in self._protected_arms,
                motion_direction=int(np.sign(self._protected_arms[index][1])) if index in self._protected_arms else 0,
                imu_velocity=tuple(hint.velocity) if hint is not None and hint.velocity is not None else None,
                imu_velocity_weight=.25 if index in self._protected_arms and hint.velocity is not None else None,
                imu_motion=("coasting" if hint.coasting else "moving" if hint.moving else "still") if hint else "",
                imu_acceleration=tuple(hint.acceleration) if hint and hint.acceleration is not None else None,
                imu_turning=bool(hint and hint.turning),
                imu_turn_direction=hint.turn_direction if hint else 0,
                previous_short_raw_distance=alternate_distance,
                previous_short_limit=short_limit if alternate is not None else None,
            )
        return rejected, checks, (average_distance, last_distance)

    def _segment_limits(self):
        # Scale from the trusted shoulder width, not a suspect raw limb or
        # torso measurement. These ratios remain anchored to standing calibration.
        scale = self.shoulder_width / self.proportions["shoulder_width"]
        return [(a, b, (MAX_FOOT_LENGTH_RATIO if b in (29, 30, 31, 32) else MAX_SEGMENT_LENGTH_RATIO)
                 * self.proportions[name] * scale)
                for name, (a, b) in BODY_SEGMENTS.items() if name in self.proportions]

    def _bound_proportions(self, points, checks=None):
        """Cap distal points around their parent; never extend foreshortened limbs."""
        changed = set()
        # Parent-first limb segments; repeat to cover shared torso/foot anchors.
        limits = self._segment_limits()
        for _ in range(32):
            adjusted = False
            for a, b, limit in limits:
                delta = points[b] - points[a]
                length = np.linalg.norm(delta)
                if length > limit + 1e-6:
                    adjusted = True
                    if checks is not None and not any(
                        entry["segment"] == self._segment_name(a, b) and entry["stage"] == "display"
                        for entry in checks[b].segment_checks
                    ):
                        self._segment_diagnostic(checks[b], a, b, length, limit, "display")
                        checks[b].rejection_reason = "display exceeds calibrated segment length"
                    points[b] = points[a] + delta * (limit / length)
                    changed.add(b)
            if not adjusted:
                break
        # Severely inconsistent shared anchors can make the distal-only
        # constraints incompatible. Contract about the shoulder anchor as a
        # final safety bound rather than leaving any overlong segment visible.
        factor = min((limit / max(np.linalg.norm(points[b] - points[a]), 1e-12)
                      for a, b, limit in limits), default=1.0)
        if factor < 1.0 - 1e-8:
            anchor = points[11].copy()
            points[BODY_ROWS] = anchor + (points[BODY_ROWS] - anchor) * factor
            changed.update(index for index in BODY_INDICES if index != 11)
        return changed

    @staticmethod
    def _segment_name(a, b):
        return next(name for name, pair in BODY_SEGMENTS.items() if pair == (a, b))

    def _segment_diagnostic(self, check, a, b, length, limit, stage):
        ratio = MAX_FOOT_LENGTH_RATIO if b in (29, 30, 31, 32) else MAX_SEGMENT_LENGTH_RATIO
        check.segment_checks += ({
            "segment": self._segment_name(a, b), "stage": stage,
            "length_px": float(length), "expected_px": float(limit / ratio),
            "limit_px": float(limit), "multiplier": ratio, "exceeded": bool(length > limit),
        },)

    def _reject_long_segments(self, raw, prediction, rejected, checks, forearms):
        for a, b, limit in self._segment_limits():
            anchor = prediction[a] if rejected[a] else raw[a]
            candidate = forearms[b].corrected_wrist if b in forearms and forearms[b].accepted else raw[b]
            length = np.linalg.norm(candidate - anchor)
            self._segment_diagnostic(checks[b], a, b, length, limit, "camera")
            if length > limit:
                checks[b].rejection_reason = "camera exceeds calibrated segment length"
                rejected[b] = True
                checks[b].prediction_rejected = True
                if b in forearms:
                    forearms[b].accepted = False
                    forearms[b].jump = True
                    forearms[b].reason = "long"

    def _update_wrist_occlusion(self, landmarks, raw, rejected):
        """Hide uncertain wrist measurements immediately; require four stable returns."""
        returned = set()
        stamp = self._last_pose_time
        if (stamp is not None and self._wrist_occlusion_time is not None
                and not 0 < stamp - self._wrist_occlusion_time <= RECOVERY_MAX_GAP_S):
            self._wrist_recovery.clear()
        self._wrist_occlusion_time = stamp
        for _, elbow, wrist in ARMS:
            lm = landmarks[wrist]
            confidence = min(float(getattr(lm, "visibility", 1.) or 0.),
                             float(getattr(lm, "presence", 1.) or 0.))
            if confidence < .65:
                self.occluded_wrists.add(wrist)
                self._wrist_recovery.pop(wrist, None)
            elif wrist in self.occluded_wrists:
                previous, count = self._wrist_recovery.get(wrist, (None, 0))
                side = "left" if wrist == 15 else "right"
                _, _, span, _ = torso_geometry(raw)
                expected = self.proportions[f"{side}_forearm"] * span
                length = np.linalg.norm(raw[wrist] - raw[elbow])
                # Recovery cannot require proximity to the old held wrist: that
                # would permanently reject a real movement made during occlusion.
                plausible = (confidence >= .75 and not rejected[elbow]
                             and np.all(np.isfinite(raw[wrist])) and 0 < length <= 1.5 * expected)
                consistent = previous is None or np.linalg.norm(raw[wrist] - previous) <= .3 * self.shoulder_width
                count = count + 1 if plausible and consistent else 0
                self._wrist_recovery[wrist] = (raw[wrist].copy(), count)
                if count >= 4:
                    self.occluded_wrists.remove(wrist)
                    self._wrist_recovery.pop(wrist, None)
                    returned.add(wrist)
        return returned

    def _filter_forearms(self, raw, prediction, rejected, checks, frame_time):
        forearms = {}
        _, _, torso_span, _ = torso_geometry(raw)
        for side, (_, elbow, wrist) in zip(("left", "right"), ARMS):
            if rejected[elbow]:
                continue
            lengths = self._forearm_lengths[wrist]
            while lengths and frame_time - lengths[0][0] > FOREARM_HISTORY_S:
                lengths.popleft()
            expected = (
                float(np.median([length for _, length in lengths])) * torso_span
                if lengths else self.proportions[f"{side}_forearm"] * torso_span
            )
            last_good = self.wireframes.last_good
            previous = float(np.linalg.norm(last_good[wrist] - last_good[elbow]))
            ray = raw[wrist] - raw[elbow]
            length = float(np.linalg.norm(ray))
            corrected = None
            reason = ""
            extended = None
            if wrist not in self.occluded_wrists and 0 < length < SHORT_FOREARM_FRACTION * expected:
                extended = raw[elbow] + ray * (expected / length)
                checks[wrist].comparison_position = tuple(extended)
            # When either frame has a short version, use every available pair
            # at the same motion threshold. Only all-failing pairs reject motion.
            if extended is not None or wrist in self._previous_shorts:
                current_versions = {"short" if extended is not None else "long": raw[wrist]}
                if extended is not None:
                    current_versions["long"] = extended
                previous_versions = {"long": last_good[wrist]}
                if wrist in self._previous_shorts:
                    previous_versions = {"short": self._previous_shorts[wrist], **previous_versions}
                limit = checks[wrist].prediction_limit
                comparisons = tuple({
                    "current": current_name, "previous": previous_name,
                    "distance_px": float(np.linalg.norm(current - before)),
                    "limit_px": float(limit),
                    "exceeded": bool(np.linalg.norm(current - before) > limit),
                } for current_name, current in current_versions.items()
                  for previous_name, before in previous_versions.items())
                checks[wrist].wrist_comparisons = comparisons
                checks[wrist].previous_short_limit = limit
                rejected[wrist] = all(pair["exceeded"] for pair in comparisons)
                checks[wrist].rejection_reason = (
                    "all available short/long wrist comparisons exceed limit" if rejected[wrist] else ""
                )
            if length > LONG_FOREARM_FRACTION * expected:
                rejected[wrist] = True
                reason = "long"
                checks[wrist].rejection_reason = "long forearm"
            elif length < SHORT_FOREARM_FRACTION * expected:
                reason = "short"
                if extended is not None and not rejected[wrist]:
                    corrected = extended
                elif length == 0:
                    rejected[wrist] = True
                    checks[wrist].rejection_reason = "zero-length forearm cannot be extended"
            checks[wrist].prediction_rejected = bool(rejected[wrist])
            if not rejected[wrist]:
                checks[wrist].rejection_reason = ""
            multiplier = SHORT_FOREARM_FRACTION if reason == "short" else LONG_FOREARM_FRACTION
            checks[wrist].segment_checks += ({
                "segment": f"{side}_forearm", "stage": "forearm",
                "length_px": length, "expected_px": expected,
                "limit_px": multiplier * expected, "multiplier": multiplier,
                "boundary": "minimum" if reason == "short" else "maximum",
                "exceeded": bool(reason),
            },)
            forearms[wrist] = ForearmLengthCheck(length, expected, previous, bool(reason and rejected[wrist]),
                                                corrected, reason, corrected is not None)
        return forearms

    def _accept(self, smooth, rejected, forearms, pose_time):
        previous_time = self._smooth_history[-1][0] if self._smooth_history else None
        raw = self.wireframes.raw
        for index, history in self._measured_history.items():
            corrected = index in forearms and forearms[index].accepted
            if self._lost or rejected[index] or corrected:
                history.clear()
                continue
            # Reacquisition starts a new measured trajectory. A display snap
            # back from a prediction must never be interpreted as velocity.
            if history and (history[-1][0] != previous_time
                            or not 0 < pose_time - history[-1][0] <= PREDICTION_HORIZON_S):
                history.clear()
            history.append((pose_time, raw[index].copy()))
            if index in self._arm_velocities and len(history) >= 2:
                (start, before), (end, after) = list(history)[-2:]
                self._arm_velocities[index].append((pose_time, (after - before) / (end - start)))
        # Start a fresh velocity estimate after a gap in usable poses.
        if self._lost or (
            self._smooth_history and not 0 < pose_time - self._smooth_history[-1][0] <= PREDICTION_HORIZON_S
        ):
            self._smooth_history.clear()
        state = smooth.copy()
        if self.wireframes.prediction is not None:
            for wrist in self.occluded_wrists:
                state[wrist] = self.wireframes.prediction[wrist]
        self._smooth_history.append((pose_time, state))
        self.wireframes.smooth = smooth
        self.approved_points = self._pixels(smooth)
        self._red_since = None
        self._refinding = False
        self._lost = False
        shorts = {wrist for wrist, check in forearms.items() if check.accepted}
        self.jump_joints = tuple(sorted(set(np.flatnonzero(rejected)) | shorts))

    def _save_good(self, smooth, rejected, forearms, frame_time):
        self.last_good_time = self._smooth_history[-1][0]
        last_good = self.wireframes.last_good
        self.wireframes.last_good = (
            smooth.copy() if last_good is None else np.where(rejected[:, None], last_good, smooth)
        )
        self._joint_good_times[~rejected] = self.last_good_time
        good = ~rejected
        raw = self.wireframes.raw
        _, _, span, widths = torso_geometry(raw)
        for wrist, check in forearms.items():
            if check.accepted:
                good[wrist] = False
            elif good[wrist] and 0.8 * check.average_length <= check.length <= 1.25 * check.average_length:
                self._forearm_lengths[wrist].append((frame_time, check.length / span))
        self._good_history.append((frame_time, raw, good))
        self._previous_shorts = {i: self.wireframes.raw[i].copy() for i, check in forearms.items() if check.accepted}
        torso = self.wireframes.last_good[list(TORSO)]
        center = (torso.min(axis=0) + torso.max(axis=0)) / 2
        self.last_good_center = tuple(round(value) for value in center)
        if not rejected[list(TORSO)].any():
            calibrated = np.array([self.proportions["shoulder_width"], self.proportions["hip_width"]])
            if span > 0 and np.all(np.abs(widths / span - calibrated) <= TORSO_RATIO_TOLERANCE * calibrated):
                self.shoulder_width = float(widths[0])

    def _record(self, frame_time, status, rejected=None, checks=None, distances=None, forearms=None):
        self._frame_number += 1
        if self.log_frame is None:
            return
        self._frame_times.append((frame_time, self._frame_number))
        while self._frame_times[0][0] < frame_time - HISTORY_WINDOW_S:
            self._frame_times.popleft()
        forearms = forearms or {}
        raw = self.wireframes.raw
        labels = [""] * 33
        for index in BODY_INDICES:
            if raw is None:
                labels[index] = status
            elif rejected is not None and rejected[index]:
                labels[index] = "bad"
            elif index in forearms and forearms[index].accepted:
                labels[index] = "short"
            else:
                labels[index] = status
        start = self._frame_times[0][1]
        frame = PoseFrame(self._frame_number, start, frame_time, status, raw, tuple(labels), forearms)
        self.log_frame(
            frame, self.shoulder_width, self.wireframes.average, self.wireframes.last_good, distances,
            jump_checks=checks, imu_phases=self.arm_imu.phase_snapshot() if self.arm_imu else None,
            **self._log_context,
        )
