"""Standing-pose measurements used to calibrate wireframe tracking."""

import numpy as np
import time

from pose_layout import BODY_JOINTS, TORSO
from pose_motion import calculate_angle
from held_pose_alignment import unit, rotation, axis_statistics

CALIBRATION_SECONDS = 2.0
MAX_SAMPLE_GAP_S = 0.35
STILLNESS_FRACTION = 0.14
MIN_STRAIGHT_ANGLE = 145
MAX_LIMB_SIDEWAYS_FRACTION = 0.45
MIN_SHARED_ARM_VISIBILITY = 0.60
CALIBRATION_DEBUG = False
CALIBRATION_DEBUG_INTERVAL_S = 1.0
ARMS = ((11, 13, 15), (12, 14, 16))
LEGS = ((23, 25, 27), (24, 26, 28))
CALIBRATION_JOINTS = [index for limb in ARMS + LEGS for index in limb]
BODY_SEGMENTS = {
    "shoulder_width": (11, 12),
    "left_torso": (11, 23),
    "hip_width": (23, 24),
    "right_torso": (12, 24),
    "left_upper_arm": (11, 13),
    "right_upper_arm": (12, 14),
    "left_forearm": (13, 15),
    "right_forearm": (14, 16),
    "left_thigh": (23, 25),
    "right_thigh": (24, 26),
    "left_shin": (25, 27),
    "right_shin": (26, 28),
    "left_ankle_heel": (27, 29),
    "left_heel_toe": (29, 31),
    "left_ankle_toe": (27, 31),
    "right_ankle_heel": (28, 30),
    "right_heel_toe": (30, 32),
    "right_ankle_toe": (28, 32),
}


def torso_geometry(points):
    torso = points[list(TORSO)]
    shoulders = torso[:2].mean(axis=0)
    hips = torso[2:].mean(axis=0)
    span = np.linalg.norm(hips - shoulders)
    widths = np.array([np.linalg.norm(torso[0] - torso[1]), np.linalg.norm(torso[2] - torso[3])])
    return shoulders, hips, span, widths


def inside_torso(points, point, padding=.10, above_shoulders=.35):
    """Wrist occlusion envelope: includes head height, with unchanged side bounds."""
    shoulders, hips, span, widths = torso_geometry(points)
    if span <= 8 or np.min(widths) <= 3 or not np.all(np.isfinite(point)):
        return False
    down = (hips - shoulders) / span
    across = np.array([down[1], -down[0]])
    t = np.dot(point - shoulders, down) / span
    if not -above_shoulders <= t <= 1 + padding:
        return False
    center = shoulders + np.clip(t, 0, 1) * (hips - shoulders)
    shoulder_width = abs(np.dot(points[12] - points[11], across))
    hip_width = abs(np.dot(points[24] - points[23], across))
    half_width = .5 * ((1 - np.clip(t, 0, 1)) * shoulder_width + np.clip(t, 0, 1) * hip_width)
    return bool(abs(np.dot(point - center, across)) <= half_width + padding * max(widths))


def upright(points):
    return points[[11, 12], 1].mean() < points[[23, 24], 1].mean()


class StandingCalibration:
    def __init__(self):
        self.last_time = None
        self._last_debug = float("-inf")
        self._last_reset = "initial hold"
        self.reset_hold()

    def _debug(self, message):
        now = time.monotonic()
        if CALIBRATION_DEBUG and now - self._last_debug >= CALIBRATION_DEBUG_INTERVAL_S:
            print(f"[Standing calibration] {message} | last reset: {self._last_reset}", flush=True)
            self._last_debug = now

    def reset_hold(self):
        self.started = None
        self.reference = None
        self.pose_samples = []
        self.packets = {name:{} for name in ("left_forearm","right_forearm")}
        self.accepted_hold = None
        self.capture_status = "Waiting for shared arms-down hold"

    def observe(self, points, pose_time, frame_time, width, height, arm_imu, imu_samples, landmarks=None):
        if points is None or frame_time - pose_time > MAX_SAMPLE_GAP_S:
            self._last_reset = ("no usable camera pose" if points is None else
                                f"pose age {frame_time - pose_time:.3f}s > {MAX_SAMPLE_GAP_S:.2f}s")
            self._debug(self._last_reset)
            self.reset_hold()
            return None
        if self.last_time is not None:
            if pose_time <= self.last_time:
                self._debug(f"waiting for a new pose timestamp (delta {pose_time - self.last_time:.3f}s)")
                return None
            if pose_time - self.last_time > MAX_SAMPLE_GAP_S:
                self._last_reset = f"pose gap {pose_time - self.last_time:.3f}s > {MAX_SAMPLE_GAP_S:.2f}s"
                self.reset_hold()
        self.last_time = pose_time
        shoulders, hips, span, widths = torso_geometry(points)
        joints = points[CALIBRATION_JOINTS]
        reasons = []
        if shoulders[1] >= hips[1]:
            reasons.append("shoulders are not above hips")
        if np.any(widths <= 0):
            reasons.append(f"invalid shoulder/hip widths {widths.round(1)}px")
        if abs(shoulders[0] - hips[0]) > 0.35 * span:
            reasons.append(f"torso lean {abs(shoulders[0] - hips[0]):.1f}px > {0.35 * span:.1f}px")
        for index in CALIBRATION_JOINTS:
            if np.any(points[index] < 0) or np.any(points[index] >= (width, height)):
                reasons.append(f"{BODY_JOINTS[index]} outside image at {points[index].round(1)}")
        reasons.extend(self._limb_failures(points, span))
        if arm_imu is not None and landmarks is not None and any(
                min(float(getattr(landmarks[i],'visibility',0.) or 0.),
                    float(getattr(landmarks[i],'presence',1.) or 0.))<MIN_SHARED_ARM_VISIBILITY for i in (13,14,15,16)):
            reasons.append('Keep both elbows and wrists visible for shared arms-down capture')
        if reasons:
            self._last_reset = "; ".join(reasons)
            self._debug(f"pose rejected: {self._last_reset}")
            self.reset_hold()
            return None

        if self.reference is None or np.max(np.linalg.norm(joints - self.reference, axis=1)) > STILLNESS_FRACTION * span:
            if self.reference is not None:
                distances = np.linalg.norm(joints - self.reference, axis=1)
                worst = int(np.argmax(distances))
                self._last_reset = (f"{BODY_JOINTS[CALIBRATION_JOINTS[worst]]} moved "
                                    f"{distances[worst]:.1f}px > {STILLNESS_FRACTION * span:.1f}px")
            self.reset_hold()
            self.reference = joints
            self.started = pose_time
        self.pose_samples.append((pose_time,points.copy()))
        cutoff=max(self.started,pose_time-CALIBRATION_SECONDS)
        self.pose_samples=[item for item in self.pose_samples if item[0]>=cutoff]
        for name,packets in self.packets.items():
            for packet in imu_samples.get(name,()):
                stamp=packet.get('host_aligned_time')
                q=np.asarray(packet.get('quaternion',()),float)
                accel=np.asarray(packet.get('accel',()),float)
                if (packet.get('clock_ready') and stamp is not None and cutoff<=stamp<=pose_time
                        and q.shape==(4,) and np.all(np.isfinite(q)) and .8<=np.linalg.norm(q)<=1.2
                        and accel.shape==(3,) and np.all(np.isfinite(accel))):
                    packets[stamp]={**packet,'quaternion':tuple(unit(q)),'accel':tuple(accel)}
            self.packets[name]={t:p for t,p in packets.items() if t>=cutoff}
        if pose_time-self.started<CALIBRATION_SECONDS:
            return None
        pairs={}
        mean_points=np.mean([p for _,p in self.pose_samples],axis=0)
        if arm_imu is not None:
            for name,(elbow,wrist) in {'left_forearm':(13,15),'right_forearm':(14,16)}.items():
                times=sorted(self.packets[name])
                if (len(times)<8 or times[-1]-times[0]<.8*CALIBRATION_SECONDS or pose_time-times[-1]>.10
                        or any(b-a>.30 for a,b in zip(times,times[1:]))):
                    self.capture_status=f'{name}: waiting for continuous synchronized IMU across shared hold'
                    return None
                device_times=[self.packets[name][t].get('device_timestamp_us') for t in times]
                if any(a is not None and b is not None and b<a for a,b in zip(device_times,device_times[1:])):
                    self.capture_status=f'{name}: sensor clock changed during shared hold; keep still'
                    return None
                quats=np.asarray([self.packets[name][t]['quaternion'] for t in times])
                # Local gravity-axis stability ignores yaw/twist about vertical.
                axes=[rotation(q).T@np.array([0.,0.,-1.]) for q in quats]
                if axis_statistics(axes)['spread_deg']>8.:
                    self.capture_status=f'{name}: arms-down gravity axis unstable; keep still'
                    return None
                mean_q=unit(np.mean(np.where((quats@quats[0])[:,None]<0,-quats,quats),axis=0))
                direction=unit(np.r_[mean_points[wrist]-mean_points[elbow],0.])
                if mean_q is None or direction is None:
                    self.capture_status=f'{name}: invalid shared reference'
                    return None
                pairs[name]=(mean_q,direction)
            snapshot={name:tuple(packets[t] for t in sorted(packets)) for name,packets in self.packets.items()}
            self.accepted_hold=dict(pose_time=pose_time,started=cutoff,points=mean_points,
                                    imu_samples=snapshot,pairs=pairs,
                                    camera_observations=tuple((t,p.copy()) for t,p in self.pose_samples))
            arm_imu.accept_shared_baseline(self.accepted_hold)
        self.capture_status='Shared arms-down capture accepted'
        self._debug("standing calibration complete; starting arm sweeps")
        measurements=[[np.linalg.norm(p[a]-p[b])/torso_geometry(p)[2]
                       for a,b in BODY_SEGMENTS.values()] for _,p in self.pose_samples]
        return dict(zip(BODY_SEGMENTS,np.median(measurements,axis=0))), float(np.linalg.norm(mean_points[11]-mean_points[12]))

    @staticmethod
    def _limbs_down(points, span):
        return not StandingCalibration._limb_failures(points, span)

    @staticmethod
    def _limb_failures(points, span, *, limbs=ARMS + LEGS):
        failures = []
        for upper, middle, lower in limbs:
            a, b, c = points[[upper, middle, lower]]
            angle = calculate_angle(a, b, c)
            name = BODY_JOINTS[middle]
            if not a[1] < b[1] < c[1]:
                failures.append(f"{name}: not pointing down (Y {a[1]:.0f}, {b[1]:.0f}, {c[1]:.0f})")
            if angle is None:
                failures.append(f"{name}: angle unavailable")
            elif angle < MIN_STRAIGHT_ANGLE:
                failures.append(f"{name}: angle {angle:.1f}deg < {MIN_STRAIGHT_ANGLE}deg")
            if abs(c[0] - a[0]) > MAX_LIMB_SIDEWAYS_FRACTION * span:
                failures.append(f"{name}: sideways offset {abs(c[0] - a[0]):.1f}px > {MAX_LIMB_SIDEWAYS_FRACTION * span:.1f}px")
        return failures
