"""Guide wearable alignment and correct unreliable camera limb points."""

from collections import deque
import time

import numpy as np

from pose_cpu import LIMB_JOINTS
from wireframe_calibration import inside_torso, torso_geometry
from held_pose_alignment import HeldPoseAlignment, MAX_PAIR_AGE_S, degrees_between, rotation, unit, axis_statistics
from sensors import closest_imu_sample, wait_for_imu_samples

ENTER_FRAMES = 2
EXIT_FRAMES = 2
OCCLUSION_PROX_THRESHOLD_ARM = 0.7
OCCLUSION_DIST_THRESHOLD_ARM = 0.2
OCCLUSION_PROX_THRESHOLD_LEG = 0.8
OCCLUSION_DIST_THRESHOLD_LEG = 0.2
VISIBLE_CONFIDENCE = 0.65
MAX_UPPER_SEGMENT_AGE_S = 1.25
FUSION_MAX_ANGLE_DEG = 10.0
FUSION_MAX_IMU_SKEW_S = 0.020
FUSION_TARGET_IMU_SKEW_S = 0.005
FUSION_MAX_WAIT_S = 0.150
SHARED_ALIGNMENT_TOLERANCE_DEG = 24.0
OCCLUDED_STEADY_HOLD_S = 0.50
OCCLUDED_MOVING_HOLD_S = 0.20
STABLE_WINDOW_S = 0.20
STABLE_MIN_SPAN_S = 0.06
STABLE_MAX_AGE_S = 0.15
STABLE_MAX_GAP_S = 0.12
STABLE_ANGLE_DEG = 8.0


def axis_window(fit, samples, pose_time, *, min_span=STABLE_MIN_SPAN_S):
    recent={}
    for sample in samples:
        stamp=sample.get("host_aligned_time")
        if sample.get("clock_ready") and stamp is not None and 0<=pose_time-stamp<=STABLE_WINDOW_S:
            direction=aligned_direction(fit,sample)
            if direction is not None:recent[stamp]=(sample,direction)
    times=sorted(recent)
    result=dict(mode="insufficient",samples=len(times),sample=None,direction=None)
    if (len(times)<3 or times[-1]-times[0]<min_span
            or pose_time-times[-1]>STABLE_MAX_AGE_S
            or any(b-a>STABLE_MAX_GAP_S for a,b in zip(times,times[1:]))):
        return result
    directions=np.array([recent[t][1] for t in times])
    metrics=axis_statistics(directions,times)
    stable=max(metrics['spread_deg'],metrics['travel_deg'])<=STABLE_ANGLE_DEG
    path=sum(degrees_between(a,b) for a,b in zip(directions,directions[1:]))
    coherent=metrics['residual_deg']<=3. and path-metrics['travel_deg']<=6.
    result.update(metrics,mode="stable" if stable else "moving" if coherent else "unstable",
                  sample=recent[times[-1]][0],direction=directions[-1])
    return result


def stable_imu_sample(fit, samples, pose_time):
    """A stable bone axis may twist; full quaternion rotation is not instability."""
    result=axis_window(fit,samples,pose_time)
    return result['sample'] if result['mode']=="stable" else None


# Shoulder/hip, elbow/knee, wrist/ankle, then the points attached to that tip.
LIMBS = {
    "left_forearm": (11, 13, 15, (17, 19, 21)),
    "right_forearm": (12, 14, 16, (18, 20, 22)),
    "left_calf": (23, 25, 27, (29, 31)),
    "right_calf": (24, 26, 28, (30, 32)),
}


def visible_joint(index, landmarks, pixels, image_size, unstable, threshold=VISIBLE_CONFIDENCE):
    x, y = pixels[index]
    width, height = image_size
    lm = landmarks[index]
    return (index not in unstable and 0 <= x < width and 0 <= y < height
            and (getattr(lm, "visibility", 0.) or 0.) >= threshold
            and (getattr(lm, "presence", 1.) or 0.) >= threshold)


def aligned_direction(fit, sample):
    try:
        q = np.asarray(sample.get("quaternion", ()), dtype=float)
        if q.shape != (4,) or not .8 <= np.linalg.norm(q) <= 1.2:
            return None
        axis = np.asarray(fit["axis_sensor"], dtype=float)
        mapping = np.asarray(fit["reference_to_camera"], dtype=float)
        if axis.shape != (3,) or mapping.shape != (3, 3):
            return None
        return unit(mapping @ (rotation(unit(q)) @ axis))
    except (KeyError, ValueError, TypeError):
        return None


def world_points(world_landmarks):
    if world_landmarks is None or len(world_landmarks) < 33:
        return None
    points = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks[:33]], dtype=float)
    return points if np.all(np.isfinite(points)) else None


def constrain_occluded_horizontal(torso, origin, tip, length, preferred_x):
    """Preserve IMU Y where feasible; otherwise stop at the nearest reachable envelope boundary."""
    shoulders, hips, span, widths = torso_geometry(torso)
    if (not np.all(np.isfinite(torso[[11,12,23,24]])) or span <= 8
            or np.min(widths) <= 3 or not np.all(np.isfinite(tip))):
        return None
    down=(hips-shoulders)/span
    across=np.array([down[1],-down[0]])
    sw=abs(np.dot(torso[12]-torso[11],across))
    hw=abs(np.dot(torso[24]-torso[23],across))
    left=[];right=[]
    for t in (-.35,0.,1.,1.1):
        center=shoulders+np.clip(t,0,1)*(hips-shoulders)
        center=center+(t-np.clip(t,0,1))*span*down
        half=.5*((1-np.clip(t,0,1))*sw+np.clip(t,0,1)*hw)+.1*max(widths)
        left.append(center-half*across);right.append(center+half*across)
    polygon=left+right[::-1]
    def horizontal_bounds(y):
        intersections=[]
        for a,b in zip(polygon,polygon[1:]+polygon[:1]):
            if min(a[1],b[1])-1e-8 <= y <= max(a[1],b[1])+1e-8:
                if abs(b[1]-a[1])<1e-8:
                    intersections.extend((a[0],b[0]))
                else:
                    intersections.append(a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1]))
        return (min(intersections),max(intersections)) if intersections else None

    # The polygon/disk intersection is convex. Its vertical extrema occur at
    # polygon vertices, edge/circle intersections, or the disk's vertical poles.
    feasible=[]
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        if np.linalg.norm(a-origin)<=length+1e-8:
            feasible.append(float(a[1]))
        edge=b-a;delta=a-origin
        aa=float(edge@edge);bb=float(2*delta@edge);cc=float(delta@delta-length**2)
        disc=bb*bb-4*aa*cc
        if aa>1e-12 and disc>=-1e-8:
            for t in ((-bb-np.sqrt(max(0.,disc)))/(2*aa),(-bb+np.sqrt(max(0.,disc)))/(2*aa)):
                if 0<=t<=1:
                    feasible.append(float((a+t*edge)[1]))
    for y in (origin[1]-length,origin[1]+length):
        bounds=horizontal_bounds(y)
        if bounds and bounds[0]-1e-8<=origin[0]<=bounds[1]+1e-8:
            feasible.append(float(y))
    if not feasible:
        return None
    y=float(np.clip(tip[1],min(feasible),max(feasible)))
    bounds=horizontal_bounds(y)
    if bounds is None:
        return None
    reach=np.sqrt(max(0.,length**2-(y-origin[1])**2))
    low=max(bounds[0],origin[0]-reach)
    high=min(bounds[1],origin[0]+reach)
    if low>high+1e-6:
        return None
    return np.array([np.clip(preferred_x,low,max(low,high)),y])



class LimbFusion:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.guide = HeldPoseAlignment()
        self.guide.fit_validator = self._check_proposed_fit
        self.modes = {name: {"mode": "camera", "pending_mode": "camera", "mode_frames": 0}
                      for name in LIMBS}
        self.geometry = {}
        self.arm_orientation = {}
        self.arm_pose = {}
        self.axis_history = {}
        self.drift_evidence = {}
        self.drift_blocked = {}
        self.shared_hold_time = None
        self.shared_pairs = {}
        self.verified_fits = {}
        self.alignment_checks = {}
        self.last_metadata = {}

    def accept_standing_hold(self, hold):
        """Use the validator's completed standing hold as the common reference."""
        if hold is None or hold["pose_time"] == self.shared_hold_time:
            return
        self.arm_pose.clear()
        self.shared_hold_time = hold["pose_time"]
        self.shared_pairs.clear(); self.verified_fits.clear(); self.alignment_checks.clear()
        self.axis_history.clear();self.drift_evidence.clear();self.drift_blocked.clear()
        points, landmarks, stamp = hold["points"], hold["landmarks"], hold["pose_time"]
        self.guide.last_observation=stamp
        self.guide.camera_locked=True
        for name, guide in self.guide.limbs.items():
            _, elbow, wrist, _ = LIMBS[name]
            visible = all(min(float(getattr(landmarks[i], "visibility", 0.) or 0.),
                              float(getattr(landmarks[i], "presence", 1.) or 0.)) >= .65
                          for i in (elbow, wrist))
            packets = {}
            for packet in hold["imu_samples"].get(name, ()):
                time_ = packet.get("host_aligned_time")
                q = np.asarray(packet.get("quaternion", ()), dtype=float)
                if (packet.get("clock_ready") and time_ is not None
                        and max(hold["started"], stamp-.4) <= time_ <= stamp
                        and q.shape == (4,) and .8 <= np.linalg.norm(q) <= 1.2):
                    packets[time_] = unit(q)
            times = sorted(packets)
            if (not visible or len(times)<6 or times[-1]-times[0]<.06
                    or stamp-times[-1]>.15):
                self.alignment_checks[name] = dict(ready=False, error_deg=None,
                    status="Shared standing check unavailable; face camera and press C")
                continue
            quats = np.array([packets[t] for t in times])
            mean_q = unit(np.mean(np.where((quats@quats[0])[:,None]<0,-quats,quats),axis=0))
            direction = unit(np.r_[points[wrist]-points[elbow],0.])
            if mean_q is None or direction is None:
                self.alignment_checks[name] = dict(ready=False,error_deg=None,status="Invalid shared standing orientation; press C")
                continue
            self.shared_pairs[name] = (mean_q, direction)
            if not self.alignment_ready(name):
                # The common down hold is pose 1. Only the side-on hold remains;
                # do not keep using a failed saved fit while recalibrating.
                guide.saved=False;guide.fit=None;guide.hold.clear()
                guide.pairs=[(mean_q,direction)]
                guide.projected_fit=True
                from held_pose_alignment import torso_width_ratio
                guide.front_torso_width_ratio=torso_width_ratio(points)
                guide.notice_until=stamp+1.2
                guide.status="Shared arms-down captured; complete side-on pose 2"
                self.geometry.pop(name,None);self.arm_orientation.pop(name,None);self.arm_pose.pop(name,None)

    def _check_proposed_fit(self, name, fit):
        pair = self.shared_pairs.get(name)
        if pair is None:
            return "Shared arms-down reference unavailable; press C"
        direction = aligned_direction(fit, {"quaternion": pair[0]})
        error = degrees_between(direction, pair[1]) if direction is not None else 180.
        if error > SHARED_ALIGNMENT_TOLERANCE_DEG:
            self.alignment_checks[name] = dict(ready=False, error_deg=float(error),
                                              status="Shared check failed; retry side pose 2")
            return f"Shared check {error:.0f} deg; retry side pose 2 (arms-down kept)"
        return None

    def alignment_ready(self, name):
        guide=self.guide.limbs[name]
        if name in self.drift_blocked:
            self.alignment_checks[name]=dict(ready=False,error_deg=None,status=self.drift_blocked[name])
            return False
        if guide.needs_shared_hold:
            self.shared_pairs.pop(name, None)
            self.verified_fits.pop(name, None)
            self.alignment_checks[name] = dict(ready=False, error_deg=None,
                                              status="IMU clock restarted; press C for new arms-down reference")
            return False
        if not guide.saved or guide.fit is None:
            return False
        key=repr(guide.fit)
        if self.verified_fits.get(name)==key:
            return True
        pair=self.shared_pairs.get(name)
        if pair is None:
            return False
        direction=aligned_direction(guide.fit,{"quaternion":pair[0]})
        error=degrees_between(direction,pair[1]) if direction is not None else 180.
        ready=error<=SHARED_ALIGNMENT_TOLERANCE_DEG
        self.alignment_checks[name]=dict(ready=ready,error_deg=float(error),
            status="Verified against validator standing hold" if ready else "Alignment mismatch; repeat side-on hold")
        if ready:
            self.verified_fits[name]=key
        else:
            # Also recover from an incompatible fit loaded from disk. Mark it
            # actionable, rather than asking for a retry that saved=True would skip.
            self.verified_fits.pop(name, None)
            guide.saved=False; guide.fit=None; guide.hold.clear()
            guide.pairs=[pair]; guide.projected_fit=True; guide.notice_until=0
            guide.status="Shared check failed; retry side pose 2 (arms-down kept)"
            self.geometry.pop(name,None);self.arm_orientation.pop(name,None);self.arm_pose.pop(name,None)
        return ready

    def calibration_status(self):
        result={}
        for name,guide in self.guide.limbs.items():
            ready=self.alignment_ready(name)
            check=self.alignment_checks.get(name,{})
            stability = (f" | axis {guide.axis_travel_deg:.0f} deg, q {guide.quaternion_rotation_deg:.0f} deg; {guide.stability_reason}"
                         if not ready and guide.axis_travel_deg is not None else "")
            result[name]=dict(ready=ready,error_deg=check.get("error_deg"),
                status=("Verified against validator standing hold" if ready else
                        (guide.status+stability) if not guide.saved else check.get("status","Waiting for validator arms-down check")))
        return result

    def _axis_evidence(self,name,fit,samples,stamp):
        key=repr(fit)
        old_key,old_time,history=self.axis_history.get(name,(key,stamp,{}))
        if key!=old_key or stamp<old_time:history={}
        for packet in samples:
            t=packet.get('host_aligned_time')
            if t is not None and packet.get('clock_ready') and 0<=stamp-t<=STABLE_WINDOW_S:
                history[t]=packet
        history={t:p for t,p in history.items() if 0<=stamp-t<=STABLE_WINDOW_S}
        self.axis_history[name]=(key,stamp,history)
        return axis_window(fit,history.values(),stamp)

    def _check_visible_axis(self,name,raw,elbow,wrist,evidence,stamp,unstable):
        """Flag persistent disagreement; never silently re-zero heading."""
        if raw is None or elbow in unstable or wrist in unstable or evidence['direction'] is None:
            self.drift_evidence.pop(name,None);return
        camera=unit(raw[wrist]-raw[elbow]);axis=evidence['direction'][:2]
        if camera is None or np.linalg.norm(axis)<.2:
            self.drift_evidence.pop(name,None);return
        angle=degrees_between(camera,unit(axis))
        self.last_metadata[wrist]['axis_camera_error_deg']=angle
        previous=self.drift_evidence.get(name)
        if angle<=45 or (previous and degrees_between(camera,previous[1])>8):
            self.drift_evidence.pop(name,None);return
        if previous is None or stamp-previous[2]>.15:
            previous=(stamp,camera,stamp)
        self.drift_evidence[name]=(previous[0],previous[1],stamp)
        if stamp-previous[0]>=.75:
            self.drift_blocked[name]="Persistent axis/camera disagreement; press C to realign"
            self.last_metadata[wrist]['drift_suspected']=True
            self.last_metadata[wrist]['alignment_verified']=False
            self.arm_orientation.pop(name,None);self.arm_pose.pop(name,None)

    def update_geometry(self, name, pixels, visible, torso_px, pose_time):
        """Keep image-space segment proportions from reliable camera frames."""
        history = self.geometry.setdefault(name, {
            "lengths": deque(maxlen=30), "upper": None, "attached": {},
            "last_pose": None,
        })
        if history["last_pose"] == pose_time:
            return history
        history["last_pose"] = pose_time
        anchor, proximal, distal, attached = LIMBS[name]
        if visible[anchor] and visible[proximal]:
            upper = (pixels[proximal] - pixels[anchor]) / torso_px
            if .12 < np.linalg.norm(upper) < 1.3:
                history["upper"] = (pose_time, upper)
        if visible[proximal] and visible[distal]:
            length = np.linalg.norm(pixels[distal] - pixels[proximal]) / torso_px
            if .12 < length < 1.3:
                history["lengths"].append(length)
        if visible[distal]:
            for index in attached:
                offset = (pixels[index] - pixels[distal]) / torso_px
                if visible[index] and np.linalg.norm(offset) < .45:
                    history["attached"][index] = offset
        return history

    def _hold_occluded_pose(self, points, occluded, pose_time):
        """Freeze accepted arm points through missing/rejected IMU updates; never feed them back."""
        for name,guide in self.guide.limbs.items():
            if name not in LIMBS:
                continue
            _,elbow,wrist,attached=LIMBS[name]
            metadata=self.last_metadata.get(wrist,{})
            cached=self.arm_pose.get(name)
            if (wrist not in occluded or not metadata.get('alignment_verified')
                    or metadata.get('decision')=='visible arm: IMU override disabled'):
                self.arm_pose.pop(name,None)
                continue
            fit_key=repr(guide.fit)
            if cached and (cached['fit']!=fit_key or pose_time<cached['pose_time']):
                self.arm_pose.pop(name,None);cached=None
            stamp=pose_time-metadata['imu_age_s'] if metadata.get('source')=='imu' else None
            if stamp is not None and (cached is None or stamp>cached['sample_time']+1e-8):
                self.arm_pose[name]=dict(fit=fit_key,pose_time=pose_time,sample_time=stamp,
                                        points={i:points[i] for i in (elbow,wrist,*attached)})
            elif cached:
                for index,point in cached['points'].items():
                    points[index]=point
                    self.last_metadata[index].update(source='held_pose',decision='occluded arm held at last accepted pose')
                metadata.update(imu_orientation_uncertain=True,imu_held=True,
                                imu_orientation_age_s=pose_time-cached['sample_time'],
                                imu_prediction_model='frozen pose; awaiting accepted IMU sample')
        return points

    def apply_imu_correction(self, name, reason, points, pixels, torso_px, correction, sample, *, stable=False, direction_override=None):
        origin, camera_direction, image_direction, history = correction
        _, proximal, distal, _ = LIMBS[name]
        metadata = self.last_metadata[distal]
        metadata.update(reason=reason, imu_stable=stable)
        if sample is None:
            metadata["decision"] = "no synchronized IMU sample"
            return
        guide = self.guide.limbs[name]
        direction = direction_override if direction_override is not None else aligned_direction(guide.fit, sample)
        if direction is None or np.linalg.norm(direction[:2]) < .10:
            metadata["decision"] = "invalid or nearly depth-only IMU direction"
            return

        _, proximal, distal, _ = LIMBS[name]
        length = float(np.percentile(history["lengths"], 85)) * torso_px
        tip = origin + length * direction[:2]
        unconstrained_tip=tip.copy()
        if reason == "occluded wrist":
            raw=self._raw_points
            torso=raw if raw is not None and raw.shape == (33,2) else pixels
            preferred_x=(raw[distal,0] if raw is not None and raw.shape == (33,2)
                         and inside_torso(torso,raw[distal]) else tip[0])
            constrained=constrain_occluded_horizontal(torso,origin,tip,length,preferred_x)
            if constrained is None:
                metadata.update(source="uncertain",decision="IMU vertical position has no reachable torso placement",
                                unconstrained_imu_tip=unconstrained_tip.tolist())
                return
            tip=constrained
            metadata.update(vertical_source="imu",horizontal_source="occlusion envelope",
                            horizontal_hint="raw wrist" if preferred_x != unconstrained_tip[0] else "IMU candidate",
                            unconstrained_imu_tip=unconstrained_tip.tolist(),
                            horizontal_adjustment_px=float(tip[0]-unconstrained_tip[0]),
                            vertical_adjustment_px=float(tip[1]-unconstrained_tip[1]),
                            vertical_envelope_limited=bool(abs(tip[1]-unconstrained_tip[1])>1e-6))
        drawn_origin = np.rint(origin)
        drawn_tip = np.rint(tip)
        drawn_direction = unit(drawn_tip - drawn_origin)
        # A small spatial angle can still swing a foreshortened limb in the image.
        angle = degrees_between(image_direction, unit(direction[:2]))
        metadata.update(camera_imu_angle_deg=angle, imu_direction=direction.tolist(),
                        origin=origin.tolist(), candidate_tip=tip.tolist(), segment_length_px=length,
                        imu_age_s=self._pose_time - sample["host_aligned_time"])
        if (drawn_direction is None or (not stable and (
                degrees_between(camera_direction, direction) > FUSION_MAX_ANGLE_DEG
                or degrees_between(image_direction, drawn_direction) > FUSION_MAX_ANGLE_DEG))):
            metadata["decision"] = "camera agreement required: IMU not stable"
            return
        if (not np.all(np.isfinite(tip)) or length <= 0
                or np.linalg.norm(tip - origin) > 1.5 * np.median(history["lengths"]) * torso_px):
            metadata["decision"] = "reconstructed segment exceeds geometry limit"
            return
        metadata["decision"] = "applied stable IMU override" if stable else "applied synchronized IMU correction"

        if not np.array_equal(drawn_origin, pixels[proximal]):
            points[proximal] = tuple(int(v) for v in drawn_origin)
            self.last_metadata[proximal].update(source="predicted_proximal", decision="recent shoulder-to-elbow offset used", reason=reason)
        points[distal] = tuple(int(v) for v in drawn_tip)
        self.last_metadata[distal].update(source="imu", limb=name, reason=reason)
        for index, offset in history["attached"].items():
            points[index] = tuple(int(v) for v in np.rint(tip + torso_px * offset))
            self.last_metadata[index]["source"] = "imu_attached"

    def fuse(self, camera_points, landmarks, world_landmarks, imu_samples,
             capture_time, image_size, *, unstable_joints=None, pose_time=None, wait_for_imu=False,
             occluded_wrists=(), reliable_joints=None, raw_points=None):
        points = list(camera_points) if camera_points is not None else None
        pose_time = capture_time if pose_time is None else pose_time
        self._pose_time = pose_time
        self._raw_points = np.asarray(raw_points, dtype=float) if raw_points is not None else None
        occluded_wrists = set(occluded_wrists)
        reliable_joints = set(reliable_joints) if reliable_joints is not None else None
        unstable = set() if unstable_joints is None else set(unstable_joints)
        self.last_metadata = {i: {"source": "camera", "confidence":
            float(getattr(lm, "visibility", 0.) or 0.),
            "presence": float(getattr(lm, "presence", 1.) or 0.),
            "decision": "camera retained" if self.enabled else "fusion disabled"}
            for i, lm in enumerate(landmarks)} if landmarks is not None else {}
        xyz = world_points(world_landmarks) if self.enabled else None
        if self.enabled:
            self.guide.update(pose_time, capture_time, landmarks, xyz, imu_samples or {}, unstable,
                              image_points=points)
        if (points is None or len(points) < 33 or not self.enabled or landmarks is None
                or len(landmarks) < 33 or image_size is None):
            for state in self.modes.values():
                state.update(mode="camera", pending_mode="camera", mode_frames=0)
            self.geometry.clear()
            self.arm_orientation.clear();self.arm_pose.clear()
            self.axis_history.clear();self.drift_evidence.clear()
            return points

        for name, (_, prox, distal, _) in LIMBS.items():
            state = self.modes[name]
            visibility_prox = float(getattr(landmarks[prox], "visibility", 0) or 0)
            visibility_distal = float(getattr(landmarks[distal], "visibility", 0) or 0)

            next_mode = state["mode"]
            if name.endswith("_forearm"):
                if visibility_prox < OCCLUSION_PROX_THRESHOLD_ARM or visibility_distal < OCCLUSION_DIST_THRESHOLD_ARM:
                    next_mode = "occlusion"
                else:
                    next_mode = "camera"
            else:
                if visibility_prox < OCCLUSION_PROX_THRESHOLD_LEG or visibility_distal < OCCLUSION_DIST_THRESHOLD_LEG:
                    next_mode = "occlusion"
                else:
                    next_mode = "camera"
            if next_mode != state["pending_mode"]:
                state["pending_mode"] = next_mode
                state["mode_frames"] = 0
            state["mode_frames"] += 1
            required_frames = EXIT_FRAMES if next_mode == "camera" else ENTER_FRAMES
            if next_mode != state["mode"] and state["mode_frames"] >= required_frames:
                state["mode"] = next_mode

        if not 0 <= capture_time - pose_time <= MAX_PAIR_AGE_S:
            for metadata in self.last_metadata.values(): metadata["decision"] = "pose timestamp stale or invalid"
            return points

        pixels = np.asarray(camera_points[:33], dtype=float)
        if pixels.shape != (33, 2):
            return points
        visible = [visible_joint(i, landmarks, pixels, image_size, unstable) for i in range(33)]
        for name, (_, proximal, _, _) in LIMBS.items():
            threshold = OCCLUSION_PROX_THRESHOLD_ARM if name.endswith("_forearm") else OCCLUSION_PROX_THRESHOLD_LEG
            visible[proximal] = visible_joint(proximal, landmarks, pixels, image_size, unstable, threshold)
        torso_lengths = []
        for shoulder, hip in ((11, 23), (12, 24)):
            if visible[shoulder] and visible[hip]:
                length = np.linalg.norm(pixels[hip] - pixels[shoulder])
                if length >= 8:
                    torso_lengths.append(length)
        if not torso_lengths:
            for metadata in self.last_metadata.values(): metadata["decision"] = "no reliable torso scale"
            return points
        torso_px = float(np.mean(torso_lengths))

        corrections = {}
        stable_matches = {}
        for name, (_, proximal, distal, _) in LIMBS.items():
            for index in (proximal, distal):
                self.last_metadata[index]["mode"] = self.modes[name]["mode"]
                if name not in self.guide.limbs:
                    self.last_metadata[index]["decision"] = "limb not configured for fusion"
        for name, guide in self.guide.limbs.items():
            if name not in LIMBS:
                continue
            anchor, proximal, distal, _ = LIMBS[name]
            metadata = self.last_metadata[distal]
            metadata["mode"] = self.modes[name]["mode"]
            ready = self.alignment_ready(name)
            metadata["alignment_verified"] = ready
            metadata["alignment_error_deg"] = self.alignment_checks.get(name,{}).get("error_deg")
            evidence=(self._axis_evidence(name,guide.fit,(imu_samples or {}).get(name,()),pose_time)
                      if ready else dict(mode="unverified",samples=0,sample=None,direction=None))
            metadata['axis_stability']={key:value for key,value in evidence.items() if key not in ('sample','direction')}
            if name.endswith("_forearm") and all(
                    visible_joint(index, landmarks, pixels, image_size, set())
                    for index in (proximal, distal)):
                # Visibility is independent of validator jump flags. Keep its
                # approved result even when a visible camera point was rejected.
                self._check_visible_axis(name,self._raw_points,proximal,distal,evidence,pose_time,unstable)
                self.arm_orientation.pop(name, None);self.arm_pose.pop(name,None)
                self.update_geometry(name, pixels, visible, torso_px, pose_time)
                metadata["decision"] = "visible arm: IMU override disabled"
                continue
            if not ready:
                metadata["decision"] = "fusion alignment unverified; IMU override blocked"
                continue
            stable_sample = stable_imu_sample(guide.fit, (imu_samples or {}).get(name, ()), pose_time)
            metadata["imu_stable"] = stable_sample is not None
            stable_matches[name] = stable_sample
            image_ray = unit(pixels[distal] - pixels[proximal])
            stable_direction = aligned_direction(guide.fit, stable_sample) if stable_sample else None
            disagreement = (stable_direction is not None and image_ray is not None
                            and np.linalg.norm(stable_direction[:2]) >= .1
                            and degrees_between(image_ray, unit(stable_direction[:2])) > 15)
            learning_visible = list(visible)
            if disagreement:
                learning_visible[distal] = False
            history = self.update_geometry(name, pixels, learning_visible, torso_px, pose_time)
            if unstable_joints is None:
                continue
            if distal in occluded_wrists:
                reason = "occluded wrist"
            elif unstable.intersection(LIMB_JOINTS[name]):
                reason = "jitter"
            elif self.modes[name]["mode"] == "occlusion":
                reason = "occlusion"
            elif disagreement:
                reason = "stable IMU disagrees with camera direction"
            else:
                metadata["decision"] = "camera retained: no correction needed"
                continue
            metadata["reason"] = reason
            wrist_occluded = distal in occluded_wrists
            if wrist_occluded:
                metadata["source"] = "uncertain"
            if not guide.saved or guide.fit is None or not history["lengths"] or (xyz is None and stable_sample is None and not wrist_occluded):
                metadata["decision"] = "missing alignment, trusted length, or orientation evidence"
                continue
            anchor, proximal, distal, _ = LIMBS[name]
            camera_direction = unit(xyz[distal] - xyz[proximal]) if xyz is not None else (stable_direction if stable_direction is not None else np.array([1.,0.,0.]))
            image_direction = unit(pixels[distal] - pixels[proximal])
            if wrist_occluded:
                camera_direction = camera_direction if camera_direction is not None else np.array([1.,0.,0.])
                image_direction = image_direction if image_direction is not None else np.array([1.,0.])
            if camera_direction is None or image_direction is None:
                continue
            origin = pixels[proximal]
            validated_anchor = (wrist_occluded and reliable_joints is not None and proximal in reliable_joints)
            if wrist_occluded and reliable_joints is not None and not validated_anchor:
                metadata["decision"] = "occluded wrist uncertain: validator rejected elbow anchor"
                continue
            if not visible[proximal] and not validated_anchor:
                upper = history["upper"]
                if (not visible[anchor] or upper is None
                        or not 0 <= pose_time - upper[0] <= MAX_UPPER_SEGMENT_AGE_S):
                    metadata["decision"] = "no reliable proximal anchor"
                    continue
                origin = pixels[anchor] + torso_px * upper[1]
            corrections[name] = (reason, (origin, camera_direction, image_direction, history))

        if not corrections:
            return self._hold_occluded_pose(points,occluded_wrists,pose_time)

        if wait_for_imu:
            deadline = min(time.monotonic() + FUSION_MAX_WAIT_S, pose_time + MAX_PAIR_AGE_S)
            matches = wait_for_imu_samples(corrections, pose_time, deadline=deadline,
                                           max_delta_s=FUSION_MAX_IMU_SKEW_S,
                                           target_delta_s=FUSION_TARGET_IMU_SKEW_S)
        else:
            matches = {name: closest_imu_sample((imu_samples or {}).get(name, ()),
                                                pose_time, FUSION_MAX_IMU_SKEW_S)
                       for name in corrections}
        for name, (reason, correction) in corrections.items():
            distal = LIMBS[name][2]
            if distal in occluded_wrists:
                guide = self.guide.limbs[name]
                evidence=self._axis_evidence(name,guide.fit,(imu_samples or {}).get(name,()),pose_time)
                previous=self.arm_orientation.get(name)
                if (evidence['mode']=='insufficient' and previous
                        and previous[3]==repr(guide.fit) and 0<=pose_time-previous[0]<=.5):
                    history=self.axis_history.get(name,(None,None,{}))[2]
                    short=axis_window(guide.fit,history.values(),pose_time,min_span=.02)
                    if (short['mode']=='stable' and short['sample']['host_aligned_time']>previous[0]
                            and degrees_between(short['direction'],previous[2])<=STABLE_ANGLE_DEG):
                        evidence=short
                        evidence['short_batch_accepted']=True
                candidates=[]
                if evidence['mode'] in ('stable','moving'):
                    candidates=[(evidence['sample']['host_aligned_time'],evidence['sample'],evidence['direction'])]
                self.last_metadata[distal]['axis_stability']={key:value for key,value in evidence.items() if key not in ('sample','direction')}
                held = self.arm_orientation.get(name)
                fit_key = repr(guide.fit)
                if held and (held[3] != fit_key or pose_time < held[0]):
                    held = None
                    self.arm_orientation.pop(name, None);self.arm_pose.pop(name,None)
                if candidates:
                    # Count each packet once; retaining a direction never renews its age.
                    stamp, sample, direction = max(candidates, key=lambda entry: entry[0])
                    if held is None or stamp > held[0]:
                        held = (stamp, sample, direction, fit_key, evidence["mode"])
                        self.arm_orientation[name] = held
                metadata = self.last_metadata[distal]
                horizon=(OCCLUDED_STEADY_HOLD_S if held and held[4] == "stable"
                         else OCCLUDED_MOVING_HOLD_S)
                if evidence['mode'] in ('moving','unstable'):
                    horizon=min(horizon,OCCLUDED_MOVING_HOLD_S)
                metadata['imu_prediction_horizon_s']=horizon
                if held is None or not 0 <= pose_time - held[0] <= horizon:
                    # Preserve the accepted pose and timestamp for an explicit stale hold.
                    metadata.update(source="uncertain", decision="occluded wrist uncertain: IMU orientation unavailable or expired")
                    continue
                metadata.update(imu_held=not candidates, imu_orientation_age_s=pose_time-held[0],
                                imu_gap_prediction=pose_time-held[0]>STABLE_MAX_AGE_S,
                                imu_orientation_uncertain=not candidates or pose_time-held[0]>STABLE_MAX_AGE_S,
                                imu_hold_age_fraction=(pose_time-held[0])/horizon,
                                imu_last_accepted_axis_mode=held[4],
                                imu_prediction_model="constant orientation",
                                imu_prediction_horizon_s=horizon,
                                elbow_anchor="validator" if reliable_joints is not None else "camera/history")
                self.apply_imu_correction(name, reason, points, pixels, torso_px, correction,
                                          held[1], stable=True, direction_override=held[2])
                continue
            self.arm_orientation.pop(name, None);self.arm_pose.pop(name,None)
            self.apply_imu_correction(name, reason, points, pixels, torso_px, correction,
                                      stable_matches.get(name) or matches.get(name),
                                      stable=stable_matches.get(name) is not None)

        return self._hold_occluded_pose(points,occluded_wrists,pose_time)



_VALIDATED_UNSET = object()
_default_engine = LimbFusion(enabled=True)


def enable_fusion(enabled=True):
    _default_engine.enabled = bool(enabled)
    print(f"[fusion] correction {'enabled' if enabled else 'disabled'}")
    if enabled:
        print("[fusion] Face the camera for guided alignment; press C to recalibrate.")
        return _default_engine.guide


def save_fusion_calibration():
    """Each validated limb is saved immediately by the guide."""


def update_fusion_calibration(landmarks, world_landmarks, imu_samples, pose_time,
                              frame_time, image_points):
    """Alignment can advance before the validator finishes its own sweeps."""
    if _default_engine.enabled:
        _default_engine.guide.update(pose_time, frame_time, landmarks,
                                     world_points(world_landmarks), imu_samples or {}, set(),
                                     image_points=image_points)


def sync_fusion_standing_hold(hold):
    _default_engine.accept_standing_hold(hold)


def fusion_needs_standing_reference():
    """Request the common calibration flow after a sensor clock reset."""
    return _default_engine.enabled and any(
        guide.needs_shared_hold for guide in _default_engine.guide.limbs.values())


def fusion_calibration_status():
    return _default_engine.calibration_status()


def draw_fusion_calibration(frame, now):
    """Show all unfinished limb holds without changing recorded camera frames."""
    if _default_engine.enabled and any(not guide.saved for guide in _default_engine.guide.limbs.values()):
        return _default_engine.guide.draw(frame, now)
    return frame


def restart_fusion_calibration():
    _default_engine.guide.restart()
    _default_engine.shared_hold_time=None
    _default_engine.shared_pairs.clear()
    _default_engine.verified_fits.clear()
    _default_engine.alignment_checks.clear()
    _default_engine.geometry.clear()
    _default_engine.arm_orientation.clear();_default_engine.arm_pose.clear()
    _default_engine.axis_history.clear()
    _default_engine.drift_evidence.clear()
    _default_engine.drift_blocked.clear()
    for state in _default_engine.modes.values():
        state.update(mode="camera", pending_mode="camera", mode_frames=0)


def fusion_metadata():
    return _default_engine.last_metadata


def fuse_pose(camera_points, camera_landmarks, sensor_snapshot, frame_time,
              *, world_landmarks=None, image_size=None, imu_samples=None,
              unstable_joints=None, pose_time=None, wait_for_imu=False,
              validated_points=_VALIDATED_UNSET, occluded_wrists=(), reliable_joints=None):
    """Fuse approved image points when supplied; None means no approved pose.

    Raw landmarks/world landmarks retain visibility and orientation information.
    Legacy callers without validated_points retain their existing behavior.
    Fusion output must not be fed back as camera measurements to the validator.
    """
    selected = camera_points if validated_points is _VALIDATED_UNSET else validated_points
    return _default_engine.fuse(selected, camera_landmarks, world_landmarks,
                                imu_samples, frame_time, image_size,
                                unstable_joints=unstable_joints, pose_time=pose_time,
                                wait_for_imu=wait_for_imu, occluded_wrists=occluded_wrists,
                                reliable_joints=reliable_joints, raw_points=camera_points)
