import cv2
import numpy as np
from collections import deque
from math import exp
from pathlib import Path
from queue import Queue, Empty
import shutil
import subprocess
import threading

from pose_motion import calculate_angle


AUDIO_DIR = Path(__file__).resolve().parent / "audio"
# Match the displayed instruction: the existing knee condition IDs are reversed.
CONDITION_AUDIO = {
    "EXTEND ARMS": "extend-arms.wav",
    "DROP LEFT KNEE": "drop-left-knee.wav",
    "DROP RIGHT KNEE": "drop-right-knee.wav",
    "SHIFT WEIGHT LEFT": "shift-left.wav",
    "SHIFT WEIGHT RIGHT": "shift-right.wav",
    "PUSH WITH LEGS, NOT ARMS": "push-with-legs-not-arms.wav",
    "MOVE LEGS FIRST": "move-legs-first.wav",
    "FLAG FOOT": "flag-foot.wav",
}


def _play_condition_audio(queue, player):
    """Serialize cues off the camera thread so instructions do not overlap."""
    while True:
        path = queue.get()
        try:
            subprocess.run([player, str(path)], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Condition audio failed ({path.name}): {exc}")
        finally:
            queue.task_done()

# ============================================================
# CONDITION SETTINGS
# ============================================================

ELBOW_THRESHOLD = 90
ELBOW_DURATION = 3.0

ARM_REACH_DURATION = 3.0
INACTIVE_DURATION = 3.0

HIP_KNEE_MARGIN = 20.0
WEIGHT_OFF_DURATION = 1.0

LEG_DOMINANCE_DURATION = 1.0     # seconds

SEMG_UNKNOWN_DURATION = 1.0

CALF_SUPPORT_EMG_THRESHOLD = 50
CALF_PUSH_EMG_THRESHOLD = 200

PULL_REPEAT_WINDOW = 10.0
PULL_REPEAT_THRESHOLD = 4

FOREARM_ON_DURATION = 0.2
FOREARM_OFF_DURATION = 0.2

PULL_BEFORE_PUSH_WINDOW = 1.0  # seconds
CALF_PUSH_VETO_WINDOW = 2.0  # seconds

# Waist IMU 3 recordings. Y carries the swing reversals, and X is
# approximately vertical in the recorded mounting.
BARN_DOOR_ACCEL_AXIS = 1  # Y in the recorded waist mounting
BARN_DOOR_TURN_AXIS = 0  # X in the recorded waist mounting
BARN_DOOR_ACCEL_THRESHOLD = 2.0  # m/s² relative to the running baseline
BARN_DOOR_MAX_OFF_AXIS_ACCEL_RATIO = 1.15  # each other axis's RMS relative to Y
BARN_DOOR_WEAK_TURN_MAX_OFF_AXIS_RATIO = 1.35  # X/Z combined RMS relative to Y
BARN_DOOR_MIN_TURN_DEG = 16.0
BARN_DOOR_STRONG_TURN_DEG = 35.0
BARN_DOOR_MIN_TURN_AXIS_RATIO = 1.7
BARN_DOOR_TURN_LOOKBACK_S = 0.30
BARN_DOOR_SMOOTH_S = 0.024
BARN_DOOR_BASELINE_S = 0.8
BARN_DOOR_MIN_PULSE_S = 0.019  # about three consecutive samples at 100 Hz
BARN_DOOR_REVERSAL_S = (0.12, 0.85)
BARN_DOOR_MAX_SAMPLE_GAP_S = 0.15
BARN_DOOR_MAX_SAMPLE_AGE_S = 0.5
BARN_DOOR_REPEAT_S = 0.85
BARN_DOOR_MESSAGE_S = 1.5

# ============================================================
# HELPERS
# ============================================================

# determine whether arm is up or down
def arm_direction(elbow, wrist):
    dx = wrist[0] - elbow[0]
    dy = wrist[1] - elbow[1]

    if abs(dx) > abs(dy):
        return "T POSE"
    elif dy < 0:
        return "UP"
    else:
        return "DOWN"

# determine whether arm is reaching
def arm_reach(shoulder_primary, shoulder_secondary, elbow, wrist):
    if (shoulder_primary[1] > elbow[1] and elbow[1] > wrist[1] and abs(wrist[0] - shoulder_primary[0]) > abs(wrist[0] - shoulder_secondary[0])):
        return "REACHING"
    else:
        return "NO REACH" 

# determine if hip is within margin of knee
def hip_knee_pos(hip, knee):
    if (abs(hip[0] - knee[0]) > HIP_KNEE_MARGIN):
        return "NO SUPPORT"
    else:
        return "SUPPORT"

# Thresholds are ADC RMS counts above each channel's quiet level.
EMG_BASELINE_SECONDS = 2.0
EMG_HISTORY_SECONDS = 60.0
EMG_ON_CONFIRM_SECONDS = .15
EMG_OFF_CONFIRM_SECONDS = .25
EMG_RELEASE_RATIO = .65
CALIBRATED_EMG_ACTIVATION_RATIO = .80
CALIBRATED_CALF_PUSH_RATIO = 1.50
EMG_BACKGROUND_RECOVERY_SECONDS = 2.0
ARM_BACKGROUND_RECOVERY_MAX_RMS = 20.0
ARM_EMG_MIN_RISE = 3.0
CALF_SUPPORT_MIN_RISE = 8.0
CALF_PUSH_MIN_RISE = 25.0


class EMGActivation:
    """Robust quiet reference, hysteresis and time confirmation per wearable."""
    def __init__(self, calf=False):
        self.calf = calf
        self.history = deque()
        self.baseline = None
        self.noise = 0.
        self.state = "UNKNOWN"
        self.pending = None
        self.pending_since = None
        self.last_seen = None
        self.level = 0.
        self.on = self.push = None
        self.quiet_dc = None
        self.last_quality_sample = None
        self.background_window = deque()
        self.recent_peak = deque()
        self.quality_status = "waiting for background"

    def update(self, value, now, quality=None, *, calibrated=None):
        if quality is not None and quality.get("status") != "ok":
            self.state = "UNKNOWN"
            self.pending = self.pending_since = None
            self.background_window.clear()
            self.quality_status = quality.get("status", "unreliable signal")
            return self.state
        if value is None or not np.isfinite(value) or value < 0:
            if self.last_seen is None or now - self.last_seen >= SEMG_UNKNOWN_DURATION:
                self.state = "UNKNOWN"
                self.pending = self.pending_since = None
            return self.state
        if self.last_seen is not None and now - self.last_seen >= SEMG_UNKNOWN_DURATION:
            self.state = "UNKNOWN"
            self.pending = self.pending_since = None
        self.last_seen = now
        if quality is not None:
            stamp = quality.get("sample_time")
            if stamp is not None and stamp == self.last_quality_sample:
                return self.state
            self.last_quality_sample = stamp
        dc = quality.get("dc") if quality else None
        if dc is not None and not np.isfinite(dc):
            dc = None
        self.quality_status = "ok"
        if calibrated is not None:
            self.on = calibrated * CALIBRATED_EMG_ACTIVATION_RATIO
            self.push = calibrated * CALIBRATED_CALF_PUSH_RATIO if self.calf else None
            self.level = value / calibrated
            return self._classify(value, now, 0.)
        # Bound work independently of camera FPS; do not weight high-FPS periods more.
        if not self.history or now - self.history[-1][0] >= .09:
            self.history.append((now, float(value)))
        while self.history and now - self.history[0][0] > EMG_HISTORY_SECONDS:
            self.history.popleft()
        values = np.array([v for _, v in self.history])
        if self.baseline is None and (len(values) < 10 or now - self.history[0][0] < EMG_BASELINE_SECONDS):
            return "UNKNOWN"
        quiet = values[values <= np.percentile(values, 40)]
        baseline = float(np.median(quiet))
        noise = float(1.4826 * np.median(np.abs(quiet - baseline)))
        # A sustained contraction must not become the new quiet reference.
        if self.baseline is None or baseline < self.baseline:
            self.baseline, self.noise = baseline, noise
        if self.quiet_dc is None and dc is not None:
            self.quiet_dc = dc
        # An elevated RMS alone cannot distinguish a held contraction from a
        # changed electrode background. Require a DC shift, a preceding strong
        # burst, a small residual envelope, and two seconds of stable new data.
        self.recent_peak.append((now, value))
        while self.recent_peak and now - self.recent_peak[0][0] > 8.:
            self.recent_peak.popleft()
        changed_background = (not self.calf and dc is not None and self.quiet_dc is not None
            and abs(dc - self.quiet_dc) >= max(10., .05 * abs(self.quiet_dc))
            and self.baseline + ARM_EMG_MIN_RISE < value <= ARM_BACKGROUND_RECOVERY_MAX_RMS
            and max(v for _, v in self.recent_peak) >= max(50., 5 * value))
        if changed_background:
            if self.background_window and now - self.background_window[-1][0] > .35:
                self.background_window.clear()
            self.background_window.append((now, value, dc))
            while self.background_window and now - self.background_window[0][0] > EMG_BACKGROUND_RECOVERY_SECONDS + .2:
                self.background_window.popleft()
            self.state = "UNKNOWN"
            self.pending = self.pending_since = None
            self.quality_status = "checking changed electrode background"
            if (len(self.background_window) < 10
                    or now - self.background_window[0][0] < EMG_BACKGROUND_RECOVERY_SECONDS):
                return self.state
            background = np.array([v for _, v, _ in self.background_window])
            dcs = np.array([d for _, _, d in self.background_window])
            candidate = float(np.median(background))
            if (np.ptp(np.percentile(background, [10, 90])) > max(3., .5 * candidate)
                    or np.ptp(np.percentile(dcs, [10, 90])) > max(15., .15 * abs(float(np.median(dcs))))):
                return self.state
            self.baseline = candidate
            self.noise = float(1.4826 * np.median(abs(background - candidate)))
            self.quiet_dc = float(np.median(dcs))
            # Old quiet samples would otherwise undo the recovered reference.
            self.history.clear()
            self.history.extend((t, v) for t, v, _ in self.background_window)
            self.background_window.clear()
            self.quality_status = "background recovered"
        else:
            self.background_window.clear()
        minimum = CALF_SUPPORT_MIN_RISE if self.calf else ARM_EMG_MIN_RISE
        rise = max(minimum, self.baseline * (.35 if self.calf else .75), 4 * self.noise)
        self.on = self.baseline + rise
        self.push = self.baseline + max(CALF_PUSH_MIN_RISE, self.baseline * .8, 2.5 * rise)
        self.level = max(0., (value - self.baseline) / rise)
        return self._classify(value, now, self.baseline)

    def _classify(self, value, now, baseline):
        active = self.state in ("TRUE", "SUPPORT", "PUSH")
        on = baseline + (self.on - baseline) * (EMG_RELEASE_RATIO if active else 1.)
        if self.calf:
            push = baseline + (self.push - baseline) * (EMG_RELEASE_RATIO if self.state == "PUSH" else 1.)
            target = "PUSH" if value >= push else "SUPPORT" if value >= on else "FALSE"
        else:
            target = "TRUE" if value >= on else "FALSE"
        if target == self.state:
            self.pending = self.pending_since = None
        elif target != self.pending:
            self.pending, self.pending_since = target, now
        elif now - self.pending_since >= (EMG_OFF_CONFIRM_SECONDS if target == "FALSE" or self.state == "PUSH" and target == "SUPPORT" else EMG_ON_CONFIRM_SECONDS):
            self.state = target
            self.pending = self.pending_since = None
        return self.state


# ============================================================
# CONDITION DETECTOR
# ============================================================

class ConditionDetector:

    def __init__(self, *, feedback_enabled=True):
        self.feedback_enabled = feedback_enabled
        self.calibrated_emg = {}
        self.audio_queue = Queue()
        self.audio_thread = None
        self.audio_player = None
        self.audio_checked = False
        self._suspended = False
        self.reset_state()

    def reset_state(self):
        """Clear condition timers, counts, learned scales and queued cues."""
        while True:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.task_done()
            except Empty:
                break
        self.left_bent_start = None
        self.right_bent_start = None

        self.last_left_arm = None
        self.last_right_arm = None

        self.left_arm_reach_start = None
        self.right_arm_reach_start = None

        self.last_left_arm_state = None
        self.last_right_arm_state = None

        self.last_left_leg_state = None
        self.last_right_leg_state = None

        self.left_leg_weight_start = None
        self.right_leg_weight_start = None

        self.dominant_leg = None
        self.dominant_start = None

        self.arm_emg_max = dict.fromkeys(("left", "right"))
        self.arm_inactive_start = dict.fromkeys(("left", "right"))
        self.emg_last_seen = {}
        self.activation = {}
        self.emg_channels = {f"{side}_{limb}": EMGActivation(calf=limb == "calf")
                             for side in ("left", "right") for limb in ("forearm", "calf")}

        self.last_upward_tilt = float("-inf")
        self.last_calf_push = float("-inf")
        self.last_arm_activation = dict.fromkeys(("left", "right"), float("-inf"))
        self.repeated_pull = {
            side: dict(events=deque(), active=False, true_since=None, false_since=None)
            for side in ("left", "right")
        }

        self.previous_conditions = set()
        self.barn_door_last_sample = None  # (host receipt time, device time)
        self.barn_door_pose_lost_at = float("-inf")
        self.barn_door_baseline = np.zeros(3)
        self.barn_door_smoothed = np.zeros(3)
        self.barn_door_motion = deque()
        self.barn_door_pulse_direction = 0
        self.barn_door_pulse_start = 0.0
        self.barn_door_pulse_confirmed = False
        self.barn_door_previous_pulse = None
        self.barn_door_last_event = float("-inf")

    def _queue_audio(self, condition):
        filename = CONDITION_AUDIO.get(condition["message"])
        if filename is None:
            return
        if not self.audio_checked:
            self.audio_player = shutil.which("pw-play") or shutil.which("paplay")
            self.audio_checked = True
            if self.audio_player is None:
                print("Condition audio disabled: install pipewire-bin or pulseaudio-utils.")
        if self.audio_player is None:
            return
        path = AUDIO_DIR / filename
        if not path.is_file():
            print(f"Condition audio file missing: {path}")
            return
        if self.audio_thread is None:
            self.audio_thread = threading.Thread(
                target=_play_condition_audio,
                args=(self.audio_queue, self.audio_player),
                daemon=True,
            )
            self.audio_thread.start()
        self.audio_queue.put(path)

    def _barn_door_motion_matches(self, first_pulse_time):
        """Check the acceleration axes and relative rotation over the swing."""
        start = first_pulse_time - BARN_DOOR_TURN_LOOKBACK_S
        window = [(accel, quat) for time, accel, quat in self.barn_door_motion if time >= start]
        acceleration, quaternions = map(np.asarray, zip(*window))
        rms = np.sqrt(np.mean(acceleration ** 2, axis=0))
        lateral = rms[BARN_DOOR_ACCEL_AXIS]
        off_axis = np.delete(rms, BARN_DOOR_ACCEL_AXIS)
        if max(off_axis) > BARN_DOOR_MAX_OFF_AXIS_ACCEL_RATIO * lateral:
            return False

        # Relative quaternions express the turn in the waist's starting frame.
        # This uses short-term rotation and needs no absolute compass heading.
        w, xyz = quaternions[:, 0], quaternions[:, 1:]
        w0, v0 = w[0], xyz[0]
        relative_w = w0 * w + xyz @ v0
        relative_xyz = w0 * xyz - w[:, None] * v0 - np.cross(v0, xyz)
        twist = np.unwrap(2 * np.arctan2(relative_xyz, relative_w[:, None]), axis=0)
        turn = np.degrees(np.ptp(twist, axis=0))
        waist_turn = turn[BARN_DOOR_TURN_AXIS]
        other_turn = np.linalg.norm(np.delete(turn, BARN_DOOR_TURN_AXIS))
        # Smaller turns need a cleaner lateral signal to distinguish them
        # from translation that happens to include some waist rotation.
        if (waist_turn < BARN_DOOR_STRONG_TURN_DEG
                and np.linalg.norm(off_axis) > BARN_DOOR_WEAK_TURN_MAX_OFF_AXIS_RATIO * lateral):
            return False
        return (waist_turn >= BARN_DOOR_MIN_TURN_DEG
                and waist_turn >= BARN_DOOR_MIN_TURN_AXIS_RATIO * other_turn)

    def check_barn_door(self, waist_samples, now, results):
        arm_active = "TRUE" in (results["left_arm_activation"], results["right_arm_activation"])
        """Detect a lateral acceleration reversal while the waist turns."""
        for sample in waist_samples:
            received = sample["received_monotonic"]
            device_time = sample["device_timestamp_us"] / 1_000_000
            marker = (received, device_time)
            previous = self.barn_door_last_sample
            if (received <= self.barn_door_pose_lost_at
                    or not 0 <= now - received <= BARN_DOOR_MAX_SAMPLE_AGE_S
                    or (previous is not None and marker <= previous)):
                continue
            accel = np.asarray(sample.get("accel", ()), dtype=float)
            quat = np.asarray(sample.get("quaternion", ()), dtype=float)
            if (accel.shape != (3,) or not np.all(np.isfinite(accel))
                    or quat.shape != (4,) or not 0.8 <= np.linalg.norm(quat) <= 1.2):
                continue
            self.barn_door_last_sample = marker
            dt = 0.0 if previous is None else device_time - previous[1]
            if not 0 < dt <= BARN_DOOR_MAX_SAMPLE_GAP_S:
                self.barn_door_baseline = accel.copy()
                self.barn_door_smoothed = accel.copy()
                self.barn_door_pulse_direction = 0
                self.barn_door_previous_pulse = None
                self.barn_door_motion.clear()
                continue

            self.barn_door_baseline += (
                (1 - exp(-dt / BARN_DOOR_BASELINE_S)) * (accel - self.barn_door_baseline)
            )
            self.barn_door_smoothed += (
                (1 - exp(-dt / BARN_DOOR_SMOOTH_S)) * (accel - self.barn_door_smoothed)
            )
            motion = self.barn_door_smoothed - self.barn_door_baseline
            self.barn_door_motion.append((device_time, motion, quat))
            oldest = device_time - BARN_DOOR_REVERSAL_S[1] - BARN_DOOR_TURN_LOOKBACK_S
            while self.barn_door_motion[0][0] < oldest:
                self.barn_door_motion.popleft()
            swing = motion[BARN_DOOR_ACCEL_AXIS]
            direction = int(swing >= BARN_DOOR_ACCEL_THRESHOLD) - int(swing <= -BARN_DOOR_ACCEL_THRESHOLD)
            if direction != self.barn_door_pulse_direction:
                self.barn_door_pulse_direction = direction
                self.barn_door_pulse_start = device_time
                self.barn_door_pulse_confirmed = False
            if (direction == 0 or self.barn_door_pulse_confirmed
                    or device_time - self.barn_door_pulse_start < BARN_DOOR_MIN_PULSE_S):
                continue

            self.barn_door_pulse_confirmed = True
            previous_pulse = self.barn_door_previous_pulse
            if previous_pulse is not None:
                previous_direction, previous_time = previous_pulse
                min_reversal, max_reversal = BARN_DOOR_REVERSAL_S
                reversal_time = device_time - previous_time
                if (direction != previous_direction and min_reversal <= reversal_time <= max_reversal
                        and self._barn_door_motion_matches(previous_time)):
                    if arm_active and received - self.barn_door_last_event >= BARN_DOOR_REPEAT_S:
                        self.barn_door_last_event = received
                    self.barn_door_previous_pulse = None
                    continue
            self.barn_door_previous_pulse = (direction, device_time)

        if arm_active and now - self.barn_door_last_event < BARN_DOOR_MESSAGE_S:
            results["active_conditions"].append({"id": "flag_foot", "message": "FLAG FOOT"})

    # --------------------------------------------------------
    # EXTEND ARMS CONDITION
    # --------------------------------------------------------

    def check_extend_arms(self, left_arm_struct, right_arm_struct, now, results):
        
        left_arm = arm_direction(left_arm_struct["elbow"], left_arm_struct["wrist"])
        right_arm = arm_direction(right_arm_struct["elbow"], right_arm_struct["wrist"])

        left_angle = calculate_angle(
            left_arm_struct["shoulder"], left_arm_struct["elbow"], left_arm_struct["wrist"]
        )

        right_angle = calculate_angle(
            right_arm_struct["shoulder"], right_arm_struct["elbow"], right_arm_struct["wrist"]
        )

        results["left_arm"] = left_arm
        results["right_arm"] = right_arm
        results["left_elbow"] = left_angle
        results["right_elbow"] = right_angle

        # Print left or right arm up or down
        if (
            left_arm != self.last_left_arm
            or right_arm != self.last_right_arm
        ):
            # print(f"Left arm: {left_arm} | Right arm: {right_arm}")
            self.last_left_arm = left_arm
            self.last_right_arm = right_arm

        # Left elbow timer
        if (
            left_angle is not None
            and left_angle < ELBOW_THRESHOLD
            and left_arm != "DOWN"
        ):
            if self.left_bent_start is None:
                self.left_bent_start = now
        else:
            self.left_bent_start = None

        # Right elbow timer
        if (
            right_angle is not None
            and right_angle < ELBOW_THRESHOLD
            and right_arm != "DOWN"
        ):
            if self.right_bent_start is None:
                self.right_bent_start = now
        else:
            self.right_bent_start = None

        # Both arms must meet the condition
        left_warning = (
            self.left_bent_start is not None
            and now - self.left_bent_start >= ELBOW_DURATION
        )

        right_warning = (
            self.right_bent_start is not None
            and now - self.right_bent_start >= ELBOW_DURATION
        )

        if left_warning and right_warning:
            results["active_conditions"].append({
                "id": "extend_arms",
                "message": "EXTEND ARMS"
            })

    # --------------------------------------------------------
    # DOMINANT LEG CONDITION
    # --------------------------------------------------------

    def check_dominant_leg(self, emg_rms, now, results):

        left_emg = emg_rms.get("left_calf")
        right_emg = emg_rms.get("right_calf")

        # print(f"Left calf RMS: {left_emg}, Right calf RMS: {right_emg}")

        current_dominant = None

        left = self.emg_channels["left_calf"]
        right = self.emg_channels["right_calf"]
        if (left_emg is not None and right_emg is not None
                and left.state != "UNKNOWN" and right.state != "UNKNOWN"):
            left_active = left.state in ("SUPPORT", "PUSH")
            right_active = right.state in ("SUPPORT", "PUSH")
            if left_active != right_active:
                current_dominant = "LEFT" if left_active else "RIGHT"
            elif left_active and left.level > right.level:
                current_dominant = "LEFT"
            elif right_active and right.level > left.level:
                current_dominant = "RIGHT"
            else:
                current_dominant = "BALANCED"

        results["dominant_leg"] = current_dominant or "UNKNOWN"

        # Reset timer when the dominant leg changes
        if current_dominant != self.dominant_leg:
            self.dominant_leg = current_dominant
            self.dominant_start = (
                now if current_dominant in ("LEFT", "RIGHT") else None
            )

        # Check duration
        if (
            self.dominant_leg in ("LEFT", "RIGHT")
            and self.dominant_start is not None
            and now - self.dominant_start >= LEG_DOMINANCE_DURATION
        ):
            results["active_conditions"].append({
                "id": "dominant_leg",
                "message": f"{self.dominant_leg} CALF DOMINANT"
            })

    # --------------------------------------------------------
    # ACTIVATION CONDITION
    # --------------------------------------------------------

    def check_activation(self, emg_rms, now, results, emg_quality=None):
        emg_quality = emg_quality or {}
        for side in ("left", "right"):
            arm_key = f"{side}_arm_activation"
            calf_key = f"{side}_calf_activation"
            arm_state = self.activation.get(arm_key, "UNKNOWN")
            calf_state = self.activation.get(calf_key, "UNKNOWN")

            arm_emg = emg_rms.get(f"{side}_forearm")
            calf_emg = emg_rms.get(f"{side}_calf")
            arm_limb, calf_limb = f"{side}_forearm", f"{side}_calf"
            arm_state = self.emg_channels[arm_limb].update(
                arm_emg, now, emg_quality.get(arm_limb), calibrated=self.calibrated_emg.get(arm_limb),
            )
            calf_state = self.emg_channels[calf_limb].update(
                calf_emg, now, emg_quality.get(calf_limb), calibrated=self.calibrated_emg.get(calf_limb),
            )
            if (arm_emg is not None and np.isfinite(arm_emg)
                    and emg_quality.get(f"{side}_forearm", {}).get("status", "ok") == "ok"):
                self.arm_emg_max[side] = max(self.arm_emg_max[side] or 0., arm_emg)
            if arm_state == "TRUE":
                self.arm_inactive_start[side] = None
            elif arm_state == "FALSE" and self.activation.get(arm_key) != "FALSE":
                self.arm_inactive_start[side] = now
            elif arm_state == "UNKNOWN":
                self.arm_inactive_start[side] = None

            self.activation[arm_key] = results[arm_key] = arm_state
            self.activation[calf_key] = results[calf_key] = calf_state
        results["emg_thresholds"] = {
            name: dict(baseline=channel.baseline, noise=channel.noise, quality=channel.quality_status,
                       activation=channel.on, push=channel.push if channel.calf else None)
            for name, channel in self.emg_channels.items()
        }

    # --------------------------------------------------------
    # PULLING WITH ARMS BEFORE PUSHING WITH LEGS
    # --------------------------------------------------------

    def check_pull_before_push(self, now, results, *, moving_up):
        """Match upward tilt and arm activation within a rolling one-second window."""
        cutoff = now - PULL_BEFORE_PUSH_WINDOW
        if moving_up:
            self.last_upward_tilt = now
        calves = (results["left_calf_activation"], results["right_calf_activation"])
        if "PUSH" in calves:
            self.last_calf_push = now

        for side in self.last_arm_activation:
            if results[f"{side}_arm_activation"] == "TRUE":
                self.last_arm_activation[side] = now
        arms = [side for side, stamp in self.last_arm_activation.items() if cutoff <= stamp <= now]

        if "UNKNOWN" in calves:
            results["pull_before_push"] = "UNKNOWN"
        elif (arms and cutoff <= self.last_upward_tilt <= now
              and self.last_calf_push < now - CALF_PUSH_VETO_WINDOW):
            results["pull_before_push"] = "YES"
            results["active_conditions"].append(dict(
                id="pull_before_push", message="PUSH WITH LEGS, NOT ARMS", sides=arms))
        else:
            results["pull_before_push"] = "NO"

    # --------------------------------------------------------
    # CANNOT REACH HOLD CONDITION
    # --------------------------------------------------------

    def check_cannot_reach(self, left_arm_struct, right_arm_struct, now, results):

        # check if wrist > elbow > shoulder
        left_arm_state = arm_reach(left_arm_struct["shoulder"], right_arm_struct["shoulder"], left_arm_struct["elbow"], left_arm_struct["wrist"])
        right_arm_state = arm_reach(right_arm_struct["shoulder"], left_arm_struct["shoulder"], right_arm_struct["elbow"], right_arm_struct["wrist"])
        
        results["left_arm_state"] = left_arm_state
        results["right_arm_state"] = right_arm_state
        
        if (left_arm_state != self.last_left_arm_state or right_arm_state != self.last_right_arm_state):
            # print(f"Left arm state: {left_arm_state} | Right arm state: {right_arm_state}")
            self.last_left_arm_state = left_arm_state
            self.last_right_arm_state = right_arm_state

        # left reach timer
        if (left_arm_state != "NO REACH"):
            if self.left_arm_reach_start is None:
                self.left_arm_reach_start = now
        else:
            self.left_arm_reach_start = None

        # right reach timer
        if (right_arm_state != "NO REACH"):
            if self.right_arm_reach_start is None:
                self.right_arm_reach_start = now
        else:
            self.right_arm_reach_start = None
        
        left_reach_warning = (
            self.left_arm_reach_start is not None 
            and now - self.left_arm_reach_start >= ARM_REACH_DURATION
        )

        left_inactive_warning = (
            self.arm_inactive_start["left"] is not None
            and now - self.arm_inactive_start["left"] >= INACTIVE_DURATION
        )

        right_reach_warning = (
            self.right_arm_reach_start is not None 
            and now - self.right_arm_reach_start >= ARM_REACH_DURATION
        )

        right_inactive_warning = (
            self.arm_inactive_start["right"] is not None
            and now - self.arm_inactive_start["right"] >= INACTIVE_DURATION
        )

        left_warning = left_reach_warning and left_inactive_warning
        right_warning = right_reach_warning and right_inactive_warning

        # right, left, individual is different from both
        if left_warning and not right_warning:
            results["active_conditions"].append({
                "id": "Drop right knee",
                "message": "DROP LEFT KNEE"
            })
        elif right_warning and not left_warning:
            results["active_conditions"].append({
                "id": "Drop left knee",
                "message": "DROP RIGHT KNEE"
            })

    # --------------------------------------------------------
    # SHIFT HIPS OVER LEG CONDITION
    # --------------------------------------------------------
    
    def check_shift_weight(self, left_leg_struct, right_leg_struct, now, results):

        left_leg_state = hip_knee_pos(left_leg_struct["hip"], left_leg_struct["knee"])
        right_leg_state = hip_knee_pos(right_leg_struct["hip"], right_leg_struct["knee"])

        results["left_leg_state"] = left_leg_state
        results["right_leg_state"] = right_leg_state
        
        if(left_leg_state != self.last_left_leg_state or right_leg_state != self.last_right_leg_state):
            # print(f"Left leg state: {left_leg_state} | Right leg state: {right_leg_state}")
            self.last_left_leg_state = left_leg_state
            self.last_right_leg_state = right_leg_state

        # left leg reach timer
        if (left_leg_state != "SUPPORT"):
            if self.left_leg_weight_start is None:
                self.left_leg_weight_start = now
        else:
            self.left_leg_weight_start = None

        # right leg reach timer
        if (right_leg_state != "SUPPORT"):
            if self.right_leg_weight_start is None:
                self.right_leg_weight_start = now
        else:
            self.right_leg_weight_start = None

        left_shift_warning = (
            self.left_leg_weight_start is not None
            and now - self.left_leg_weight_start >= WEIGHT_OFF_DURATION
        )

        left_active_flag = (
            self.dominant_leg == "LEFT"
            and now - self.dominant_start >= WEIGHT_OFF_DURATION
        )

        right_shift_warning = (
            self.right_leg_weight_start is not None
            and now - self.right_leg_weight_start >= WEIGHT_OFF_DURATION
        )

        right_active_flag = (
            self.dominant_leg == "RIGHT"
            and now - self.dominant_start >= WEIGHT_OFF_DURATION
        )

        if (left_shift_warning and left_active_flag):
            results["active_conditions"].append({
                "id": "Shift weight left",
                "message": "SHIFT WEIGHT LEFT"
            })
        elif (right_shift_warning and right_active_flag):
            results["active_conditions"].append({
                "id": "Shift weight right",
                "message": "SHIFT WEIGHT RIGHT"
            })

    # --------------------------------------------------------
    # REPEATED ARM ACTIVATION BEFORE LEG PUSH
    # --------------------------------------------------------

    def check_repeated_pull_before_push(self, now, results):
        """Count distinct pulls independently; never combine left/right pulses."""
        counts = {}
        triggering = []
        for side, state in self.repeated_pull.items():
            arm = results[f"{side}_arm_activation"]
            calf = results[f"{side}_calf_activation"]
            events = state["events"]
            while events and now - events[0] > PULL_REPEAT_WINDOW:
                events.popleft()
            if arm not in ("TRUE", "FALSE") or calf not in ("PUSH", "SUPPORT", "FALSE"):
                events.clear()
                state.update(active=True, true_since=None, false_since=None)
                counts[side] = 0
                continue
            if calf == "PUSH":
                events.clear()
                # Do not count a held arm when the calf stops pushing.
                state.update(active=True, true_since=None, false_since=None)
            if arm == "TRUE":
                state["false_since"] = None
                if not state["active"]:
                    if state["true_since"] is None:
                        state["true_since"] = now
                    elif now - state["true_since"] >= FOREARM_ON_DURATION:
                        state.update(active=True, true_since=None)
                        if calf != "PUSH":
                            events.append(now)
            else:
                state["true_since"] = None
                if state["active"]:
                    if state["false_since"] is None:
                        state["false_since"] = now
                    elif now - state["false_since"] >= FOREARM_OFF_DURATION:
                        state.update(active=False, false_since=None)
            counts[side] = len(events)
            if len(events) >= PULL_REPEAT_THRESHOLD and calf != "PUSH":
                triggering.append(side)
        results["arm_before_leg_counts"] = counts
        # Preserve the aggregate field used by existing displays/replay.
        results["arm_before_leg_count"] = max(counts.values())
        if triggering:
            results["active_conditions"].append(dict(
                id="repeated_pull_before_push", message="MOVE LEGS FIRST", sides=triggering))

    def set_arm_points(self, left_arm_struct, right_arm_struct, points):
        left_arm_struct["shoulder"] = points[11]
        left_arm_struct["elbow"] = points[13]
        left_arm_struct["wrist"] = points[15]

        right_arm_struct["shoulder"] = points[12]
        right_arm_struct["elbow"] = points[14]
        right_arm_struct["wrist"] = points[16]

    def set_leg_points(self, left_leg_struct, right_leg_struct, points):
        left_leg_struct["hip"] = points[23]
        left_leg_struct["knee"] = points[25]
        
        right_leg_struct["hip"] = points[24]
        right_leg_struct["knee"] = points[26]

    # --------------------------------------------------------
    # CHECK ALL CONDITIONS
    # --------------------------------------------------------

    def evaluate(self, points, sensor_snapshot, emg_rms, now, *, imu_samples=None, enabled=True, emg_quality=None,
                 moving_up=False):

        results = {
            "active_conditions": [],
            "left_arm": None,
            "left_arm_state": None,
            "right_arm": None,
            "right_arm_state": None,
            "left_elbow": None,
            "right_elbow": None,
            "dominant_leg": "UNKNOWN",
            "left_leg_state": None,
            "right_leg_state": None,
            "arm_before_leg_count": 0,
            "left_arm_activation": "UNKNOWN",
            "right_arm_activation": "UNKNOWN",
            "left_calf_activation": "UNKNOWN",
            "right_calf_activation": "UNKNOWN",
            "pull_before_push": "UNKNOWN",
            "emg_rms": emg_rms,
            "wearables_available": len(sensor_snapshot)
        }

        if not enabled or points is None:
            if not self._suspended:
                self.reset_state()
            self._suspended = True
            self.barn_door_pose_lost_at = now
            return results
        self._suspended = False

        self.check_activation(emg_rms, now, results, emg_quality)

        if imu_samples is None:
            self.barn_door_pose_lost_at = now
            self.barn_door_last_sample = None
            self.barn_door_motion.clear()
            self.barn_door_previous_pulse = None
            self.barn_door_last_event = float("-inf")
        else:
            self.check_barn_door(imu_samples.get("waist", ()), now, results)

        left_arm_struct = {
            "shoulder": None,
            "elbow": None,
            "wrist": None
        }

        left_leg_struct = {
            "hip": None,
            "knee": None
        }

        right_arm_struct = {
            "shoulder": None,
            "elbow": None,
            "wrist": None
        }

        right_leg_struct = {
            "hip": None,
            "knee": None
        }

        # sEMG-based conditions
        self.check_dominant_leg(emg_rms, now, results)
        self.check_pull_before_push(now, results, moving_up=moving_up)

        # New repeated activation condition
        self.check_repeated_pull_before_push(now, results)

        # Camera-based condition
        if points is None:
            self.left_bent_start = None
            self.right_bent_start = None
            # tpose, up, or down
            self.last_left_arm = None
            self.last_right_arm = None
            self.left_arm_reach_start = None
            self.right_arm_reach_start = None
            # reaching or not reaching
            self.last_left_arm_state = None
            self.last_right_arm_state = None

            self.last_left_leg = None
            self.last_right_leg = None
            self.left_leg_weight_start = None
            self.right_leg_weight_start = None
        else:
            self.set_arm_points(left_arm_struct, right_arm_struct, points)
            self.check_extend_arms(left_arm_struct, right_arm_struct, now, results)
            self.set_leg_points(left_leg_struct, right_leg_struct, points)
            # requires both sEMG and Camera
            self.check_cannot_reach(left_arm_struct, right_arm_struct, now, results)
            self.check_shift_weight(left_leg_struct, right_leg_struct, now, results)

        # Camera & sEMG Conditions

        # Print when conditions become active
        current_ids = {
            condition["id"]
            for condition in results["active_conditions"]
        }

        for condition in results["active_conditions"]:
            if self.feedback_enabled and condition["id"] not in self.previous_conditions:
                print(f"Condition detected: {condition['message']}")
                self._queue_audio(condition)

        self.previous_conditions = current_ids

        return results


# ============================================================
# DISPLAY CONDITIONS
# ============================================================

def draw_conditions(frame, results):

    height, width = frame.shape[:2]

    def fmt_angle(angle):
        return f"{angle:.1f} deg" if angle is not None else "--"

    labels = [
        (f"Left arm: {results['left_arm'] or '--'}", 90),
        (f"Right arm: {results['right_arm'] or '--'}", 120),
        (f"Left elbow: {fmt_angle(results['left_elbow'])}", 150),
        (f"Right elbow: {fmt_angle(results['right_elbow'])}", 180),
        (f"Dominant calf: {results['dominant_leg']}", 250),
        (f"Left arm activation: {results['left_arm_activation']}", 280),
        (f"Left calf activation: {results['left_calf_activation']}", 310),
        (f"Right arm activation: {results['right_arm_activation']}", 340),
        (f"Right calf activation: {results['right_calf_activation']}", 370),
        (f"Pull before push: {results['pull_before_push']}", 400)
    ]

    for text, y in labels:
        cv2.putText(
            frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2
        )

    # Display all active conditions
    for i, condition in enumerate(results["active_conditions"]):

        y = 385 + i * 32

        if y > height - 20:
            break

        cv2.putText(
            frame,
            condition["message"],
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return frame
