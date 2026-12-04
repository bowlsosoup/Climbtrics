import cv2
import numpy as np
from collections import deque
from math import exp
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import threading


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

EMG_DIFFERENCE_THRESHOLD = 0.30  # 30%
LEG_DOMINANCE_DURATION = 1.0     # seconds
EMG_MIN_RMS = 0.0                # Adjust after sensor calibration

ARM_EMG_THRESHOLD = 0.05
CALF_EMG_THRESHOLD = 0.70
SEMG_UNKNOWN_DURATION = 1.0

CALF_SUPPORT_EMG_THRESHOLD = 50
CALF_PUSH_EMG_THRESHOLD = 200

PULL_REPEAT_WINDOW = 10.0
PULL_REPEAT_THRESHOLD = 4

FOREARM_ON_DURATION = 0.2
FOREARM_OFF_DURATION = 0.2

PULL_BEFORE_PUSH_DURATION = 0.75  # seconds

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

def calculate_angle(a, b, c):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-6:
        return None

    cosine = np.dot(ba, bc) / denominator
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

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

# ============================================================
# CONDITION DETECTOR
# ============================================================

class ConditionDetector:

    def __init__(self):
        self.audio_queue = Queue()
        self.audio_thread = None
        self.audio_player = None
        self.audio_checked = False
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

        self.arm_emg_max = None
        self.calf_emg_max = None

        self.left_arm_emg_start = None
        self.left_calf_emg_start = None

        self.left_arm_inactive_start = None
        self.right_arm_inactive_start = None

        self.pull_before_push_start = None

        self.left_arm_activation = "UNKNOWN"
        self.left_calf_activation = "UNKNOWN"

        # Repeated pulling before pushing
        self.arm_before_leg_events = deque()

        self.forearm_is_active = False
        self.forearm_true_since = None
        self.forearm_false_since = None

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
                    if received - self.barn_door_last_event >= BARN_DOOR_REPEAT_S:
                        self.barn_door_last_event = received
                    self.barn_door_previous_pulse = None
                    continue
            self.barn_door_previous_pulse = (direction, device_time)

        if now - self.barn_door_last_event < BARN_DOOR_MESSAGE_S:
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

        if left_emg is not None and right_emg is not None:

            if max(left_emg, right_emg) < EMG_MIN_RMS:
                current_dominant = None

            elif left_emg > right_emg * (1 + EMG_DIFFERENCE_THRESHOLD):
                current_dominant = "LEFT"

            elif right_emg > left_emg * (1 + EMG_DIFFERENCE_THRESHOLD):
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

    def check_activation(self, emg_rms, now, results):
        
        left_arm_emg = emg_rms.get("left_forearm")
        
        if left_arm_emg is not None:
            self.left_arm_emg_start = now
            if left_arm_emg > (self.arm_emg_max * ARM_EMG_THRESHOLD):
                self.left_arm_inactive_start = None
                self.left_arm_activation = "TRUE"
            else:
                # check if previously active and now set to inactive
                if (self.left_arm_activation != "FALSE"):
                    self.left_arm_inactive_start = now
                self.left_arm_activation = "FALSE"
        elif self.left_arm_emg_start is not None:
            if now - self.left_arm_emg_start >= SEMG_UNKNOWN_DURATION:
                self.left_arm_inactive_start = None
                self.left_arm_activation = "UNKNOWN"

        results["left_arm_activation"] = self.left_arm_activation

        left_calf_emg = emg_rms.get("left_calf")

        if left_calf_emg is not None:
            self.left_calf_emg_start = now
            if left_calf_emg > CALF_PUSH_EMG_THRESHOLD:
                self.left_calf_activation = "PUSH"
            elif left_calf_emg > CALF_SUPPORT_EMG_THRESHOLD:
                self.left_calf_activation = "SUPPORT"
            else:
                self.left_calf_activation = "FALSE"
        elif self.left_calf_emg_start is not None:
            if now - self.left_calf_emg_start >= SEMG_UNKNOWN_DURATION:
                self.left_calf_activation = "UNKNOWN"

        results["left_calf_activation"] = self.left_calf_activation

    # --------------------------------------------------------
    # PULLING WITH ARMS BEFORE PUSHING WITH LEGS
    # --------------------------------------------------------

    def check_pull_before_push(self, now, results):
        """
        Detect sustained forearm activation without calf pushing.

        Uses the existing activation states:
        - Left arm: TRUE / FALSE / UNKNOWN
        - Left calf: PUSH / SUPPORT / FALSE / UNKNOWN
        """

        arm_state = results["left_arm_activation"]
        calf_state = results["left_calf_activation"]

        # Do not trigger if sensor readings are unavailable
        if arm_state == "UNKNOWN" or calf_state == "UNKNOWN":
            self.pull_before_push_start = None
            results["pull_before_push"] = "UNKNOWN"
            return

        # Arm is active, but calf is not pushing
        arm_pulling_without_push = (
            arm_state == "TRUE"
            and calf_state in ("FALSE", "SUPPORT")
        )

        if arm_pulling_without_push:

            # Start timer when condition first occurs
            if self.pull_before_push_start is None:
                self.pull_before_push_start = now

            # Check if condition lasts long enough
            duration = now - self.pull_before_push_start

            if duration >= PULL_BEFORE_PUSH_DURATION:
                results["pull_before_push"] = "YES"

                results["active_conditions"].append({
                    "id": "pull_before_push",
                    "message": "PUSH WITH LEGS, NOT ARMS"
                })

            else:
                results["pull_before_push"] = "PENDING"

        else:
            # Reset when calf pushes or arm relaxes
            self.pull_before_push_start = None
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
            self.left_arm_inactive_start is not None
            and now - self.left_arm_inactive_start >= INACTIVE_DURATION
        )

        right_reach_warning = (
            self.right_arm_reach_start is not None 
            and now - self.right_arm_reach_start >= ARM_REACH_DURATION
        )

        right_inactive_warning = (
            self.right_arm_inactive_start is not None
            and now - self.right_arm_inactive_start >= INACTIVE_DURATION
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

        arm_state = results["left_arm_activation"]
        calf_state = results["left_calf_activation"]

        # Remove activations older than 10 seconds
        while (
            self.arm_before_leg_events
            and now - self.arm_before_leg_events[0] > PULL_REPEAT_WINDOW
        ):
            self.arm_before_leg_events.popleft()

        # A leg push resets the sequence
        if calf_state == "PUSH":
            self.arm_before_leg_events.clear()

        # Do not count unreliable sensor data
        if (
            arm_state not in ("TRUE", "FALSE")
            or calf_state not in ("PUSH", "SUPPORT", "FALSE")
        ):
            self.arm_before_leg_events.clear()
            self.forearm_true_since = None
            self.forearm_false_since = None

            # Require a confirmed FALSE before counting again
            self.forearm_is_active = True

            results["arm_before_leg_count"] = 0
            return

        # ----------------------------------------------------
        # FOREARM ACTIVATION
        # ----------------------------------------------------

        if arm_state == "TRUE":

            self.forearm_false_since = None

            # Only count a new activation, not every frame
            if not self.forearm_is_active:

                if self.forearm_true_since is None:
                    self.forearm_true_since = now

                elif (
                    now - self.forearm_true_since
                    >= FOREARM_ON_DURATION
                ):
                    self.forearm_is_active = True
                    self.forearm_true_since = None

                    # Count only if the leg is not pushing
                    if calf_state in ("FALSE", "SUPPORT"):
                        self.arm_before_leg_events.append(now)

                        print(
                            "Arm activated before leg push: "
                            f"{len(self.arm_before_leg_events)} "
                            f"times in {PULL_REPEAT_WINDOW:g}s"
                        )

        # ----------------------------------------------------
        # FOREARM DEACTIVATION
        # ----------------------------------------------------

        elif arm_state == "FALSE":

            self.forearm_true_since = None

            if self.forearm_is_active:

                if self.forearm_false_since is None:
                    self.forearm_false_since = now

                elif (
                    now - self.forearm_false_since
                    >= FOREARM_OFF_DURATION
                ):
                    self.forearm_is_active = False
                    self.forearm_false_since = None

        # ----------------------------------------------------
        # CHECK FOR REPEATED PULLING
        # ----------------------------------------------------

        count = len(self.arm_before_leg_events)

        results["arm_before_leg_count"] = count

        if (
            count >= PULL_REPEAT_THRESHOLD
            and calf_state != "PUSH"
        ):
            results["active_conditions"].append({
                "id": "repeated_pull_before_push",
                "message": "MOVE LEGS FIRST"
            })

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

    def evaluate(self, points, sensor_snapshot, emg_rms, now, *, imu_samples=None):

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

        if points is None or imu_samples is None:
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

        # set semg bounds
        left_arm_emg = emg_rms.get("left_forearm")
        left_calf_emg = emg_rms.get("left_calf")
        right_calf_emg = emg_rms.get("right_calf")
        if left_arm_emg is not None:
            if self.arm_emg_max is None:
                self.arm_emg_max = left_arm_emg
                self.left_arm_emg_start = now
            elif self.arm_emg_max < left_arm_emg:
                self.arm_emg_max = left_arm_emg
        if left_calf_emg is not None:
            if self.calf_emg_max is None:
                self.calf_emg_max = left_calf_emg
                self.left_arm_emg_start = now
            elif self.calf_emg_max < left_calf_emg:
                self.calf_emg_max = left_calf_emg

        # sEMG-based condition (keep check activation first)
        self.check_activation(emg_rms, now, results)
        self.check_dominant_leg(emg_rms, now, results)
        self.check_pull_before_push(now, results)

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
            if condition["id"] not in self.previous_conditions:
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
        (f"Pull before push: {results['pull_before_push']}", 340)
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
