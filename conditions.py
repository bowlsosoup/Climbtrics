import cv2
import numpy as np

# ============================================================
# CONDITION SETTINGS
# ============================================================

ELBOW_THRESHOLD = 90
ELBOW_DURATION = 3.0

ARM_REACH_DURATION = 3.0
ACTIVE_DURATION = 3.0

HIP_KNEE_MARGIN = 30.0
WEIGHT_OFF_DURATION = 5.0

EMG_DIFFERENCE_THRESHOLD = 0.30  # 30%
LEG_DOMINANCE_DURATION = 5.0     # seconds
EMG_MIN_RMS = 0.0                # Adjust after sensor calibration

ARM_EMG_THRESHOLD = 0.05
CALF_EMG_THRESHOLD = 0.70
SEMG_UNKNOWN_DURATION = 1.0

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
def arm_reach(shoulder, elbow, wrist):
    if (shoulder[1] > elbow[1] and elbow[1] > wrist[1]):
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

        self.left_arm_active_start = None
        self.right_arm_active_start = None

        self.left_arm_activation = "UNKNOWN"
        self.left_calf_activation = "UNKNOWN"

        self.previous_conditions = set()

    # --------------------------------------------------------
    # EXTEND ARMS CONDITION
    # --------------------------------------------------------

    def check_extend_arms(self, left_arm_struct, right_arm_struct, now, results):
        
        left_arm = arm_direction(left_arm_struct["elbow"], left_arm_struct["wrist"])
        right_arm = arm_direction(right_arm_struct["elbow"], right_arm_struct["elbow"])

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
            print(f"Left arm: {left_arm} | Right arm: {right_arm}")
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
                # check if previously unactive and now set to active
                if (self.left_arm_activation == "FALSE"):
                    self.left_arm_active_start = now
                self.left_arm_activation = "TRUE"
            else:
                # check if previously active and now set to unactive
                if (self.left_arm_activation == "FALSE"):
                    self.left_arm_active_start = None
                self.left_arm_activation = "FALSE"
        elif self.left_arm_emg_start is not None:
            if now - self.left_arm_emg_start >= SEMG_UNKNOWN_DURATION:
                self.left_arm_activation = "UNKNOWN"

        results["left_arm_activation"] = self.left_arm_activation

        left_calf_emg = emg_rms.get("left_calf")

        if left_calf_emg is not None:
            self.left_calf_emg_start = now
            if left_calf_emg > (self.calf_emg_max * CALF_EMG_THRESHOLD):
                self.left_calf_activation = "TRUE"
            else:
                self.left_calf_activation = "FALSE"
        elif self.left_calf_emg_start is not None:
            if now - self.left_calf_emg_start >= SEMG_UNKNOWN_DURATION:
                self.left_calf_activation = "UNKNOWN"

        results["left_calf_activation"] = self.left_calf_activation

    # --------------------------------------------------------
    # CANNOT REACH HOLD CONDITION
    # --------------------------------------------------------

    def check_cannot_reach(self, left_arm_struct, right_arm_struct, now, results):

        left_arm_state = arm_reach(left_arm_struct["shoulder"], left_arm_struct["elbow"], left_arm_struct["wrist"])
        right_arm_state = arm_reach(right_arm_struct["shoulder"], right_arm_struct["elbow"], right_arm_struct["wrist"])
        
        results["left_arm_state"] = left_arm_state
        results["right_arm_state"] = right_arm_state
        
        if (left_arm_state != self.last_left_arm_state or right_arm_state != self.last_right_arm_state):
            print(f"Left arm state: {left_arm_state} | Right arm state: {right_arm_state}")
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

        left_active_warning = (
            self.left_arm_active_start is not None
            and now - self.left_arm_active_start >= ACTIVE_DURATION
        )

        right_reach_warning = (
            self.right_arm_reach_start is not None 
            and now - self.right_arm_reach_start >= ARM_REACH_DURATION
        )

        right_active_warning = (
            self.right_arm_active_start is not None
            and now - self.right_arm_active_start >= ACTIVE_DURATION
        )

        left_warning = left_reach_warning and left_active_warning
        right_warning = right_reach_warning and right_active_warning

        # right, left, individual is different from both
        if left_warning and not right_warning:
            results["active_conditions"].append({
                "id": "Drop right knee",
                "message": "DROP RIGHT KNEE"
            })
        elif right_warning and not left_warning:
            results["active_conditions"].append({
                "id": "Drop left knee",
                "message": "DROP LEFT KNEE"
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
            print(f"Left leg state: {left_leg_state} | Right leg state: {right_leg_state}")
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

    def evaluate(self, points, sensor_snapshot, emg_rms, now):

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
            "left_arm_activation": "UNKNOWN",
            "right_arm_activation": "UNKNOWN",
            "left_calf_activation": "UNKNOWN",
            "right_calf_activation": "UNKNOWN",
            "emg_rms": emg_rms,
            "wearables_available": len(sensor_snapshot)
        }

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

        # sEMG-based condition
        self.check_dominant_leg(emg_rms, now, results)
        self.check_activation(emg_rms, now, results)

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

        # Future IMU-based conditions can access sensor_snapshot:
        # waist_gyro = sensor_snapshot.get(
        #     "waist", {}
        # ).get("sensors", {}).get("GYRO")

        # Print when conditions become active
        current_ids = {
            condition["id"]
            for condition in results["active_conditions"]
        }

        for condition in results["active_conditions"]:
            if condition["id"] not in self.previous_conditions:
                print(f"Condition detected: {condition['message']}")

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

        y = 305 + i * 32

        if y > height - 60:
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