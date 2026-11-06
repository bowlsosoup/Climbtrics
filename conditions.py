import cv2
import numpy as np

# ============================================================
# CONDITION SETTINGS
# ============================================================

ELBOW_THRESHOLD = 90
ELBOW_DURATION = 3.0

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


def arm_direction(elbow, wrist):
    dx = wrist[0] - elbow[0]
    dy = wrist[1] - elbow[1]

    if abs(dx) > abs(dy):
        return "T POSE"
    elif dy < 0:
        return "UP"
    else:
        return "DOWN"


# ============================================================
# CONDITION DETECTOR
# ============================================================

class ConditionDetector:

    def __init__(self):
        self.left_bent_start = None
        self.right_bent_start = None

        self.last_left_arm = None
        self.last_right_arm = None

        self.dominant_leg = None
        self.dominant_start = None

        self.arm_emg_max = None
        self.calf_emg_max = None

        self.left_arm_emg_start = None
        self.left_calf_emg_start = None

        self.left_arm_activation = "UNKNOWN"
        self.left_calf_activation = "UNKNOWN"

        self.previous_conditions = set()

    # --------------------------------------------------------
    # EXTEND ARMS CONDITION
    # --------------------------------------------------------

    def check_extend_arms(self, points, now, results):
        if points is None:
            self.left_bent_start = None
            self.right_bent_start = None
            self.last_left_arm = None
            self.last_right_arm = None
            return

        left_arm = arm_direction(points[13], points[15])
        right_arm = arm_direction(points[14], points[16])

        left_angle = calculate_angle(
            points[11], points[13], points[15]
        )

        right_angle = calculate_angle(
            points[12], points[14], points[16]
        )

        results["left_arm"] = left_arm
        results["right_arm"] = right_arm
        results["left_elbow"] = left_angle
        results["right_elbow"] = right_angle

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
                self.left_arm_activation = "TRUE"
            else:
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
    # CHECK ALL CONDITIONS
    # --------------------------------------------------------

    def evaluate(self, points, sensor_snapshot, emg_rms, now):

        results = {
            "active_conditions": [],
            "left_arm": None,
            "right_arm": None,
            "left_elbow": None,
            "right_elbow": None,
            "dominant_leg": "UNKNOWN",
            "left_arm_activation": "UNKNOWN",
            "right_arm_activation": "UNKNOWN",
            "left_calf_activation": "UNKNOWN",
            "right_calf_activation": "UNKNOWN",
            "emg_rms": emg_rms,
            "wearables_available": len(sensor_snapshot),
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

        # Camera-based condition
        self.check_extend_arms(points, now, results)

        # sEMG-based condition
        self.check_dominant_leg(emg_rms, now, results)
        self.check_activation(emg_rms, now, results)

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