"""Velocity estimates from timestamped joint positions."""

from dataclasses import dataclass


SHORT_AVERAGE_SPEED_THRESHOLD_PX_S = 100
AVERAGE_JUMP_WIDTH_FRACTION = 1
LAST_GOOD_JUMP_WIDTH_FRACTION = 1 / 3
FAST_LAST_GOOD_JUMP_WIDTH_FRACTION = 1 / 2


@dataclass
class JumpCheck:
    mode: str
    reference: str
    average_limit: float
    last_good_limit: float
    average_exceeded: bool
    last_good_exceeded: bool
    estimated: bool = False
    prediction_distance: float | None = None
    prediction_limit: float | None = None
    prediction_accepted: bool = False
    predicted_position: tuple[float, float] | None = None
    imu_motion: str = ""
    imu_acceleration: tuple[float, float] | None = None
    display_position: tuple[float, float] | None = None
    prediction_rejected: bool = False
    trajectory_used: bool = False
    predicted_velocity: tuple[float, float] | None = None
    imu_velocity: tuple[float, float] | None = None
    imu_velocity_weight: float | None = None
    imu_speed: float | None = None
    imu_speed_weight: float | None = None
    camera_reacquired: bool = False
    prediction_tolerated: bool = False
    paired_motion: bool = False
    tracking_velocity: tuple[float, float] | None = None
    imu_turning: bool = False
    imu_turn_direction: int = 0
    turn_prediction: bool = False
    imu_assisted: bool = False
    comparison_position: tuple[float, float] | None = None
    previous_short_raw_distance: float | None = None
    previous_short_limit: float | None = None
    rejection_reason: str = ""
    segment_checks: tuple[dict, ...] = ()
    wrist_comparisons: tuple[dict, ...] = ()
    turn_grace: bool = False
    motion_direction: int = 0


def fit_slopes(samples):
    """Return fitted x/y slopes against the sample timestamps."""
    if len(samples) < 2:
        return None
    center = sum(timestamp for timestamp, _ in samples) / len(samples)
    offsets = [timestamp - center for timestamp, _ in samples]
    variance = sum(offset * offset for offset in offsets)
    if variance == 0:
        return None
    return tuple(
        sum(offset * position[axis] for offset, (_, position) in zip(offsets, samples)) / variance
        for axis in (0, 1)
    )


def project_position(sample, velocity, target_time):
    """Project the last measured position at a constant velocity."""
    sample_time, (x, y) = sample
    dt = target_time - sample_time
    return x + velocity[0] * dt, y + velocity[1] * dt


def calculate_angle(a, b, c):
    import numpy as np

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
