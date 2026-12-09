"""Shared sensor orientation convention: normalized wxyz, degrees in [0, 360)."""
import math


def quaternion_to_euler(qw, qx, qy, qz):

    # Normalize quaternion
    norm = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)

    if norm == 0:
        return 0.0, 0.0, 0.0

    qw /= norm
    qx /= norm
    qy /= norm
    qz /= norm

    # Roll (X)
    roll = math.atan2(
        2 * (qw*qx + qy*qz),
        1 - 2 * (qx*qx + qy*qy)
    )

    # Pitch (Y)
    sinp = 2 * (qw*qy - qz*qx)

    pitch = math.asin(
        max(-1.0, min(1.0, sinp))
    )

    # Yaw (Z)
    yaw = math.atan2(
        2 * (qw*qz + qx*qy),
        1 - 2 * (qy*qy + qz*qz)
    )

    return (
        math.degrees(roll) % 360,
        math.degrees(pitch) % 360,
        math.degrees(yaw) % 360
    )


