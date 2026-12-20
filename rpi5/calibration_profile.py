"""Read and atomically replace named live calibration profiles."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from arm_acceleration import ArmAcceleration
from held_pose_alignment import ACTIVE_LIMBS, SAVED_METHODS
from wearable_layout import IMU_NUMBER_BY_LIMB


class CalibrationProfileError(ValueError):
    pass


def profile_path(name):
    if not name.strip() or any(character in name for character in ("/", "\\", "\0")):
        raise ValueError("calibration name must be nonempty and contain no path separators")
    return Path.cwd() / f"calibration_{name}"


def load_profile(path):
    try:
        data = json.loads(path.read_text())
        if data["version"] != 1:
            raise ValueError("unsupported profile version")
        if data["imu_devices"] != IMU_NUMBER_BY_LIMB:
            raise ValueError("wearable assignments differ from the saved profile")
        alignments = data["forearm_alignment"]
        if set(alignments) != set(ACTIVE_LIMBS):
            raise ValueError("missing forearm alignment")
        for limb, fit in alignments.items():
            axis = np.asarray(fit["axis_sensor"], dtype=float)
            mapping = np.asarray(fit["reference_to_camera"], dtype=float)
            if (fit["method"] not in SAVED_METHODS or axis.shape != (3,) or mapping.shape != (3, 3)
                    or not np.isclose(np.linalg.norm(axis), 1)
                    or not np.allclose(mapping.T @ mapping, np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(mapping), 1)):
                raise ValueError(f"invalid alignment for {limb}")
        if not isinstance(data["arm_sweeps"], dict):
            raise ValueError("invalid or missing arm sweep calibration")
        arm_imu = ArmAcceleration(data["arm_sweeps"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise CalibrationProfileError(f"Could not load {path}: {exc}") from exc
    return arm_imu, alignments


def save_profile(path, arm_imu, alignments):
    data = {
        "version": 1,
        "imu_devices": IMU_NUMBER_BY_LIMB,
        "arm_sweeps": arm_imu.export_sweeps(),
        "forearm_alignment": alignments,
    }
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with temporary:
            json.dump(data, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
