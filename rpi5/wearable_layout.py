"""Physical IMU assignments and live BLE relay topology."""

LEGACY_IMU_PLACEMENTS = {
    1: "left_forearm",
    2: "right_forearm",
    3: "left_calf",
    4: "right_calf",
    5: "waist",
}

IMU_PLACEMENTS = {
    1: "left_forearm",
    2: "right_forearm",
    3: "left_calf",
    4: "right_calf",
    5: "waist",
}

DEVICE_LOCATIONS = {f"climbtrics-imu-{number}": limb for number, limb in IMU_PLACEMENTS.items()}
DEVICE_BY_LIMB = {limb: device for device, limb in DEVICE_LOCATIONS.items()}
IMU_NUMBER_BY_LIMB = {limb: number for number, limb in IMU_PLACEMENTS.items()}
LEGACY_IMU_NUMBER_BY_LIMB = {limb: number for number, limb in LEGACY_IMU_PLACEMENTS.items()}

# RELAY_DEVICE = "climbtrics-imu-5"
# RELAY_CHILDREN = {3: "climbtrics-imu-3", 4: "climbtrics-imu-4"}
RELAY_DEVICE = None
RELAY_CHILDREN = {}
