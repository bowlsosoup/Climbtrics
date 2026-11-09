"""Decode and buffer Climbtrics Bluetooth Classic IMU/sEMG batches."""

import csv
import threading
import time
from collections import deque
from datetime import datetime

# ================= CONFIGURATION =================

DEVICE_LOCATIONS = {
    "climbtrics-imu-1": "right_calf", # change back to left_forearm when done with shift weight
    "climbtrics-imu-2": "right_forearm",
    "climbtrics-imu-3": "left_calf",
    # "climbtrics-imu-4": "right_calf",
    "climbtrics-imu-5": "waist",
}

DEVICE_NAMES = list(DEVICE_LOCATIONS)
SENSOR_TYPES = {1: "SEMG", 2: "IMU"}

MAX_SENSOR_AGE = 0.5
HISTORY_LENGTH = 12000

LOG_FILE = f"wearable_data/climbtrics_{datetime.now():%Y%m%d_%H%M%S}.csv"

# ================= SHARED SENSOR DATA =================

sensor_lock = threading.Lock()
csv_lock = threading.Lock()

sensor_history = {
    name: {
        sensor: deque(maxlen=HISTORY_LENGTH)
        for sensor in SENSOR_TYPES.values()
    }
    for name in DEVICE_NAMES
}


def create_stream_stats():
    return {
        "received": 0,
        "missing": 0,
        "samples": 0,
        "restarts": 0,
        "duplicates": 0,
        "out_of_order": 0,
        "last_index": None,
        "last_timestamp_us": None,
        "rate_hz": None,
        "last_received": None,
    }


stats = {
    name: {
        "connected": False,
        "streams": {
            kind: create_stream_stats()
            for kind in SENSOR_TYPES
        },
    }
    for name in DEVICE_NAMES
}

_csv_file = None
_csv_writer = None


# ================= CSV LOGGING =================

def open_log():
    global _csv_file, _csv_writer

    _csv_file = open(LOG_FILE, "w", newline="")
    _csv_writer = csv.writer(_csv_file)

    _csv_writer.writerow([
        "device",
        "placement",
        "sensor",
        "batch_index",
        "sample_index",
        "timestamp_us",
        "timestamp_s",
        "host_time_s",
        "rate_hz",
        "emg",
        "qw",
        "qx",
        "qy",
        "qz",
        "ax",
        "ay",
        "az",
    ])


def close_log():
    global _csv_file, _csv_writer

    with csv_lock:
        if _csv_file is not None:
            _csv_file.close()

        _csv_file = None
        _csv_writer = None


def set_connected(device_name, connected):
    with sensor_lock:
        stats[device_name]["connected"] = connected


# ================= PROCESS SENSOR BATCHES =================

def on_batch(device_name, batch):
    """Store one validated batch from bluetooth.py.

    kind=1: one uint16 raw sEMG sample
    kind=2: seven float32 values (qw, qx, qy, qz, ax, ay, az)

    Batch timestamp describes its first sample.
    rate_hz gives sample spacing.
    """

    kind = batch.kind
    sensor = SENSOR_TYPES[kind]

    received = time.monotonic()
    host_time = time.time()
    count = len(batch.samples)

    with sensor_lock:
        stream = stats[device_name]["streams"][kind]

        old_index = stream["last_index"]
        old_timestamp = stream["last_timestamp_us"]

        # Track missing, duplicate and out-of-order batches
        if old_timestamp is not None and batch.timestamp_us < old_timestamp:
            stream["restarts"] += 1

        elif old_index is not None:
            gap = (batch.index - old_index) & 0xFFFFFFFF

            if gap == 0:
                stream["duplicates"] += 1
                return

            if gap >= 0x80000000:
                stream["out_of_order"] += 1
                return

            stream["missing"] += gap - 1

        stream["last_index"] = batch.index
        stream["last_timestamp_us"] = batch.timestamp_us
        stream["received"] += 1
        stream["samples"] += count
        stream["rate_hz"] = batch.rate_hz
        stream["last_received"] = received

        rows = []

        # Process each sample in the batch
        for i, sample in enumerate(batch.samples):

            timestamp_us = (
                batch.timestamp_us
                + round(i * 1_000_000 / batch.rate_hz)
            )

            # Approximate acquisition time using arrival time and batch rate
            sample_time_est = (
                received - (count - 1 - i) / batch.rate_hz
            )

            item = {
                "device_timestamp_us": timestamp_us,
                "received_monotonic": received,
                "sample_monotonic_est": sample_time_est,
                "batch_index": batch.index,
                "sample_index": i,
                "rate_hz": batch.rate_hz,
            }

            fields = ["", "", "", "", "", "", "", ""]

            if kind == 1:
                # Raw sEMG ADC value
                item["values"] = (sample[0],)
                fields[0] = sample[0]

            else:
                # IMU quaternion and acceleration
                item["quaternion"] = tuple(sample[:4])
                item["accel"] = tuple(sample[4:])
                item["values"] = tuple(sample)

                fields[1:] = sample

            sensor_history[device_name][sensor].append(item)

            rows.append([
                device_name,
                DEVICE_LOCATIONS[device_name],
                sensor,
                batch.index,
                i,
                timestamp_us,
                timestamp_us / 1_000_000,
                host_time,
                batch.rate_hz,
                *fields,
            ])

    with csv_lock:
        if _csv_writer is not None:
            _csv_writer.writerows(rows)


# ================= SENSOR SNAPSHOTS =================

def get_sensor_snapshot(frame_time):
    """Latest available IMU/sEMG reading per wearable for this camera frame."""

    snapshot = {}

    with sensor_lock:
        for name, streams in sensor_history.items():
            values = {}

            for sensor, history in streams.items():
                sample = next(
                    (
                        v for v in reversed(history)
                        if v["received_monotonic"] <= frame_time
                    ),
                    None,
                )

                if (
                    sample
                    and frame_time - sample["received_monotonic"]
                    <= MAX_SENSOR_AGE
                ):
                    values[sensor] = sample.copy()

            if values:
                snapshot[DEVICE_LOCATIONS[name]] = {
                    "device": name,
                    "sensors": values,
                }

    return snapshot


# ================= EMG PROCESSING =================

# no longer using old camera frame timestamp relative samples to avoid sample loss - might need to change for fusion


def get_emg_rms(device_name, frame_time=None, window=0.25):
    """
    Calculate sEMG RMS using the same logic as sensor_visualizer.py.

    Selects samples relative to the latest available sEMG sample,
    rather than relative to the camera frame timestamp.

    Returns:
        float: RMS in ADC counts
        None: Not enough data or stale sensor data
    """

    with sensor_lock:
        samples = list(sensor_history[device_name]["SEMG"])

    if len(samples) < 5:
        return None

    # Use the most recent sEMG sample as the time reference
    latest = samples[-1]

    # Check whether Bluetooth data is stale
    if time.monotonic() - latest["received_monotonic"] > 1.0:
        return None

    latest_time = latest["sample_monotonic_est"]

    # Same sample selection as the sensor visualizer
    recent_values = [
        float(sample["values"][0])
        for sample in samples
        if (
            0 <= latest_time - sample["sample_monotonic_est"] <= window
        )
    ]

    if len(recent_values) < 5:
        return None

    # Remove DC offset
    mean = sum(recent_values) / len(recent_values)

    # Calculate RMS
    rms = (
        sum((value - mean) ** 2 for value in recent_values)
        / len(recent_values)
    ) ** 0.5

    return rms


# ================= METRICS =================

def print_metrics():

    with sensor_lock:
        lines = [
            "\n========== BLUETOOTH CLASSIC METRICS =========="
        ]

        for name, device in stats.items():

            if (
                not device["connected"]
                and all(
                    s["received"] == 0
                    for s in device["streams"].values()
                )
            ):
                continue

            lines.append(
                f"\n{name} ({DEVICE_LOCATIONS[name]}), "
                f"connected: {device['connected']}"
            )

            for kind, stream in device["streams"].items():

                expected = stream["received"] + stream["missing"]

                loss = (
                    100 * stream["missing"] / expected
                    if expected else 0.0
                )

                age = (
                    f"{time.monotonic() - stream['last_received']:.1f}s"
                    if stream["last_received"] is not None
                    else "never"
                )

                lines.append(
                    f"  {SENSOR_TYPES[kind]}: "
                    f"{stream['received']} batches, "
                    f"{stream['samples']} samples, "
                    f"{stream['missing']} missing batches "
                    f"({loss:.2f}%), "
                    f"{stream['rate_hz'] or '--'} Hz nominal, "
                    f"{stream['restarts']} resets, "
                    f"{stream['out_of_order']} out-of-order, "
                    f"last received {age} ago"
                )

        lines.append(f"CSV: {LOG_FILE}")
        lines.append("===============================================\n")

    print("\n".join(lines), flush=True)

    with csv_lock:
        if _csv_file is not None:
            _csv_file.flush()