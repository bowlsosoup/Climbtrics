import csv
import struct
import threading
import time
import numpy as np
from collections import defaultdict, deque
from datetime import datetime

# ================= CONFIGURATION =================

DEVICE_NAMES = [f"climbtrics-imu-{i}" for i in range(1, 6)]
DEVICE_PLACEMENT = {
    "climbtrics-imu-1": "left_forearm",
    "climbtrics-imu-2": "right_forearm",
    "climbtrics-imu-3": "left_calf",
    "climbtrics-imu-4": "right_calf",
    "climbtrics-imu-5": "waist",
}

SENSOR_TYPES = {0: "ACCEL", 1: "GYRO", 2: "MAG", 3: "SEMG"}
BATCH_FORMAT = "<BBHI"    # version, count, batch seq, timestamp (us)
SAMPLE_FORMAT = "<BBIIhhh"  # type, reserved, seq, timestamp (us), x, y, z
BATCH_SIZE = struct.calcsize(BATCH_FORMAT)
SAMPLE_SIZE = struct.calcsize(SAMPLE_FORMAT)
MAX_SENSOR_AGE = 0.5  # seconds, based on hub receipt time (not synchronized clocks)
LOG_FILE = f"wearable_data/climbtrics_{datetime.now():%Y%m%d_%H%M%S}.csv"

# ================= SHARED SENSOR DATA =================

def create_stats():
    return {
        "sample_counts": defaultdict(int),
        "last_timestamps": {},
        "interval_sum": defaultdict(float),
        "interval_count": defaultdict(int),
        "last_sequence": None,
        "missing_sequences": 0,
        "out_of_order": 0,
        "last_batch_sequence": None,
        "missing_batches": 0,
        "out_of_order_batches": 0,
        "batch_count": 0,
        "notification_count": 0,
        "last_notification_time": None,
        "notification_interval_sum": 0.0,
        "notification_interval_count": 0,
        "invalid_packets": 0,
        "connected": False,
        "recording": False,
        "start_time": None,
    }


stats = {name: create_stats() for name in DEVICE_NAMES}
sensor_lock = threading.Lock()
sensor_history = {
    name: {kind: deque(maxlen=300) for kind in SENSOR_TYPES.values()}
    for name in DEVICE_NAMES
}

csv_file = None
writer = None


def open_log():
    global csv_file, writer
    csv_file = open(LOG_FILE, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "device", "sensor", "batch_sequence", "sequence", "timestamp_us",
        "timestamp_s", "x", "y", "z", "host_time_s"
    ])


def close_log():
    global csv_file, writer
    if csv_file is not None:
        csv_file.close()
        csv_file = None
        writer = None

# ============================================================
# EMG PROCESSING
# ============================================================

def get_emg_rms(device_name, frame_time, window=0.25):
    """Calculate RMS activation from recent raw sEMG samples."""

    with sensor_lock:
        history = list(sensor_history[device_name]["SEMG"])

    values = [
        sample["values"][0]
        for sample in history
        if 0 <= frame_time - sample["received_monotonic"] <= window
    ]

    if len(values) < 5:
        return None

    # Remove DC offset before calculating RMS
    mean = sum(values) / len(values)

    rms = (
        sum((value - mean) ** 2 for value in values)
        / len(values)
    ) ** 0.5

    return rms

# ================= BLE PACKET DECODING =================

def on_data(device_name, data):
    s = stats[device_name]
    if not s["recording"]:
        return

    now = time.monotonic()
    host_time = time.time()
    s["notification_count"] += 1

    if s["last_notification_time"] is not None:
        s["notification_interval_sum"] += now - s["last_notification_time"]
        s["notification_interval_count"] += 1
    s["last_notification_time"] = now

    if len(data) < BATCH_SIZE:
        s["invalid_packets"] += 1
        return

    version, count, batch_sequence, batch_timestamp_us = struct.unpack_from(
        BATCH_FORMAT, data, 0
    )
    if version != 1 or count == 0 or len(data) != BATCH_SIZE + count * SAMPLE_SIZE:
        s["invalid_packets"] += 1
        print(f"{device_name}: invalid batch ({len(data)} bytes, {count} samples)")
        return

    s["batch_count"] += 1
    previous = s["last_batch_sequence"]
    if previous is not None:
        gap = (batch_sequence - previous) & 0xFFFF
        if 1 < gap < 0x8000:
            s["missing_batches"] += gap - 1
        elif gap == 0 or gap >= 0x8000:
            s["out_of_order_batches"] += 1
    if previous is None or 0 < ((batch_sequence - previous) & 0xFFFF) < 0x8000:
        s["last_batch_sequence"] = batch_sequence

    for i in range(count):
        offset = BATCH_SIZE + i * SAMPLE_SIZE
        kind, _, sequence, timestamp_us, x, y, z = struct.unpack_from(
            SAMPLE_FORMAT, data, offset
        )
        if kind not in SENSOR_TYPES:
            s["invalid_packets"] += 1
            continue

        sensor = SENSOR_TYPES[kind]
        previous = s["last_sequence"]
        if previous is not None:
            gap = (sequence - previous) & 0xFFFFFFFF
            if 1 < gap < 0x80000000:
                s["missing_sequences"] += gap - 1
            elif gap == 0 or gap >= 0x80000000:
                s["out_of_order"] += 1
        if previous is None or 0 < ((sequence - previous) & 0xFFFFFFFF) < 0x80000000:
            s["last_sequence"] = sequence

        if sensor == "ACCEL":
            x, y, z = x / 100, y / 100, z / 100
        elif sensor == "GYRO":
            x, y, z = x / 1000, y / 1000, z / 1000
        elif sensor == "MAG":
            x, y, z = x / 10, y / 10, z / 10
        else:  # SEMG: raw reading is in x
            y, z = "", ""

        previous_ts = s["last_timestamps"].get(sensor)
        if previous_ts is not None:
            dt = ((timestamp_us - previous_ts) & 0xFFFFFFFF) / 1_000_000
            if 0 < dt < 10:
                s["interval_sum"][sensor] += dt
                s["interval_count"][sensor] += 1
        s["last_timestamps"][sensor] = timestamp_us
        s["sample_counts"][sensor] += 1

        with sensor_lock:
            sensor_history[device_name][sensor].append({
                "device_timestamp_us": timestamp_us,
                "received_monotonic": now,
                "values": (x,) if sensor == "SEMG" else (x, y, z),
                "sequence": sequence,
            })

        if writer is not None:
            writer.writerow([
                device_name, sensor, batch_sequence, sequence, timestamp_us,
                timestamp_us / 1_000_000, x, y, z, host_time
            ])


def get_sensor_snapshot(frame_time):
    """Latest samples received by the Pi before this camera frame."""
    snapshot = {}
    with sensor_lock:
        for name, streams in sensor_history.items():
            latest = {}
            for sensor, history in streams.items():
                sample = next(
                    (v for v in reversed(history) if v["received_monotonic"] <= frame_time),
                    None,
                )
                if sample is not None and frame_time - sample["received_monotonic"] <= MAX_SENSOR_AGE:
                    latest[sensor] = sample.copy()
            if latest:
                snapshot[DEVICE_PLACEMENT.get(name, name)] = {
                    "device": name,
                    "sensors": latest,
                }
    return snapshot


# ================= METRICS =================

def print_metrics():
    print("\n========== BLE METRICS ==========")
    total_samples = total_missing = total_batches = total_missing_batches = 0
    for name, s in stats.items():
        if not s["connected"] and not s["notification_count"]:
            continue

        received = sum(s["sample_counts"].values())
        missing = s["missing_sequences"]
        total_samples += received
        total_missing += missing
        total_batches += s["batch_count"]
        total_missing_batches += s["missing_batches"]
        expected = received + missing
        loss = 100 * missing / expected if expected else 0.0

        print(f"\n--- {name} ---")
        print(f"Connected: {s['connected']}")
        if s["start_time"] is not None:
            print(f"Elapsed: {time.monotonic() - s['start_time']:.1f} s")
        print(f"BLE notifications: {s['notification_count']}")
        print(f"Batches received: {s['batch_count']}")
        print(f"Missing batches: {s['missing_batches']}")
        print(f"Out-of-order batches: {s['out_of_order_batches']}")
        print(f"Samples received: {received}")
        print(f"Missing sequences: {missing}")
        print(f"Out-of-order samples: {s['out_of_order']}")
        print(f"Invalid packets: {s['invalid_packets']}")
        print(f"Estimated sample loss: {loss:.2f}%")
        if s["batch_count"]:
            print(f"Average samples per batch: {received / s['batch_count']:.2f}")

        print("Sensor sampling rates:")
        for sensor in SENSOR_TYPES.values():
            count = s["sample_counts"][sensor]
            n = s["interval_count"][sensor]
            rate = n / s["interval_sum"][sensor] if n else 0.0
            print(f"  {sensor:6s}: {rate:7.2f} Hz ({count} samples)" if n
                  else f"  {sensor:6s}: -- Hz ({count} samples)")

        n = s["notification_interval_count"]
        if n:
            avg_ms = 1000 * s["notification_interval_sum"] / n
            print(f"Avg BLE notification interval: {avg_ms:.2f} ms")

    expected = total_samples + total_missing
    loss = 100 * total_missing / expected if expected else 0.0
    print("\n========== TOTAL ==========")
    print(f"Connected devices: {sum(s['connected'] for s in stats.values())}")
    print(f"Batches received: {total_batches}")
    print(f"Missing batches: {total_missing_batches}")
    print(f"Samples received: {total_samples}")
    print(f"Missing sequences: {total_missing}")
    print(f"Estimated sample loss: {loss:.2f}%")
    print(f"Logging to: {LOG_FILE}")
    print("===========================\n")
    if csv_file is not None:
        csv_file.flush()