"""Decode and buffer Climbtrics BLE IMU/sEMG batches."""

import csv
import math
from pathlib import Path
import threading
import time
from collections import deque
from datetime import datetime

from ble_clock import update_clock_fit

from wearable_layout import DEVICE_BY_LIMB, DEVICE_LOCATIONS, RELAY_DEVICE

# ================= CONFIGURATION =================

DEVICE_NAMES = list(DEVICE_LOCATIONS)
SENSOR_TYPES = {1: "SEMG", 2: "IMU"}
JITTER_IMU_DEVICES = tuple(DEVICE_BY_LIMB[limb] for limb in (
    "left_forearm", "right_forearm", "left_calf", "right_calf",
))
# DEFAULT_BT_DEVICES = ("climbtrics-imu-1", "climbtrics-imu-2", RELAY_DEVICE)
DEFAULT_BT_DEVICES = ("climbtrics-imu-1", "climbtrics-imu-2", "climbtrics-imu-3", "climbtrics-imu-4", "climbtrics-imu-5")

JITTER_MOTION_WINDOW_S = 0.20
JITTER_ACCEL_COMPARISON_S = 0.10

MAX_SENSOR_AGE = 0.5
HISTORY_LENGTH = 12000
# The separate, compact IMU buffer is bounded both by sample count and time.
IMU_BUFFER_SECONDS = 3.0
IMU_BUFFER_MAXLEN = 600  # at most 600 samples per wearable
CLOCK_WINDOW = 80       # recent packet-delay observations per wearable
CLOCK_MIN_BATCHES = 8
CLOCK_MAX_SPREAD_S = 0.15

LOG_FILE = f"wearable_data/climbtrics_{datetime.now():%Y%m%d_%H%M%S}.csv"

# ================= SHARED SENSOR DATA =================

sensor_lock = threading.Lock()
imu_changed = threading.Condition(sensor_lock)
imu_history = {name: deque(maxlen=IMU_BUFFER_MAXLEN) for name in DEVICE_NAMES}
clock_candidates = {name: deque(maxlen=CLOCK_WINDOW) for name in DEVICE_NAMES}
handshake_offsets = {name: None for name in DEVICE_NAMES}
clock_fits = {name: None for name in DEVICE_NAMES}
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
        "session": 0,
        "pi_clock_writes": 0,
        "pi_clock_sent_at": None,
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

    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    _csv_file = open(LOG_FILE, "a", newline="")
    _csv_writer = csv.writer(_csv_file)
    if _csv_file.tell():
        return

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
        "sample_monotonic_s", "received_monotonic_s", "pi_timestamp",
    ])


def close_log():
    global _csv_file, _csv_writer

    with csv_lock:
        if _csv_file is not None:
            _csv_file.close()

        _csv_file = None
        _csv_writer = None


def set_connected(device_name, connected, *, clock_offset_s=None, keep_timing=False,
                  clock_observation=None, refit=False):
    """Give each new subscription a generation, even if a retry kept the previous clock fit."""
    with sensor_lock:
        device = stats[device_name]
        device["connected"] = connected
        if not connected:
            device["pi_clock_writes"] = 0
            device["pi_clock_sent_at"] = None
        if connected:
            device["session"] += 1
            if not refit and not keep_timing:
                for stream in device["streams"].values():
                    # A reboot resets batch indices even when version 2 keeps
                    # timestamps advancing on the Pi clock.
                    stream["last_index"] = None
                    stream["last_timestamp_us"] = None
            if not keep_timing:
                previous = clock_fits[device_name] if refit else None
                clock_fits[device_name] = (update_clock_fit(previous, clock_observation)
                                           if clock_observation else None)
                if clock_observation:
                    clock_offset_s = clock_fits[device_name].offset_s
                handshake_offsets[device_name] = clock_offset_s
                clock_candidates[device_name].clear()
                imu_history[device_name].clear()
        imu_changed.notify_all()
        return device["session"]


def refresh_clock(device_name, session, observation):
    """Update a live subscription and its buffered samples on the same clock."""
    with sensor_lock:
        device = stats[device_name]
        if not device["connected"] or device["session"] != session:
            return
        previous = clock_fits[device_name]
        if previous is not None and observation.device_s <= previous.observations[-1].device_s:
            return  # A reconnect or a timestamp reset starts a new clock epoch.
        fit = update_clock_fit(previous, observation)
        clock_fits[device_name] = fit
        handshake_offsets[device_name] = fit.offset_s
        buffer = imu_history[device_name]
        for sample in buffer:
            if not sample["pi_timestamp"]:
                sample["host_aligned_time"] = fit.host_time(sample["device_timestamp_us"] / 1e6)
                sample["clock_ready"] = True
        if not buffer and clock_candidates[device_name]:
            # The latest raw sample may outlive the pose buffer.
            sample = sensor_history[device_name]["IMU"][-1]
            if not sample["pi_timestamp"]:
                sample["host_aligned_time"] = fit.host_time(sample["device_timestamp_us"] / 1e6)
                sample["clock_ready"] = True
        imu_changed.notify_all()
        return fit


def get_clock_fit(device_name):
    with sensor_lock:
        return clock_fits[device_name]


def record_pi_clock_write(device_name, sent_at):
    """Record a BLE-acknowledged write for the timing diagnostic."""
    with sensor_lock:
        device = stats[device_name]
        if device["connected"]:
            device["pi_clock_writes"] = device.get("pi_clock_writes", 0) + 1
            device["pi_clock_sent_at"] = sent_at


# ================= PROCESS SENSOR BATCHES =================

def on_batch(device_name, batch, received=None, host_time=None, session=None):
    """Store one validated batch from bluetooth.py.

    kind=1: one uint16 raw sEMG sample
    kind=2: seven float32 values (qw, qx, qy, qz, ax, ay, az)

    Batch timestamp describes its first sample.
    rate_hz gives nominal sample spacing (configured on the receiver for
    compact firmware; transmitted by legacy firmware).
    """

    kind = batch.kind
    sensor = SENSOR_TYPES[kind]

    received = time.monotonic() if received is None else received
    host_time = time.time() if host_time is None else host_time
    count = len(batch.samples)

    with sensor_lock:
        # A queued batch from before reconnect belongs to a different clock fit.
        if session is not None and session != stats[device_name]["session"]:
            return
        stream = stats[device_name]["streams"][kind]

        old_index = stream["last_index"]
        old_timestamp = stream["last_timestamp_us"]
        clock_changed = stream.get("pi_timestamp") != batch.pi_timestamp

        # Track missing, duplicate and out-of-order batches
        if not clock_changed and old_timestamp is not None and batch.timestamp_us < old_timestamp:
            stream["restarts"] += 1

        elif old_index is not None and not clock_changed:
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
        stream["pi_timestamp"] = batch.pi_timestamp
        stream["received"] += 1
        stream["samples"] += count
        stream["rate_hz"] = batch.rate_hz
        stream["last_received"] = received

        rows = []

        # For uptime packets, keep arrival-based offset candidates as a fallback.
        # For Pi-clock packets, the same difference measures delivery delay.
        if kind == 2:
            last_dev_s = (batch.timestamp_us + round(
                (count - 1) * 1_000_000 / batch.rate_hz
            )) / 1_000_000.0
            candidate = received - last_dev_s
            offsets = clock_candidates[device_name]
            if clock_changed:
                offsets.clear()
                imu_history[device_name].clear()
            elif (not batch.pi_timestamp and offsets and old_timestamp is not None and
                    batch.timestamp_us < old_timestamp):
                handshake_offsets[device_name] = None
                clock_fits[device_name] = None
                offsets.clear()
                imu_history[device_name].clear()
            offset = handshake_offsets[device_name]
            fit = clock_fits[device_name]
            if not batch.pi_timestamp and offset is None and offsets and candidate < min(offsets) - 0.5:
                # Sudden clock discontinuity (e.g. wearable restarted).
                offsets.clear()
                imu_history[device_name].clear()
            offsets.append(candidate)
            jitter = max(offsets) - min(offsets)
            clock_ready = batch.pi_timestamp or offset is not None
            if not clock_ready:
                # Fallback for devices without a successful two-way exchange.
                offset = min(offsets)
                clock_ready = len(offsets) >= CLOCK_MIN_BATCHES and jitter <= CLOCK_MAX_SPREAD_S

        # Forwarded sEMG and IMU batches share the relay's acquisition clock.
        relay_semg_fit = clock_fits[device_name] if kind == 1 and batch.source else None

        # Process each sample in the batch
        for i, sample in enumerate(batch.samples):

            timestamp_us = (
                batch.timestamp_us
                + round(i * 1_000_000 / batch.rate_hz)
            )
            timestamp_s = timestamp_us / 1e6

            # Version 2 stamps both IMU and sEMG on the Pi's clock.
            if batch.pi_timestamp:
                sample_time_est = timestamp_s
            elif relay_semg_fit is not None:
                sample_time_est = relay_semg_fit.host_time(timestamp_s)
            else:
                sample_time_est = received - (count - 1 - i) / batch.rate_hz

            item = {
                "device_timestamp_us": timestamp_us,
                "pi_timestamp": batch.pi_timestamp,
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
                if batch.pi_timestamp:
                    item["host_aligned_time"] = timestamp_s
                else:
                    item["host_aligned_time"] = fit.host_time(timestamp_s) if fit else timestamp_s + offset
                item["clock_ready"] = clock_ready
                item["clock_jitter_s"] = jitter
                imu_history[device_name].append(item)

            sensor_history[device_name][sensor].append(item)

            rows.append([
                device_name,
                DEVICE_LOCATIONS[device_name],
                sensor,
                batch.index,
                i,
                timestamp_us,
                timestamp_s,
                host_time,
                batch.rate_hz,
                *fields,
                item.get("host_aligned_time", sample_time_est), received, batch.pi_timestamp,
            ])

        if kind == 2:
            imu_changed.notify_all()

    with csv_lock:
        if _csv_writer is not None:
            _csv_writer.writerows(rows)


# ================= SENSOR SNAPSHOTS =================

def get_connection_status():
    """Current BLE connection state by body location, independent of sample age."""
    with sensor_lock:
        return {limb: stats[name]["connected"] for name, limb in DEVICE_LOCATIONS.items()}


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


# ================= IMU HISTORY FOR POSE FUSION =================

def latest_imu_age(device_name, now):
    """Age of the newest IMU sample on the Pi clock, including a stalled stream."""
    with sensor_lock:
        # Candidates are cleared at the start of each timing session. The raw
        # history retains the last sample even after it ages out of pose history.
        if not clock_candidates[device_name]:
            return None
        sample = sensor_history[device_name]["IMU"][-1]
        return now - sample["host_aligned_time"]


def get_imu_samples(frame_time, before_s=0.40, after_s=0.10):
    """Nonblocking snapshot for timestamp interpolation around camera capture."""
    samples, _ = get_imu_frame_data(frame_time, frame_time, before_s, after_s)
    return samples


def get_imu_frame_data(frame_time, pose_time, before_s, after_s, timing_limbs=()):
    """Take one snapshot for pairing and for diagnosing samples outside its window."""
    result, timing = {}, {}
    with sensor_lock:
        for name, buffer in imu_history.items():
            limb = DEVICE_LOCATIONS[name]
            # Time-bound storage even when packet rate is low.
            while buffer and frame_time - buffer[0]["received_monotonic"] > IMU_BUFFER_SECONDS:
                buffer.popleft()
            if pose_time is not None:
                recent = [dict(s) for s in buffer if
                          frame_time - before_s <= s["host_aligned_time"] <= frame_time + after_s]
                if recent:
                    result[limb] = recent
            if limb in timing_limbs:
                # Keep near misses out of the samples used by fusion and coaching.
                nearest = None if pose_time is None else min(
                    buffer, key=lambda s: abs(s["host_aligned_time"] - pose_time), default=None
                )
                offsets = clock_candidates[name]
                stream = stats[name]["streams"][2]
                received = stream["last_received"] if offsets else None
                timing[limb] = dict(nearest=dict(nearest) if nearest is not None else None,
                                    connected=stats[name]["connected"],
                                    pi_clock_writes=stats[name].get("pi_clock_writes", 0),
                                    pi_clock_sent_at=stats[name].get("pi_clock_sent_at"),
                                    handshake=handshake_offsets[name] is not None or
                                    bool(offsets and stream.get("pi_timestamp")),
                                    pi_timestamp=bool(offsets and stream.get("pi_timestamp")),
                                    clock_fit=clock_fits[name] if stats[name]["connected"] else None,
                                    packet_age_s=None if received is None else max(0., frame_time - received),
                                    batches_needed=max(0, CLOCK_MIN_BATCHES - len(offsets)))
    return result, timing


def closest_imu_sample(samples, pose_time, max_delta_s):
    return min((sample for sample in samples if sample.get("clock_ready")
                and abs(sample["host_aligned_time"] - pose_time) <= max_delta_s),
               key=lambda sample: abs(sample["host_aligned_time"] - pose_time),
               default=None)


def wait_for_imu_samples(limbs, pose_time, *, deadline, max_delta_s, target_delta_s):
    """Give the named limbs one shared deadline for a near-time IMU sample."""
    devices = {limb: name for name, limb in DEVICE_LOCATIONS.items() if limb in limbs}
    with imu_changed:
        while True:
            matches = {}
            waiting = False
            for limb, name in devices.items():
                if not stats[name]["connected"]:
                    continue
                samples = imu_history[name]
                best = closest_imu_sample(samples, pose_time, max_delta_s)
                if best is not None:
                    matches[limb] = dict(best)
                # Once the stream reaches the pose, later samples cannot
                # improve the closest match on a normally advancing clock.
                reached_pose = any(sample.get("clock_ready")
                                   and sample["host_aligned_time"] >= pose_time
                                   for sample in reversed(samples))
                near = best is not None and abs(best["host_aligned_time"] - pose_time) <= target_delta_s
                waiting |= not (near or reached_pose)

            remaining = deadline - time.monotonic()
            if not waiting or remaining <= 0:
                return matches
            imu_changed.wait(remaining)


def imu_motion_detected(imu_samples, frame_time, threshold_m_s2, *, device=None):
    """Check one configured wearable, or either wearable when device is omitted."""
    history_s = JITTER_MOTION_WINDOW_S + JITTER_ACCEL_COMPARISON_S
    for name in JITTER_IMU_DEVICES:
        if device is not None and name != device:
            continue
        recent = []
        for sample in imu_samples.get(DEVICE_LOCATIONS[name], ()):
            time_key = ("host_aligned_time" if sample.get("clock_ready")
                        else "sample_monotonic_est")
            sample_time = sample.get(time_key)
            if (sample_time is None
                    or not 0 <= frame_time - sample_time <= history_s):
                continue

            accel = sample.get("accel", ())
            if len(accel) == 3 and all(math.isfinite(axis) for axis in accel):
                recent.append((sample_time, accel))

        # Comparing sensor-frame vectors cancels steady gravity and bias, while
        # quick turns and changes in linear acceleration can both trip the gate.
        previous = deque()
        for sample_time, accel in sorted(recent):
            while previous and sample_time - previous[0][0] > JITTER_ACCEL_COMPARISON_S:
                previous.popleft()
            if (frame_time - sample_time <= JITTER_MOTION_WINDOW_S
                    and any(old_time < sample_time and math.dist(accel, old_accel) >= threshold_m_s2
                            for old_time, old_accel in previous)):
                return True
            previous.append((sample_time, accel))
    return False


# ================= EMG PROCESSING =================

# no longer using old camera frame timestamp relative samples to avoid sample loss - might need to change for fusion


def emg_window_features(values):
    """Keep raw RMS for logging, but never classify ADC rails as activation."""
    values = [float(value) for value in values]
    if len(values) < 5 or not all(math.isfinite(value) for value in values):
        return dict(rms=None, dc=None, status="insufficient data")
    mean = sum(values) / len(values)
    rms = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    clipped = sum(value <= 5 or value >= 4090 for value in values)
    ordered = sorted(values)
    n = len(ordered)
    dc = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
    return dict(rms=rms, dc=dc, clipped_fraction=clipped / n,
                status="clipped" if clipped else "ok")


def get_emg_features(device_name, frame_time=None, window=0.25):
    with sensor_lock:
        samples = list(sensor_history[device_name]["SEMG"])
    if not samples or time.monotonic() - samples[-1]["received_monotonic"] > 1.0:
        return dict(rms=None, dc=None, status="missing or stale")
    latest_time = samples[-1]["sample_monotonic_est"]
    result = emg_window_features(sample["values"][0] for sample in samples
                                if 0 <= latest_time - sample["sample_monotonic_est"] <= window)
    result["sample_time"] = latest_time
    return result


def get_emg_rms(device_name, frame_time=None, window=0.25):
    features = get_emg_features(device_name, frame_time, window)
    return features["rms"] if features["status"] == "ok" else None


# ================= METRICS =================

def print_metrics():

    with sensor_lock:
        lines = [
            "\n========== BLE METRICS =========="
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
