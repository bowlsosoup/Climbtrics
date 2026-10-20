import asyncio
import csv
import struct
import time
from datetime import datetime
from collections import defaultdict
from bleak import BleakClient, BleakScanner

# ================= CONFIGURATION =================

DEVICE_NAMES = [
    f"climbtrics-imu-{i}" for i in range(1, 6)
]

RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

LOG_FILE = f"climbtrics_{datetime.now():%Y%m%d_%H%M%S}.csv"

SCAN_TIMEOUT = 15
CONNECT_TIMEOUT = 20
METRICS_INTERVAL = 5

# ================= PACKET FORMATS =================

# Batch header: 8 bytes
# version, sample_count, batch_sequence, batch_timestamp_us
BATCH_FORMAT = "<BBHI"
BATCH_HEADER_SIZE = struct.calcsize(BATCH_FORMAT)

# Sensor sample: 16 bytes
# type, reserved, sequence, timestamp_us, x, y, z
SAMPLE_FORMAT = "<BBIIhhh"
SAMPLE_SIZE = struct.calcsize(SAMPLE_FORMAT)

SENSOR_TYPES = {
    0: "ACCEL",
    1: "GYRO",
    2: "MAG",
    3: "SEMG",
}

# ================= STATISTICS =================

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


stats = {
    name: create_stats()
    for name in DEVICE_NAMES
}

clients = {}

# ================= CSV =================

csv_file = open(LOG_FILE, "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "device",
    "sensor",
    "batch_sequence",
    "sequence",
    "timestamp_us",
    "timestamp_s",
    "x",
    "y",
    "z",
    "host_time_s"
])

# ================= BLE CALLBACK =================

def on_data(device_name, data):
    s = stats[device_name]

    if not s["recording"]:
        return

    host_time = time.time()
    now = time.monotonic()

    s["notification_count"] += 1

    # ================= BLE TIMING =================

    if s["last_notification_time"] is not None:
        dt = now - s["last_notification_time"]

        s["notification_interval_sum"] += dt
        s["notification_interval_count"] += 1

    s["last_notification_time"] = now

    # ================= BATCH HEADER =================

    if len(data) < BATCH_HEADER_SIZE:
        s["invalid_packets"] += 1
        print(
            f"{device_name}: Invalid packet length {len(data)}"
        )
        return

    (
        version,
        sample_count,
        batch_sequence,
        batch_timestamp_us
    ) = struct.unpack_from(BATCH_FORMAT, data, 0)

    expected_size = (
        BATCH_HEADER_SIZE +
        sample_count * SAMPLE_SIZE
    )

    if (
        version != 1
        or sample_count == 0
        or len(data) != expected_size
    ):
        s["invalid_packets"] += 1

        print(
            f"{device_name}: Invalid batch "
            f"(size={len(data)}, "
            f"expected={expected_size}, "
            f"version={version}, "
            f"count={sample_count})"
        )
        return

    s["batch_count"] += 1

    # ================= BATCH LOSS =================

    last_batch = s["last_batch_sequence"]

    if last_batch is not None:
        gap = (
            batch_sequence - last_batch
        ) & 0xFFFF

        if 1 < gap < 0x8000:
            s["missing_batches"] += gap - 1

        elif gap == 0 or gap >= 0x8000:
            s["out_of_order_batches"] += 1

    if (
        last_batch is None
        or 0 < ((batch_sequence - last_batch) & 0xFFFF) < 0x8000
    ):
        s["last_batch_sequence"] = batch_sequence

    # ================= DECODE SAMPLES =================

    for i in range(sample_count):

        offset = (
            BATCH_HEADER_SIZE +
            i * SAMPLE_SIZE
        )

        (
            sensor_type,
            reserved,
            sequence,
            timestamp_us,
            x,
            y,
            z
        ) = struct.unpack_from(
            SAMPLE_FORMAT,
            data,
            offset
        )

        if sensor_type not in SENSOR_TYPES:
            s["invalid_packets"] += 1
            continue

        sensor = SENSOR_TYPES[sensor_type]

        # ================= SAMPLE LOSS =================

        last_seq = s["last_sequence"]

        if last_seq is not None:
            gap = (sequence - last_seq) & 0xFFFFFFFF

            if 1 < gap < 0x80000000:
                s["missing_sequences"] += gap - 1

            elif gap == 0 or gap >= 0x80000000:
                s["out_of_order"] += 1

        if (
            last_seq is None
            or 0 < ((sequence - last_seq) & 0xFFFFFFFF)
            < 0x80000000
        ):
            s["last_sequence"] = sequence

        # ================= CONVERT VALUES =================

        if sensor == "ACCEL":
            x, y, z = x / 100, y / 100, z / 100

        elif sensor == "GYRO":
            x, y, z = x / 1000, y / 1000, z / 1000

        elif sensor == "MAG":
            x, y, z = x / 10, y / 10, z / 10

        elif sensor == "SEMG":
            y = ""
            z = ""

        # ================= SAMPLE TIMING =================

        if sensor in s["last_timestamps"]:

            dt_us = (
                timestamp_us -
                s["last_timestamps"][sensor]
            ) & 0xFFFFFFFF

            dt = dt_us / 1_000_000

            if 0 < dt < 10:
                s["interval_sum"][sensor] += dt
                s["interval_count"][sensor] += 1

        s["last_timestamps"][sensor] = timestamp_us
        s["sample_counts"][sensor] += 1

        # ================= CSV LOGGING =================

        writer.writerow([
            device_name,
            sensor,
            batch_sequence,
            sequence,
            timestamp_us,
            timestamp_us / 1_000_000,
            x,
            y,
            z,
            host_time
        ])


# ================= METRICS =================

async def print_metrics():
    while True:
        await asyncio.sleep(METRICS_INTERVAL)

        print("\n========== BLE METRICS ==========")

        total_samples = 0
        total_missing = 0
        total_batches = 0
        total_missing_batches = 0

        for name in DEVICE_NAMES:
            s = stats[name]

            if (
                not s["connected"]
                and not s["notification_count"]
            ):
                continue

            print(f"\n--- {name} ---")
            print(f"Connected: {s['connected']}")

            if s["start_time"] is not None:
                elapsed = time.monotonic() - s["start_time"]
                print(f"Elapsed: {elapsed:.1f} s")

            received = sum(s["sample_counts"].values())
            missing = s["missing_sequences"]
            expected = received + missing

            loss = (
                missing / expected * 100
                if expected else 0
            )

            total_samples += received
            total_missing += missing
            total_batches += s["batch_count"]
            total_missing_batches += s["missing_batches"]

            print(f"BLE notifications: {s['notification_count']}")
            print(f"Batches received: {s['batch_count']}")
            print(f"Missing batches: {s['missing_batches']}")
            print(
                f"Out-of-order batches: "
                f"{s['out_of_order_batches']}"
            )

            print(f"Samples received: {received}")
            print(f"Missing sequences: {missing}")
            print(f"Out-of-order samples: {s['out_of_order']}")
            print(f"Invalid packets: {s['invalid_packets']}")
            print(f"Estimated sample loss: {loss:.2f}%")

            if s["batch_count"]:
                avg_samples = received / s["batch_count"]

                print(
                    f"Average samples per batch: "
                    f"{avg_samples:.2f}"
                )

            print("\nSensor sampling rates:")

            for sensor in SENSOR_TYPES.values():
                count = s["sample_counts"][sensor]
                interval_count = s["interval_count"][sensor]

                if interval_count:
                    avg_dt = (
                        s["interval_sum"][sensor]
                        / interval_count
                    )

                    rate = 1 / avg_dt

                    print(
                        f"  {sensor:6s}: "
                        f"{rate:7.2f} Hz "
                        f"({count} samples)"
                    )
                else:
                    print(
                        f"  {sensor:6s}: "
                        f"-- Hz ({count} samples)"
                    )

            if s["notification_interval_count"]:
                avg_interval = (
                    s["notification_interval_sum"]
                    / s["notification_interval_count"]
                )

                print(
                    f"\nAvg BLE notification interval: "
                    f"{avg_interval * 1000:.2f} ms"
                )

        total_expected = total_samples + total_missing

        total_loss = (
            total_missing / total_expected * 100
            if total_expected else 0
        )

        print("\n========== TOTAL ==========")
        print(
            f"Connected devices: "
            f"{sum(s['connected'] for s in stats.values())}"
        )
        print(f"Batches received: {total_batches}")
        print(f"Missing batches: {total_missing_batches}")
        print(f"Samples received: {total_samples}")
        print(f"Missing sequences: {total_missing}")
        print(f"Estimated sample loss: {total_loss:.2f}%")
        print(f"Logging to: {LOG_FILE}")
        print("===========================\n")

        csv_file.flush()


# ================= DEVICE CONNECTION =================

async def connect_device(device_name, device):
    client = None

    try:
        client = BleakClient(
            device,
            timeout=CONNECT_TIMEOUT
        )

        await client.connect()

        await client.start_notify(
            TX_UUID,
            lambda sender, data, name=device_name:
                on_data(name, data)
        )

        clients[device_name] = client
        stats[device_name]["connected"] = True

        print(f"Connected: {device_name}")
        return True

    except Exception as e:
        print(f"Connection failed ({device_name}): {e}")

        if client is not None and client.is_connected:
            try:
                await client.disconnect()
            except Exception:
                pass

        return False


# ================= START RECORDING =================

async def start_device(device_name, client):
    new_stats = create_stats()
    new_stats["connected"] = True
    new_stats["recording"] = True
    new_stats["start_time"] = time.monotonic()

    stats[device_name] = new_stats

    try:
        await client.write_gatt_char(
            RX_UUID,
            b"r",
            response=True
        )

        print(f"Recording started: {device_name}")
        return True

    except Exception as e:
        stats[device_name]["recording"] = False

        print(f"Start failed ({device_name}): {e}")
        return False


# ================= STOP RECORDING =================

async def stop_device(device_name, client):
    stats[device_name]["recording"] = False

    try:
        if client.is_connected:
            await client.write_gatt_char(
                RX_UUID,
                b"s",
                response=True
            )

            await client.stop_notify(TX_UUID)

            await client.disconnect()

        print(f"Disconnected: {device_name}")

    except Exception as e:
        print(f"Stop error ({device_name}): {e}")

        try:
            if client.is_connected:
                await client.disconnect()
        except Exception:
            pass

    finally:
        stats[device_name]["connected"] = False


# ================= MAIN =================

async def main():
    print("Scanning for Climbtrics wearables...")

    found = {}

    def detection_callback(device, advertisement_data):
        name = advertisement_data.local_name or device.name

        if name in DEVICE_NAMES:
            found[name] = device

    async with BleakScanner(
        detection_callback=detection_callback
    ):
        await asyncio.sleep(SCAN_TIMEOUT)

    print(f"\nFound {len(found)} wearable(s):")

    for name in found:
        print(f"  {name}")

    if not found:
        print("No wearables found.")
        return

    # ================= CONNECT =================

    print("\nConnecting to wearables...")

    await asyncio.gather(*[
        connect_device(name, device)
        for name, device in found.items()
    ])

    if not clients:
        print("No successful connections.")
        return

    print(
        f"\nConnected to {len(clients)} wearable(s)."
    )

    # ================= START =================

    print("\nStarting recordings...")

    await asyncio.gather(*[
        start_device(name, client)
        for name, client in clients.items()
    ])

    print(f"\nLogging to: {LOG_FILE}")
    print("Press Ctrl+C to stop.\n")

    metrics_task = asyncio.create_task(print_metrics())

    # ================= MONITOR =================

    try:
        while True:
            connected_count = 0

            for name, client in clients.items():
                is_connected = client.is_connected
                stats[name]["connected"] = is_connected

                if is_connected:
                    connected_count += 1
                else:
                    stats[name]["recording"] = False

            if connected_count == 0:
                print("All wearables disconnected.")
                break

            await asyncio.sleep(0.5)

    finally:
        metrics_task.cancel()

        try:
            await metrics_task
        except asyncio.CancelledError:
            pass

        # ================= STOP =================

        print("\nStopping all recordings...")

        await asyncio.gather(*[
            stop_device(name, client)
            for name, client in clients.items()
        ], return_exceptions=True)

        csv_file.flush()


# ================= RUN =================

try:
    asyncio.run(main())

except KeyboardInterrupt:
    print("\nRecording stopped by user.")

finally:
    csv_file.flush()
    csv_file.close()
    print(f"Data saved to {LOG_FILE}")