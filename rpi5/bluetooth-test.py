import asyncio
import time
from datetime import datetime
from bleak import BleakClient, BleakScanner
import subprocess

# ============================================================
# SETTINGS
# ============================================================

# Change from 1 to 5
NUM_ESP32S = 2

DEVICE_PREFIX = "climbtrics-imu"

SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

TEST_TIME = 60  # seconds

DATA_FILE = "bluetooth_data.txt"

AUDIO_FILE = "sample.wav"
AUDIO_INTERVAL = 5  # seconds

# ============================================================
# STATS
# ============================================================

stats = {}

for i in range(1, NUM_ESP32S + 1):
    name = f"{DEVICE_PREFIX}-{i}"

    stats[name] = {
        "notifications": 0,
        "bytes": 0,
        "last_time": None,
        "max_gap": 0,
        "interval_notifications": 0,
        "interval_bytes": 0
    }


# ============================================================
# CONNECT TO ONE ESP32
# ============================================================

async def connect_device(device, data_file):

    name = device.name

    print(f"Connecting to {name}...")

    try:

        async with BleakClient(device) as client:

            print(f"{name}: CONNECTED")

            def notification(sender, data):

                now = time.monotonic()

                device_stats = stats[name]

                # ---------------------------------------------
                # Update metrics
                # ---------------------------------------------

                device_stats["notifications"] += 1
                device_stats["bytes"] += len(data)

                device_stats["interval_notifications"] += 1
                device_stats["interval_bytes"] += len(data)


                # ---------------------------------------------
                # Measure time between notifications
                # ---------------------------------------------

                if device_stats["last_time"] is not None:

                    gap = (
                        now
                        - device_stats["last_time"]
                    ) * 1000

                    device_stats["max_gap"] = max(
                        device_stats["max_gap"],
                        gap
                    )

                device_stats["last_time"] = now


                # ---------------------------------------------
                # Decode incoming BLE data
                # ---------------------------------------------

                message = data.decode(
                    "utf-8",
                    errors="replace"
                )


                # ---------------------------------------------
                # Write incoming data to file
                # ---------------------------------------------

                timestamp = datetime.now().isoformat(
                    timespec="milliseconds"
                )

                data_file.write(
                    f"[{timestamp}] "
                    f"[{name}] "
                    f"{message}"
                )

                if not message.endswith("\n"):
                    data_file.write("\n")

                data_file.flush()


            # -----------------------------------------------
            # Start notifications
            # -----------------------------------------------

            await client.start_notify(
                TX_UUID,
                notification
            )


            # Tell ESP32 to start streaming
            await client.write_gatt_char(
                RX_UUID,
                b"r",
                response=True
            )


            # Stay connected for duration of test
            await asyncio.sleep(TEST_TIME)


            await client.stop_notify(
                TX_UUID
            )

            print(f"{name}: test complete")


    except Exception as e:

        print(f"{name}: ERROR: {e}")


# ============================================================
# PRINT METRICS TO TERMINAL
# ============================================================

async def print_metrics(start_time):

    previous_time = start_time

    while True:

        await asyncio.sleep(1)

        now = time.monotonic()

        elapsed = now - start_time
        interval = now - previous_time

        previous_time = now


        print()
        print(
            f"========== {elapsed:.1f} s =========="
        )


        total_notifications_per_s = 0
        total_bytes_per_s = 0


        for name, device_stats in stats.items():

            notifications_per_second = (
                device_stats["interval_notifications"]
                / interval
            )

            bytes_per_second = (
                device_stats["interval_bytes"]
                / interval
            )


            total_notifications_per_s += (
                notifications_per_second
            )

            total_bytes_per_s += (
                bytes_per_second
            )


            print(
                f"{name}: "
                f"{notifications_per_second:6.1f} notif/s | "
                f"{bytes_per_second:8.1f} B/s | "
                f"max gap {device_stats['max_gap']:7.2f} ms | "
                f"total notif {device_stats['notifications']}"
            )


            # Reset interval counters
            device_stats["interval_notifications"] = 0
            device_stats["interval_bytes"] = 0


        print(
            f"TOTAL: "
            f"{total_notifications_per_s:6.1f} notif/s | "
            f"{total_bytes_per_s:8.1f} B/s"
        )


        if elapsed >= TEST_TIME:
            break

# ============================================================
# PLAY AUDIO THROUGH SHOKZ EVERY 5 SECONDS
# ============================================================

async def play_audio(start_time):

    next_play = AUDIO_INTERVAL

    while True:

        elapsed = time.monotonic() - start_time

        if elapsed >= TEST_TIME:
            break

        if elapsed >= next_play:

            print()
            print(
                f"[{elapsed:.1f}s] "
                f"Playing {AUDIO_FILE} through Shokz..."
            )

            try:
                process = await asyncio.create_subprocess_exec(
                    "pw-play",
                    AUDIO_FILE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE
                )

                _, stderr = await process.communicate()

                if process.returncode != 0:
                    print(
                        "Audio error:",
                        stderr.decode(
                            "utf-8",
                            errors="replace"
                        )
                    )

            except Exception as e:
                print(f"Audio error: {e}")

            next_play += AUDIO_INTERVAL

        await asyncio.sleep(0.1)

# ============================================================
# MAIN
# ============================================================

async def main():

    if NUM_ESP32S < 1 or NUM_ESP32S > 5:

        print(
            "NUM_ESP32S must be between 1 and 5"
        )

        return


    expected_names = [
        f"{DEVICE_PREFIX}-{i}"
        for i in range(
            1,
            NUM_ESP32S + 1
        )
    ]


    print()
    print("Looking for:")

    for name in expected_names:
        print(f"  {name}")


    print()
    print("Scanning for ESP32s...")


    # ========================================================
    # SCAN
    # ========================================================

    results = await BleakScanner.discover(
        timeout=10,
        return_adv=True,
        service_uuids=[SERVICE_UUID]
    )


    devices = {}


    for device, advertisement in results.values():

        name = (
            advertisement.local_name
            or device.name
        )

        if name in expected_names:
            devices[name] = device


    # ========================================================
    # CHECK DEVICES
    # ========================================================

    print()

    for name in expected_names:

        if name in devices:

            print(
                f"FOUND: {name} "
                f"({devices[name].address})"
            )

        else:

            print(
                f"NOT FOUND: {name}"
            )


    if len(devices) != NUM_ESP32S:

        print()

        print(
            f"Expected {NUM_ESP32S} devices "
            f"but found {len(devices)}."
        )

        return


    # ========================================================
    # OPEN DATA FILE
    # ========================================================

    with open(
        DATA_FILE,
        "w",
        encoding="utf-8",
        buffering=1
    ) as data_file:


        data_file.write(
            f"# BLE Test Started: "
            f"{datetime.now().isoformat()}\n"
        )

        data_file.write(
            f"# Number of ESP32s: "
            f"{NUM_ESP32S}\n"
        )

        data_file.write(
            f"# Test duration: "
            f"{TEST_TIME} seconds\n\n"
        )


        print()
        print(
            f"Starting {TEST_TIME} second test "
            f"with {NUM_ESP32S} ESP32(s)..."
        )

        print(
            f"Incoming BLE data -> {DATA_FILE}"
        )

        print(
            "Metrics will print below once per second."
        )

        print()


        start_time = time.monotonic()


        # ====================================================
        # START ALL BLE CONNECTIONS
        # ====================================================

        connection_tasks = [

            asyncio.create_task(
                connect_device(
                    devices[name],
                    data_file
                )
            )

            for name in expected_names
        ]


        metrics_task = asyncio.create_task(
            print_metrics(
                start_time
            )
        )


        audio_task = asyncio.create_task(
            play_audio(start_time)
        )


        await asyncio.gather(
            *connection_tasks,
            metrics_task,
            audio_task
        )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_time = (
        time.monotonic()
        - start_time
    )


    print()
    print("========================================")
    print("BLE TEST COMPLETE")
    print("========================================")

    print(
        f"Test time: {total_time:.1f} s"
    )


    for name in expected_names:

        s = stats[name]

        print()

        print(name)

        print(
            f"  Notifications: {s['notifications']}"
        )

        print(
            f"  Bytes:         {s['bytes']}"
        )

        print(
            f"  Max gap:       {s['max_gap']:.2f} ms"
        )


    print()

    print(
        f"Raw BLE data saved to: {DATA_FILE}"
    )

    print("========================================")


# ============================================================
# RUN
# ============================================================

asyncio.run(main())