import cv2
import numpy as np
import time
import asyncio
import threading
import math
import subprocess
from datetime import datetime
import os
from pathlib import Path
import mediapipe as mp
from bleak import BleakClient, BleakScanner


# ============================================================
# SETTINGS
# ============================================================

# Change from 1 to 5
NUM_ESP32S = 2

DEVICE_PREFIX = "climbtrics-imu"

SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

DATA_FILE = "bluetooth_data.txt"

# ESP32 timestamps should increase by this much
EXPECTED_SAMPLE_PERIOD = 0.05

# Floating point tolerance
TIMESTAMP_TOLERANCE = 0.01
RPI5 = Path(__file__).resolve().parent.parent          # test_files -> rpi5
MODEL_PATH = str(RPI5 / "mx_models" / "pose_landmarker_lite.task")
# MODEL_PATH = "pose_landmarker_lite.task"

# Shokz audio
AUDIO_FILE = "sample.wav"
AUDIO_INTERVAL = 5  # seconds

# ============================================================
# GLOBAL CONTROL
# ============================================================

stop_event = threading.Event()

stats_lock = threading.Lock()
file_lock = threading.Lock()


# ============================================================
# BLUETOOTH STATS
# ============================================================

ble_stats = {}

for i in range(1, NUM_ESP32S + 1):

    name = f"{DEVICE_PREFIX}-{i}"

    ble_stats[name] = {
        "connected": False,

        # BLE notification stats
        "notifications": 0,
        "bytes": 0,

        # Complete sensor samples
        "samples": 0,
        "interval_samples": 0,
        "interval_bytes": 0,

        # Packet checking
        "last_sensor_time": None,
        "missed_samples": 0,
        "timestamp_errors": 0,

        # Host-side arrival gap
        "last_receive_time": None,
        "max_receive_gap_ms": 0.0,
    }


# ============================================================
# LINE BUFFER
# ============================================================
#
# A BLE notification is not guaranteed to equal exactly one
# CSV row, so reconstruct complete newline-delimited rows.
# ============================================================

class LineBuffer:

    def __init__(self):
        self.pending = bytearray()

    def feed(self, data):

        self.pending.extend(data)

        if len(self.pending) > 8192:
            self.pending.clear()
            raise ValueError("BLE text buffer overflow")

        lines = []

        while b"\n" in self.pending:

            raw, _, rest = self.pending.partition(b"\n")

            self.pending = bytearray(rest)

            line = raw.decode(
                "utf-8",
                errors="replace"
            ).strip()

            lines.append(line)

        return lines


# ============================================================
# PROCESS ONE COMPLETE BLE LINE
# ============================================================

def process_ble_line(name, line, data_file):

    if not line:
        return


    # --------------------------------------------------------
    # Write received data to file
    # --------------------------------------------------------

    timestamp = datetime.now().isoformat(
        timespec="milliseconds"
    )

    with file_lock:

        data_file.write(
            f"[{timestamp}] "
            f"[{name}] "
            f"{line}\n"
        )

        data_file.flush()


    # Ignore comments/calibration information
    if line.startswith("#"):
        return

    # Ignore header
    if line.startswith("time_s"):
        return


    # --------------------------------------------------------
    # First CSV value should be sensor timestamp
    # --------------------------------------------------------

    fields = line.split(",")

    try:
        sensor_time = float(fields[0])

    except (ValueError, IndexError):

        with stats_lock:
            ble_stats[name]["timestamp_errors"] += 1

        return


    if not math.isfinite(sensor_time):

        with stats_lock:
            ble_stats[name]["timestamp_errors"] += 1

        return


    receive_time = time.monotonic()


    # --------------------------------------------------------
    # Update statistics
    # --------------------------------------------------------

    with stats_lock:

        s = ble_stats[name]

        s["samples"] += 1
        s["interval_samples"] += 1


        # ====================================================
        # CHECK SENSOR TIMESTAMP
        # ====================================================

        if s["last_sensor_time"] is not None:

            delta = sensor_time - s["last_sensor_time"]


            # Normal case should be approximately 0.05
            if delta > (
                EXPECTED_SAMPLE_PERIOD
                + TIMESTAMP_TOLERANCE
            ):

                # Example:
                #
                # previous = 0.10
                # current  = 0.20
                #
                # delta = 0.10
                #
                # 0.10 / 0.05 = 2 intervals
                # therefore 1 sample was missed

                intervals = round(
                    delta / EXPECTED_SAMPLE_PERIOD
                )

                missed = max(
                    0,
                    intervals - 1
                )

                s["missed_samples"] += missed


            # Timestamp went backwards or duplicated
            elif delta < (
                EXPECTED_SAMPLE_PERIOD
                - TIMESTAMP_TOLERANCE
            ):

                s["timestamp_errors"] += 1


        s["last_sensor_time"] = sensor_time


        # ====================================================
        # HOST RECEIVE GAP
        # ====================================================

        if s["last_receive_time"] is not None:

            receive_gap_ms = (
                receive_time
                - s["last_receive_time"]
            ) * 1000

            s["max_receive_gap_ms"] = max(
                s["max_receive_gap_ms"],
                receive_gap_ms
            )


        s["last_receive_time"] = receive_time


# ============================================================
# CONNECT TO ONE ESP32
# ============================================================

async def connect_device(device, data_file):

    name = device.name

    buffer = LineBuffer()

    print(f"Connecting to {name}...")

    try:

        async with BleakClient(device) as client:

            with stats_lock:
                ble_stats[name]["connected"] = True

            print(f"{name}: CONNECTED")


            # ------------------------------------------------
            # BLE notification callback
            # ------------------------------------------------

            def notification(sender, data):

                with stats_lock:

                    ble_stats[name]["notifications"] += 1
                    ble_stats[name]["bytes"] += len(data)
                    ble_stats[name]["interval_bytes"] += len(data)


                try:

                    lines = buffer.feed(data)

                    for line in lines:

                        process_ble_line(
                            name,
                            line,
                            data_file
                        )

                except Exception as e:

                    print(
                        f"\n{name}: BLE parsing error: {e}"
                    )


            # ------------------------------------------------
            # Start BLE stream
            # ------------------------------------------------

            await client.start_notify(
                TX_UUID,
                notification
            )


            await client.write_gatt_char(
                RX_UUID,
                b"r",
                response=True
            )


            # ------------------------------------------------
            # Remain connected until main program exits
            # ------------------------------------------------

            while not stop_event.is_set():

                await asyncio.sleep(0.1)


            await client.stop_notify(
                TX_UUID
            )


    except Exception as e:

        print(f"{name}: ERROR: {e}")


    finally:

        with stats_lock:
            ble_stats[name]["connected"] = False

# ============================================================
# SHOKZ AUDIO
# ============================================================

async def play_shokz_audio():

    # First playback after 5 seconds
    await asyncio.sleep(AUDIO_INTERVAL)

    while not stop_event.is_set():

        print()
        print(f"Playing {AUDIO_FILE} through Shokz...")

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

        # Wait 5 seconds before next playback
        await asyncio.sleep(AUDIO_INTERVAL)

# ============================================================
# BLUETOOTH ASYNC MAIN
# ============================================================

async def bluetooth_main(data_file):

    expected_names = [

        f"{DEVICE_PREFIX}-{i}"

        for i in range(
            1,
            NUM_ESP32S + 1
        )
    ]


    print()
    print("Looking for Bluetooth devices:")

    for name in expected_names:
        print(f"  {name}")


    print()
    print("Scanning for ESP32s...")


    # --------------------------------------------------------
    # Scan
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Display scan results
    # --------------------------------------------------------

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
            f"Expected {NUM_ESP32S} ESP32s "
            f"but found {len(devices)}."
        )

        stop_event.set()

        return

    # --------------------------------------------------------
    # Connect to all ESP32s concurrently
    # --------------------------------------------------------

    tasks = [

        asyncio.create_task(
            connect_device(
                devices[name],
                data_file
            )
        )

        for name in expected_names
    ]


    # --------------------------------------------------------
    # Start Shokz audio playback task
    # --------------------------------------------------------

    audio_task = asyncio.create_task(
        play_shokz_audio()
    )


    # --------------------------------------------------------
    # Keep Bluetooth tasks running
    # --------------------------------------------------------

    await asyncio.gather(
        *tasks,
        audio_task
    )


# ============================================================
# BLUETOOTH THREAD
# ============================================================

def bluetooth_thread_function(data_file):

    asyncio.run(
        bluetooth_main(data_file)
    )


# ============================================================
# MEDIAPIPE POSE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
PoseLandmark = mp.tasks.vision.PoseLandmark


options = PoseLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=RunningMode.VIDEO,

    num_poses=1,

    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


pose = PoseLandmarker.create_from_options(
    options
)


# ============================================================
# USB WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    360
)


if not cap.isOpened():

    print("Error: Could not open webcam")
    raise SystemExit


# ============================================================
# RED DETECTION SETTINGS
# ============================================================

red_lower1 = np.array(
    [0, 100, 100]
)

red_upper1 = np.array(
    [10, 255, 255]
)

red_lower2 = np.array(
    [170, 100, 100]
)

red_upper2 = np.array(
    [179, 255, 255]
)

MIN_RED_AREA = 300

kernel = np.ones(
    (5, 5),
    np.uint8
)


# ============================================================
# SKELETON CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [

    # Face
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (3, 7), (6, 8),
    (9, 10),

    # Upper body
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),

    # Hands
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),

    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),

    # Torso
    (11, 23),
    (12, 24),
    (23, 24),

    # Left leg
    (23, 25),
    (25, 27),

    # Right leg
    (24, 26),
    (26, 28),

    # Left foot
    (27, 29),
    (29, 31),
    (27, 31),

    # Right foot
    (28, 30),
    (30, 32),
    (28, 32),
]


# ============================================================
# MODEL PERFORMANCE STATS
# ============================================================

program_start = time.monotonic()

frame_count = 0

pose_time_sum = 0.0
pose_time_max = 0.0

red_time_sum = 0.0
red_time_max = 0.0

loop_time_sum = 0.0
loop_time_max = 0.0

interval_frames = 0

last_metrics_print = program_start


# ============================================================
# OPEN BLUETOOTH DATA FILE
# ============================================================

data_file = open(
    DATA_FILE,
    "w",
    encoding="utf-8",
    buffering=1
)


data_file.write(
    f"# Started: "
    f"{datetime.now().isoformat()}\n"
)

data_file.write(
    f"# ESP32 count: "
    f"{NUM_ESP32S}\n\n"
)


# ============================================================
# START BLUETOOTH BACKGROUND THREAD
# ============================================================

ble_thread = threading.Thread(
    target=bluetooth_thread_function,
    args=(data_file,),
    daemon=True
)

ble_thread.start()


# ============================================================
# MAIN CAMERA / MODEL LOOP
# ============================================================

try:

    while not stop_event.is_set():

        loop_start = time.perf_counter()


        # ====================================================
        # CAMERA
        # ====================================================

        success, frame = cap.read()

        if not success:

            print("Error: Could not read frame")
            break


        annotated_frame = frame.copy()

        height, width, _ = frame.shape


        # ====================================================
        # MEDIAPIPE POSE
        # ====================================================

        pose_start = time.perf_counter()


        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        timestamp_ms = int(
            (
                time.monotonic()
                - program_start
            ) * 1000
        )


        pose_result = pose.detect_for_video(
            mp_image,
            timestamp_ms
        )


        pose_time_ms = (
            time.perf_counter()
            - pose_start
        ) * 1000


        pose_time_sum += pose_time_ms

        pose_time_max = max(
            pose_time_max,
            pose_time_ms
        )


        # ====================================================
        # DRAW POSE
        # ====================================================

        if pose_result.pose_landmarks:

            landmarks = (
                pose_result.pose_landmarks[0]
            )

            points = []


            for landmark in landmarks:

                x = int(
                    landmark.x * width
                )

                y = int(
                    landmark.y * height
                )

                points.append(
                    (x, y)
                )


            # -----------------------------------------------
            # Skeleton
            # -----------------------------------------------

            for start_idx, end_idx in POSE_CONNECTIONS:

                cv2.line(
                    annotated_frame,
                    points[start_idx],
                    points[end_idx],
                    (0, 255, 0),
                    2
                )


            # -----------------------------------------------
            # All landmarks
            # -----------------------------------------------

            for x, y in points:

                cv2.circle(
                    annotated_frame,
                    (x, y),
                    4,
                    (0, 255, 255),
                    -1
                )


            # -----------------------------------------------
            # Toe points
            # -----------------------------------------------

            left_toe_index = (
                PoseLandmark
                .LEFT_FOOT_INDEX
                .value
            )

            right_toe_index = (
                PoseLandmark
                .RIGHT_FOOT_INDEX
                .value
            )


            left_toe = points[
                left_toe_index
            ]

            right_toe = points[
                right_toe_index
            ]


            cv2.circle(
                annotated_frame,
                left_toe,
                9,
                (255, 255, 255),
                -1
            )


            cv2.putText(
                annotated_frame,
                "L TOE",
                (
                    left_toe[0] + 10,
                    left_toe[1]
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )


            cv2.circle(
                annotated_frame,
                right_toe,
                9,
                (255, 255, 255),
                -1
            )


            cv2.putText(
                annotated_frame,
                "R TOE",
                (
                    right_toe[0] + 10,
                    right_toe[1]
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )


        # ====================================================
        # RED HOLD DETECTION
        # ====================================================

        red_start = time.perf_counter()


        hsv_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )


        red_mask1 = cv2.inRange(
            hsv_frame,
            red_lower1,
            red_upper1
        )


        red_mask2 = cv2.inRange(
            hsv_frame,
            red_lower2,
            red_upper2
        )


        red_mask = cv2.bitwise_or(
            red_mask1,
            red_mask2
        )


        red_mask = cv2.morphologyEx(
            red_mask,
            cv2.MORPH_OPEN,
            kernel
        )


        red_mask = cv2.morphologyEx(
            red_mask,
            cv2.MORPH_CLOSE,
            kernel
        )


        contours, _ = cv2.findContours(
            red_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )


        red_object_count = 0


        for contour in contours:

            area = cv2.contourArea(
                contour
            )


            if area > MIN_RED_AREA:

                red_object_count += 1


                x, y, w, h = (
                    cv2.boundingRect(
                        contour
                    )
                )


                cv2.drawContours(
                    annotated_frame,
                    [contour],
                    -1,
                    (0, 0, 255),
                    2
                )


                cv2.rectangle(
                    annotated_frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 0, 255),
                    2
                )


                M = cv2.moments(
                    contour
                )


                if M["m00"] != 0:

                    center_x = int(
                        M["m10"]
                        / M["m00"]
                    )

                    center_y = int(
                        M["m01"]
                        / M["m00"]
                    )


                    cv2.circle(
                        annotated_frame,
                        (
                            center_x,
                            center_y
                        ),
                        5,
                        (0, 0, 255),
                        -1
                    )


                cv2.putText(
                    annotated_frame,
                    "Red Hold",
                    (
                        x,
                        max(y - 10, 20)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )


        red_time_ms = (
            time.perf_counter()
            - red_start
        ) * 1000


        red_time_sum += red_time_ms

        red_time_max = max(
            red_time_max,
            red_time_ms
        )


        # ====================================================
        # RED HOLD COUNT
        # ====================================================

        cv2.putText(
            annotated_frame,
            f"Red holds: {red_object_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


        # ====================================================
        # LOOP TIMING
        # ====================================================

        loop_time_ms = (
            time.perf_counter()
            - loop_start
        ) * 1000


        loop_time_sum += loop_time_ms

        loop_time_max = max(
            loop_time_max,
            loop_time_ms
        )


        frame_count += 1
        interval_frames += 1


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.putText(
            annotated_frame,
            f"Pose: {pose_time_ms:.1f} ms",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        cv2.putText(
            annotated_frame,
            f"Red detect: {red_time_ms:.1f} ms",
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        cv2.imshow(
            "ClimbTrics - Pose + Hold Detection",
            annotated_frame
        )


        # ====================================================
        # PRINT METRICS ONCE PER SECOND
        # ====================================================

        now = time.monotonic()


        if now - last_metrics_print >= 1.0:

            interval = (
                now
                - last_metrics_print
            )

            fps = (
                interval_frames
                / interval
            )


            print()
            print(
                "========================================"
            )

            print(
                f"MODEL | "
                f"FPS {fps:5.1f} | "
                f"Pose {pose_time_ms:6.1f} ms | "
                f"Red {red_time_ms:6.1f} ms | "
                f"Loop {loop_time_ms:6.1f} ms"
            )


            # -----------------------------------------------
            # BLE stats
            # -----------------------------------------------

            with stats_lock:

                for name, s in ble_stats.items():

                    sample_rate = (
                        s["interval_samples"]
                        / interval
                    )

                    byte_rate = (
                        s["interval_bytes"]
                        / interval
                    )


                    status = (
                        "CONNECTED"
                        if s["connected"]
                        else "DISCONNECTED"
                    )


                    print(
                        f"{name} | "
                        f"{status} | "
                        f"{sample_rate:5.1f} samples/s | "
                        f"{byte_rate:8.1f} B/s | "
                        f"missed {s['missed_samples']} | "
                        f"max gap "
                        f"{s['max_receive_gap_ms']:6.1f} ms"
                    )


                    # Reset interval counters
                    s["interval_samples"] = 0
                    s["interval_bytes"] = 0


            print(
                "========================================"
            )


            interval_frames = 0
            last_metrics_print = now


        # ====================================================
        # QUIT
        # ====================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


# ============================================================
# CLEANUP
# ============================================================

finally:

    stop_event.set()

    cap.release()

    pose.close()

    cv2.destroyAllWindows()

    data_file.close()


# ============================================================
# FINAL REPORT
# ============================================================

runtime = (
    time.monotonic()
    - program_start
)


print()
print()
print("========================================")
print("FINAL PERFORMANCE REPORT")
print("========================================")

print(
    f"Runtime:              "
    f"{runtime:.2f} s"
)

print(
    f"Frames processed:     "
    f"{frame_count}"
)


if runtime > 0:

    print(
        f"Average FPS:          "
        f"{frame_count / runtime:.2f}"
    )


if frame_count > 0:

    print(
        f"Average pose time:    "
        f"{pose_time_sum / frame_count:.2f} ms"
    )

    print(
        f"Maximum pose time:    "
        f"{pose_time_max:.2f} ms"
    )

    print(
        f"Average red time:     "
        f"{red_time_sum / frame_count:.2f} ms"
    )

    print(
        f"Maximum red time:     "
        f"{red_time_max:.2f} ms"
    )

    print(
        f"Average loop time:    "
        f"{loop_time_sum / frame_count:.2f} ms"
    )

    print(
        f"Maximum loop time:    "
        f"{loop_time_max:.2f} ms"
    )


print()
print("BLUETOOTH")
print("----------------------------------------")


with stats_lock:

    for name, s in ble_stats.items():

        total_expected = (
            s["samples"]
            + s["missed_samples"]
        )


        if total_expected > 0:

            loss_percent = (
                s["missed_samples"]
                / total_expected
            ) * 100

        else:

            loss_percent = 0.0


        print()
        print(name)

        print(
            f"  Samples received:   "
            f"{s['samples']}"
        )

        print(
            f"  Missed samples:     "
            f"{s['missed_samples']}"
        )

        print(
            f"  Estimated loss:     "
            f"{loss_percent:.3f}%"
        )

        print(
            f"  Timestamp errors:   "
            f"{s['timestamp_errors']}"
        )

        print(
            f"  BLE notifications:  "
            f"{s['notifications']}"
        )

        print(
            f"  Bytes received:     "
            f"{s['bytes']}"
        )

        print(
            f"  Max receive gap:    "
            f"{s['max_receive_gap_ms']:.2f} ms"
        )


print()
print(
    f"Raw BLE data: {DATA_FILE}"
)

print("========================================")