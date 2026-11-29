import asyncio
import csv
import struct
import time
from datetime import datetime
from collections import defaultdict
import argparse
import os
import select
import threading
from pathlib import Path

# ================= CONFIGURATION =================

DEVICE_NAMES = [
    f"climbtrics-imu-{i}" for i in range(1, 6)
]

LOG_FILE = f"climbtrics_{datetime.now():%Y%m%d_%H%M%S}.csv"

METRICS_INTERVAL = 5
RFCOMM_CHANNEL = 1  # Must match the ESP32 SPP service channel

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

# ================= Bluetooth Classic CALLBACK =================

def on_data(device_name, data):
    s = stats[device_name]

    if not s["recording"]:
        return

    host_time = time.time()
    now = time.monotonic()

    s["notification_count"] += 1

    # ================= Bluetooth Classic TIMING =================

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

        print("\n========== Bluetooth Classic METRICS ==========")

        total_samples = 0
        total_missing = 0
        total_batches = 0
        total_missing_batches = 0

        for name in list(stats):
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

            print(f"Bluetooth Classic batches: {s['notification_count']}")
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
                    f"\nAvg Bluetooth Classic batch arrival interval: "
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


class FrameDecoder:
    """RFCOMM is a byte stream: reads can split or join arbitrary packets."""
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while True:
            pos = self.buffer.find(b"CLBT")
            if pos < 0:
                del self.buffer[:-3]
                break
            if pos:
                del self.buffer[:pos]
            if len(self.buffer) < 6:
                break
            size = int.from_bytes(self.buffer[4:6], "little")
            if not (24 <= size <= 168 and (size - 8) % 16 == 0):
                del self.buffer[0]
                continue
            if len(self.buffer) < 6 + size:
                break
            payload = bytes(self.buffer[6:6 + size])
            if payload[0] != 1 or payload[1] != (size - 8) // 16:
                del self.buffer[0]
                continue
            frames.append(payload)
            del self.buffer[:6 + size]
        return frames

def read_chunk(fd):
    """Read available bytes from an already-bound Linux RFCOMM device."""
    readable, _, _ = select.select([fd], [], [], 0.2)
    if not readable:
        return None
    try:
        return os.read(fd, 4096)
    except BlockingIOError:
        return None


async def read_device(name, fd):
    decoder = FrameDecoder()
    try:
        while not stop_event.is_set():
            chunk = await asyncio.to_thread(read_chunk, fd)
            if chunk is None:
                continue
            if not chunk:
                print(f"Disconnected {name}: device closed")
                break
            for payload in decoder.feed(chunk):
                on_data(name, payload)
    except OSError as exc:
        if not stop_event.is_set():
            print(f"Disconnected {name}: {exc}")
    finally:
        stats[name]["connected"] = False
        stats[name]["recording"] = False


async def main(device_mappings):
    tasks = []
    metrics = None
    try:
        for mapping in device_mappings:
            if "=" not in mapping:
                raise ValueError("Each device must be NAME=/dev/rfcommN")
            name, path = mapping.split("=", 1)
            if not name or not path.startswith("/dev/rfcomm") or name in clients:
                raise ValueError("Use unique NAME=/dev/rfcommN mappings")
            fd = None
            try:
                fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                clients[name] = fd
                stats[name] = create_stats()
                stats[name].update(connected=True, recording=True,
                                   start_time=time.monotonic())
                os.write(fd, b"r")
                tasks.append(asyncio.create_task(read_device(name, fd)))
                print(f"Recording {name} on {path}")
            except OSError as exc:
                if fd is not None:
                    os.close(fd)
                clients.pop(name, None)
                stats[name] = create_stats()
                print(f"Connection failed {name}: {exc}")
        if not tasks:
            return
        metrics = asyncio.create_task(print_metrics())
        while not stop_event.is_set() and any(not task.done() for task in tasks):
            await asyncio.sleep(0.2)
    finally:
        if metrics:
            metrics.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if metrics:
            await asyncio.gather(metrics, return_exceptions=True)
        for name, fd in clients.items():
            try:
                os.write(fd, b"s")
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        csv_file.flush()


# ================= VIDEO / MEDIAPIPE =================

import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================================================
# MEDIAPIPE POSE SETUP
# ============================================================
RPI5 = Path(__file__).resolve().parent        # rpi5
MODEL_PATH = str(RPI5 / "mx_models" / "pose_landmarker_lite.task")
# MODEL_PATH = "pose_landmarker_lite.task"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
PoseLandmark = mp.tasks.vision.PoseLandmark

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    # VIDEO mode uses tracking between frames, which can
    # reduce latency compared with detecting from scratch
    running_mode=RunningMode.VIDEO,

    num_poses=1,

    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

pose = PoseLandmarker.create_from_options(options)


# ============================================================
# USB WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# ============================================================
# RED DETECTION SETTINGS
# ============================================================

# Red appears at both ends of the HSV hue range,
# so two ranges are required.

red_lower1 = np.array([0, 100, 100])
red_upper1 = np.array([10, 255, 255])

red_lower2 = np.array([170, 100, 100])
red_upper2 = np.array([179, 255, 255])

MIN_RED_AREA = 300

kernel = np.ones((5, 5), np.uint8)


# ============================================================
# SKELETON CONNECTIONS
# ============================================================
#
# MediaPipe Pose has 33 landmarks.
# These connections tell OpenCV which points to connect.
#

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

    # LEFT FOOT
    (27, 29),   # ankle -> heel
    (29, 31),   # heel -> toe
    (27, 31),   # ankle -> toe

    # RIGHT FOOT
    (28, 30),   # ankle -> heel
    (30, 32),   # heel -> toe
    (28, 32),   # ankle -> toe
]


# ============================================================
# TIMESTAMP and FPS
# ============================================================

start_time = time.monotonic()

fps = 0.0
last_time = time.perf_counter()



# ============================================================
# BLUETOOTH CLASSIC BACKGROUND THREAD
# ============================================================

stop_event = threading.Event()

parser = argparse.ArgumentParser(description="Climbtrics camera + Bluetooth Classic receiver")
parser.add_argument("devices", nargs="+", metavar="NAME=/dev/rfcommN",
                    help="e.g. climbtrics-imu-1=/dev/rfcomm0")
args = parser.parse_args()

def run_bluetooth():
    try:
        asyncio.run(main(args.devices))
    except Exception as e:
        print(f"Bluetooth Classic receiver error: {e}")
    finally:
        csv_file.flush()
        csv_file.close()
        print(f"Bluetooth Classic data saved to {LOG_FILE}")

bluetooth_thread = threading.Thread(target=run_bluetooth, name="ClassicReceiver")
bluetooth_thread.start()

try:
    # ============================================================
    # MAIN LOOP
    # ============================================================

    while not stop_event.is_set():

        # --------------------------------------------------------
        # USB WEBCAM
        # --------------------------------------------------------

        success, frame = cap.read()

        if not success:
            print("Error: Could not read frame")
            break

        annotated_frame = frame.copy()

        height, width, _ = frame.shape


        # ========================================================
        # MEDIAPIPE POSE
        # ========================================================

        # OpenCV gives us BGR.
        # MediaPipe expects SRGB/RGB.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # VIDEO mode requires monotonically increasing timestamps
        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )

        pose_result = pose.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # ========================================================
        # DRAW POSE
        # ========================================================

        if pose_result.pose_landmarks:

            # First detected person
            landmarks = pose_result.pose_landmarks[0]

            # Convert normalized coordinates to pixel coordinates
            points = []

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))


            # ----------------------------------------------------
            # DRAW SKELETON LINES
            # ----------------------------------------------------

            for start_idx, end_idx in POSE_CONNECTIONS:

                start_point = points[start_idx]
                end_point = points[end_idx]

                cv2.line(
                    annotated_frame,
                    start_point,
                    end_point,
                    (0, 255, 0),
                    2
                )


            # ----------------------------------------------------
            # DRAW ALL 33 LANDMARKS
            # ----------------------------------------------------

            for x, y in points:

                cv2.circle(
                    annotated_frame,
                    (x, y),
                    4,
                    (0, 255, 255),
                    -1
                )


            # ====================================================
            # TOE POINTS
            # ====================================================

            left_toe_index = PoseLandmark.LEFT_FOOT_INDEX.value
            right_toe_index = PoseLandmark.RIGHT_FOOT_INDEX.value

            left_toe = points[left_toe_index]
            right_toe = points[right_toe_index]


            # ----------------------------------------------------
            # LEFT TOE
            # ----------------------------------------------------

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


            # ----------------------------------------------------
            # RIGHT TOE
            # ----------------------------------------------------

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


        # ========================================================
        # RED OBJECT DETECTION
        # ========================================================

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


        # --------------------------------------------------------
        # CLEAN UP RED MASK
        # --------------------------------------------------------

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


        # ========================================================
        # FIND RED OBJECTS
        # ========================================================

        contours, _ = cv2.findContours(
            red_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        red_object_count = 0


        for contour in contours:

            area = cv2.contourArea(contour)

            if area > MIN_RED_AREA:

                red_object_count += 1

                x, y, w, h = cv2.boundingRect(contour)


                # ------------------------------------------------
                # DRAW ACTUAL CONTOUR
                # ------------------------------------------------

                cv2.drawContours(
                    annotated_frame,
                    [contour],
                    -1,
                    (0, 0, 255),
                    2
                )


                # ------------------------------------------------
                # DRAW BOUNDING BOX
                # ------------------------------------------------

                cv2.rectangle(
                    annotated_frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 0, 255),
                    2
                )


                # ------------------------------------------------
                # FIND CENTER OF RED OBJECT
                # ------------------------------------------------

                M = cv2.moments(contour)

                if M["m00"] != 0:

                    center_x = int(
                        M["m10"] / M["m00"]
                    )

                    center_y = int(
                        M["m01"] / M["m00"]
                    )

                    cv2.circle(
                        annotated_frame,
                        (center_x, center_y),
                        5,
                        (0, 0, 255),
                        -1
                    )


                # ------------------------------------------------
                # LABEL
                # ------------------------------------------------

                cv2.putText(
                    annotated_frame,
                    "Red Hold",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )


        # ========================================================
        # RED HOLD COUNT
        # ========================================================

        cv2.putText(
            annotated_frame,
            f"Red holds: {red_object_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        # ========================================================
        # FPS
        # ========================================================

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


        # ========================================================
        # DISPLAY
        # ========================================================

        cv2.imshow(
            "ClimbTrics - Pose + Hold Detection",
            annotated_frame
        )

        # Useful while tuning HSV values:
        # cv2.imshow("Red Mask", red_mask)

        # Press q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break



finally:
    stop_event.set()
    cap.release()
    pose.close()
    cv2.destroyAllWindows()
    print("Waiting for Bluetooth Classic receiver to disconnect...")
    bluetooth_thread.join()
