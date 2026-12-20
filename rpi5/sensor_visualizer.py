import threading
import time
import math
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import RadioButtons

from bluetooth import run_bluetooth
from sensors import sensor_history, sensor_lock, DEVICE_LOCATIONS, DEFAULT_BT_DEVICES


# ================= SETTINGS =================

# All five sources are displayed, including the two forwarded by IMU 3.
DISPLAY_DEVICES = tuple(DEVICE_LOCATIONS)
DEVICE = DISPLAY_DEVICES[0]

WINDOW_SECONDS = 10
UPDATE_INTERVAL_MS = 50
RMS_WINDOW_SECONDS = 0.1
RMS_AVERAGE_SECONDS = 3.0
RMS_AVERAGE_REFRESH_SECONDS = 0.5

MAX_IMU_SAMPLES = 3000
MAX_EMG_SAMPLES = 20000
MAX_RMS_SAMPLES = 2000


# ================= DATA STORAGE =================

def make_data():
    return {
        "imu_time": deque(maxlen=MAX_IMU_SAMPLES),
        "ax": deque(maxlen=MAX_IMU_SAMPLES),
        "ay": deque(maxlen=MAX_IMU_SAMPLES),
        "az": deque(maxlen=MAX_IMU_SAMPLES),
        "roll": deque(maxlen=MAX_IMU_SAMPLES),
        "pitch": deque(maxlen=MAX_IMU_SAMPLES),
        "yaw": deque(maxlen=MAX_IMU_SAMPLES),

        "emg_time": deque(maxlen=MAX_EMG_SAMPLES),
        "emg": deque(maxlen=MAX_EMG_SAMPLES),

        "rms_time": deque(maxlen=MAX_RMS_SAMPLES),
        "rms": deque(maxlen=MAX_RMS_SAMPLES),

        "last_imu_ts": None,
        "last_emg_ts": None,
        "last_imu_marker": None,
        "last_emg_marker": None,
    }


device_data = {
    name: make_data()
    for name in DISPLAY_DEVICES
}

start_time = time.monotonic()


# ================= QUATERNION TO EULER =================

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


# ================= READ SENSOR BUFFERS =================

def update_sensor_data():

    with sensor_lock:
        snapshots = {
            name: {
                "IMU": list(sensor_history[name]["IMU"]),
                "SEMG": list(sensor_history[name]["SEMG"]),
            }
            for name in DISPLAY_DEVICES
        }

    for name, streams in snapshots.items():

        data = device_data[name]

        # -------- IMU --------
        for sample in streams["IMU"]:
            # Host receipt times are monotonic across MCU restarts; unlike MCU
            # microseconds, they do not reset when the wearable reboots.
            marker = (sample["received_monotonic"], sample["sample_index"])
            if data["last_imu_marker"] is not None and marker <= data["last_imu_marker"]:
                continue
            ts = sample["device_timestamp_us"]
            if data["last_imu_ts"] is not None and ts < data["last_imu_ts"]:
                for key in ("imu_time", "ax", "ay", "az", "roll", "pitch", "yaw"):
                    data[key].clear()
            t = sample["sample_monotonic_est"] - start_time
            qw, qx, qy, qz = sample["quaternion"]
            ax, ay, az = sample["accel"]
            roll, pitch, yaw = quaternion_to_euler(qw, qx, qy, qz)
            data["imu_time"].append(t)
            data["ax"].append(ax)
            data["ay"].append(ay)
            data["az"].append(az)
            data["roll"].append(roll)
            data["pitch"].append(pitch)
            data["yaw"].append(yaw)
            data["last_imu_ts"] = ts
            data["last_imu_marker"] = marker

        # -------- sEMG --------
        new_emg = False
        for sample in streams["SEMG"]:
            marker = (sample["received_monotonic"], sample["sample_index"])
            if data["last_emg_marker"] is not None and marker <= data["last_emg_marker"]:
                continue
            ts = sample["device_timestamp_us"]
            if data["last_emg_ts"] is not None and ts < data["last_emg_ts"]:
                for key in ("emg_time", "emg", "rms_time", "rms"):
                    data[key].clear()
            t = sample["sample_monotonic_est"] - start_time
            data["emg_time"].append(t)
            data["emg"].append(sample["values"][0])
            data["last_emg_ts"] = ts
            data["last_emg_marker"] = marker
            new_emg = True

        # -------- RMS --------

        if new_emg and data["emg_time"]:

            latest = data["emg_time"][-1]

            recent_values = [
                value
                for t, value in zip(
                    data["emg_time"],
                    data["emg"]
                )
                if latest - RMS_WINDOW_SECONDS <= t <= latest
            ]

            if len(recent_values) >= 5:

                mean = sum(recent_values) / len(recent_values)

                rms = math.sqrt(
                    sum((value - mean)**2 for value in recent_values)
                    / len(recent_values)
                )

                data["rms_time"].append(latest)
                data["rms"].append(rms)


# ================= PLOT SETUP =================

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 10),
    sharex=True
)

ax1, ax2, ax3, ax4 = axes

# Leave space for device selector
plt.subplots_adjust(
    left=0.08,
    right=0.79,
    top=0.92,
    bottom=0.07,
    hspace=0.35
)

fig.suptitle(
    "Climbtrics Sensor Visualizer",
    fontsize=16
)

# -------- Acceleration --------

ax1.set_title("Acceleration")
ax1.set_ylabel("m/s²")
ax1.grid(True)

line_ax, = ax1.plot([], [], label="X")
line_ay, = ax1.plot([], [], label="Y")
line_az, = ax1.plot([], [], label="Z")

ax1.legend(loc="upper right")

# -------- Euler Angles --------

ax2.set_title("Euler Orientation")
ax2.set_ylabel("Degrees")
ax2.set_ylim(0, 360)
ax2.set_yticks(range(0, 361, 45))
ax2.grid(True)

line_roll, = ax2.plot([], [], label="Roll (X)")
line_pitch, = ax2.plot([], [], label="Pitch (Y)")
line_yaw, = ax2.plot([], [], label="Yaw (Z)")

ax2.legend(loc="upper right")

# -------- Raw sEMG --------

ax3.set_title("Raw sEMG")
ax3.set_ylabel("ADC")
ax3.grid(True)

line_emg, = ax3.plot(
    [], [],
    linewidth=0.8,
    label="Raw sEMG"
)

ax3.legend(loc="upper right")

# -------- sEMG RMS --------

ax4.set_title("sEMG RMS (Muscle Activation)")
ax4.set_ylabel("RMS (ADC counts)")
ax4.set_xlabel("Time (s)")
ax4.grid(True)

line_rms, = ax4.plot(
    [], [],
    linewidth=1.5,
    label="RMS"
)

ax4.legend(loc="upper right")
rms_average_text = ax4.text(
    0.02, 0.95, "3 s average: --", transform=ax4.transAxes,
    va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
)
last_rms_average_update = float("-inf")


# ================= DEVICE SELECTOR =================

selector_ax = fig.add_axes(
    [0.81, 0.52, 0.18, 0.36]
)

selector_ax.set_title("Wearable")

device_names = list(DISPLAY_DEVICES)

radio = RadioButtons(
    selector_ax,
    device_names,
    active=0
)


def select_device(label):
    global DEVICE, last_rms_average_update

    DEVICE = label
    last_rms_average_update = float("-inf")
    rms_average_text.set_text("3 s average: --")
    print(f"Viewing {DEVICE} ({DEVICE_LOCATIONS[DEVICE]})")

    # Clear previous device from screen immediately
    for line in (
        line_ax, line_ay, line_az,
        line_roll, line_pitch, line_yaw,
        line_emg, line_rms
    ):
        line.set_data([], [])

    fig.canvas.draw_idle()


radio.on_clicked(select_device)


# ================= PLOT UPDATE =================

def update(frame):
    global last_rms_average_update

    update_sensor_data()

    data = device_data[DEVICE]

    imu_t = list(data["imu_time"])
    emg_t = list(data["emg_time"])
    rms_t = list(data["rms_time"])

    # Use common wall-clock time so inactive/stale streams
    # are visible rather than freezing the graph.
    current_time = max(0.0, time.monotonic() - start_time)
    window_start = max(0.0, current_time - WINDOW_SECONDS)

    # -------- Acceleration --------

    line_ax.set_data(imu_t, list(data["ax"]))
    line_ay.set_data(imu_t, list(data["ay"]))
    line_az.set_data(imu_t, list(data["az"]))

    # -------- Euler --------

    line_roll.set_data(imu_t, list(data["roll"]))
    line_pitch.set_data(imu_t, list(data["pitch"]))
    line_yaw.set_data(imu_t, list(data["yaw"]))

    # -------- Raw sEMG --------

    line_emg.set_data(emg_t, list(data["emg"]))

    # -------- RMS --------

    rms_values = list(data["rms"])
    line_rms.set_data(rms_t, rms_values)
    if current_time - last_rms_average_update >= RMS_AVERAGE_REFRESH_SECONDS:
        last_rms_average_update = current_time
        recent_rms = [
            value for stamp, value in zip(rms_t, rms_values)
            if current_time - RMS_AVERAGE_SECONDS <= stamp <= current_time
        ]
        average_label = f"{sum(recent_rms) / len(recent_rms):.2f} ADC counts" if recent_rms else "--"
        rms_average_text.set_text(f"3 s average: {average_label}")

    # -------- Axis Limits --------

    for ax in axes:
        ax.set_xlim(
            window_start,
            window_start + WINDOW_SECONDS
        )

    ax1.relim()
    ax1.autoscale_view(scalex=False, scaley=True)

    ax3.relim()
    ax3.autoscale_view(scalex=False, scaley=True)

    ax4.relim()
    ax4.autoscale_view(scalex=False, scaley=True)

    # Euler angles always 0–360
    ax2.set_ylim(0, 360)

    fig.suptitle(
        f"Climbtrics — {DEVICE_LOCATIONS[DEVICE]} "
        f"({DEVICE})",
        fontsize=16
    )

    return (
        line_ax, line_ay, line_az,
        line_roll, line_pitch, line_yaw,
        line_emg, line_rms, rms_average_text
    )


# ================= BLUETOOTH =================

stop_event = threading.Event()

bt_thread = threading.Thread(
    target=run_bluetooth,
    args=(stop_event, dict.fromkeys(DEFAULT_BT_DEVICES)),
    name="BLEReceiver",
    daemon=True
)

bt_thread.start()


# ================= START VISUALIZATION =================

animation = FuncAnimation(
    fig,
    update,
    interval=UPDATE_INTERVAL_MS,
    blit=False,
    cache_frame_data=False
)

try:
    plt.show(block=True)

finally:
    stop_event.set()
    bt_thread.join()
