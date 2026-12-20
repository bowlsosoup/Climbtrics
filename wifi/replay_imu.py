"""Timestamp-aligned accelerometer plots for wireframe replay."""

from bisect import bisect_left, bisect_right
import json
import math
from statistics import median

from imu_phase import WaveformMonitor

WINDOW_SECONDS = 10
MAX_LINE_GAP_S = 0.20
AXIS_COLORS = ("#ff7777", "#65df9d", "#6aafff")


class AccelerationRecording:
    def __init__(self):
        self.origin = None
        self._packets = {1: {}, 2: {}}
        self._phase_rows = {1: [], 2: []}
        self._baseline_packets = {1: {}, 2: {}}

    def add_row(self, row, elapsed):
        frame_time = row.get("frame_monotonic_s")
        if self.origin is None and frame_time:
            self.origin = float(frame_time) - elapsed
        if self.origin is None:
            return
        for device, packets in self._packets.items():
            prefix = f"imu{device}_"
            phase = row.get(prefix + "phase_json")
            if phase:
                self._phase_rows[device].append((elapsed, json.loads(phase)))
            window = row.get(prefix + "samples_json")
            if window:
                samples = json.loads(window)
            elif row.get(prefix + "host_aligned_time"):
                samples = [{
                    "host_aligned_time": row[prefix + "host_aligned_time"],
                    "device_timestamp_us": row.get(prefix + "device_timestamp_us"),
                    "batch_index": row.get(prefix + "batch_index"),
                    "sample_index": row.get(prefix + "sample_index"),
                    "accel_m_s2": [row.get(f"{prefix}accel_{axis}_m_s2") for axis in "xyz"],
                }]
            else:
                continue
            for sample in samples:
                stamp = float(sample["host_aligned_time"])
                components = sample.get("accel_m_s2", ())
                if len(components) != 3 or any(value in (None, "") for value in components):
                    continue
                accel = tuple(float(value) for value in components)
                if not all(map(math.isfinite, (stamp, *accel))):
                    continue
                identity = tuple(sample.get(field) for field in ("device_timestamp_us", "batch_index", "sample_index"))
                key = tuple(map(str, identity)) if all(value not in (None, "") for value in identity) else stamp
                packets[key] = (stamp - self.origin, accel)
                if row.get("imu_stage") == "baseline":
                    self._baseline_packets[device][key] = packets[key]

    def series(self):
        return {device: sorted(packets.values()) for device, packets in self._packets.items()}


    def phases(self, series):
        result = {}
        for device, samples in series.items():
            logged = self._phase_rows[device]
            if logged and any("midpoint_pairs" in snapshot.get("Y", {}) for _, snapshot in logged):
                result[device] = [
                    (elapsed, {
                        axis: {**data, "events": [
                            {**event, "time": event["time"] - self.origin,
                             "confirmed_at": event["confirmed_at"] - self.origin}
                            for event in data["events"]
                        ]}
                        for axis, data in snapshot.items()
                    })
                    for elapsed, snapshot in logged
                ]
                continue
            result[device] = []
            if not samples:
                continue
            baseline_samples = sorted(self._baseline_packets[device].values())
            if baseline_samples:
                end = baseline_samples[-1][0]
                baseline_samples = [item for item in baseline_samples if item[0] >= end - 1.5]
            else:
                baseline_samples = [item for item in samples if item[0] <= samples[0][0] + 0.6]
            start = baseline_samples[-1][0]
            monitor = WaveformMonitor([median(vector[axis] for _, vector in baseline_samples) for axis in range(3)])
            for timestamp, vector in samples:
                if timestamp > start:
                    monitor.update([(timestamp, vector)])
                    result[device].append((timestamp, monitor.snapshot()))
        return result


class AccelerationPlots:
    def __init__(self, root, series, close, *, phases=None):
        import tkinter as tk
        self.window = tk.Toplevel(root)
        self.window.title("IMU acceleration")
        self.window.protocol("WM_DELETE_WINDOW", close)
        self.canvas = tk.Canvas(self.window, width=900, height=510, bg="#101820", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.series = {
            device: ([time for time, _ in samples], [accel for _, accel in samples])
            for device, samples in series.items()
        }
        self.phase_data = {}
        for device, rows in (phases or {}).items():
            events = {}
            for _, snapshot in rows:
                for axis, data in snapshot.items():
                    for event in data["events"]:
                        events[(axis, event["kind"], event["time"])] = (axis, event)
            self.phase_data[device] = (
                [timestamp for timestamp, _ in rows], [snapshot for _, snapshot in rows],
                sorted(events.values(), key=lambda item: item[1]["time"]),
            )
        self.elapsed = 0.0
        self.canvas.bind("<Configure>", lambda event: self.update(self.elapsed))

    def update(self, elapsed):
        self.elapsed = elapsed
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 180 or height < 180:
            return
        start = max(0.0, elapsed - WINDOW_SECONDS)
        end = start + WINDOW_SECONDS
        left, right = 62, width - 18
        plot_height = (height - 157) / 2
        self._plot(1, start, end, left, right, 45, 45 + plot_height)
        self._plot(2, start, end, left, right, 106 + plot_height, 106 + 2 * plot_height)
        canvas.create_text((left + right) / 2, height - 8, anchor="s",
                           text="Recording time (s)   ·   Dashed: peak midpoint   ·   ● peak   × crossing   □ settled",
                           fill="#ccd9e3")

    def _plot(self, device, start, end, left, right, top, bottom):
        canvas = self.canvas
        times, values = self.series[device]
        lo = bisect_left(times, start)
        hi = bisect_right(times, min(end, self.elapsed))
        visible = values[lo:hi]
        phase_times, snapshots, events = self.phase_data.get(device, ((), (), ()))
        phase_index = bisect_right(phase_times, self.elapsed) - 1
        phase = snapshots[phase_index] if phase_index >= 0 else {}
        levels = [level for vector in visible for level in vector] + [axis["average"] for axis in phase.values()]
        low, high = (min(levels), max(levels)) if levels else (-1.0, 1.0)
        padding = max(0.5, 0.1 * (high - low))
        low, high = low - padding, high + padding

        def x_pixel(timestamp):
            return left + (timestamp - start) * (right - left) / (end - start)

        def y_pixel(acceleration):
            return bottom - (acceleration - low) * (bottom - top) / (high - low)

        canvas.create_text(left, top - 32, anchor="w",
                           text=f"IMU {device} · {'Left' if device == 1 else 'Right'} forearm · m/s²",
                           fill="#e1edf7")
        for index, (axis, color) in enumerate(zip("XYZ", AXIS_COLORS)):
            canvas.create_text(right - (2-index)*24, top - 32, anchor="e", text=axis, fill=color)
        if phase:
            labels = "  |  ".join(f"{axis}: {phase[axis]['phase']} ({phase[axis]['average']:.1f})" for axis in "XYZ")
            peak_to_cross = phase["Y"]["peak_to_cross_s"]
            cross_to_inverse = phase["Y"]["cross_to_inverse_s"]
            if peak_to_cross is not None:
                labels += f"  |  Y peak → middle {peak_to_cross * 1000:.0f} ms"
            if cross_to_inverse is not None:
                labels += f" → inverse {cross_to_inverse * 1000:.0f} ms"
            canvas.create_text(left, top - 15, anchor="w", text=labels, fill="#aebdca")
            for axis, color in zip("XYZ", AXIS_COLORS):
                baseline = y_pixel(phase[axis]["average"])
                canvas.create_line(left, baseline, right, baseline, fill=color, dash=(2, 5))
        for index in range(5):
            time = start + (end - start) * index / 4
            x = x_pixel(time)
            canvas.create_line(x, top, x, bottom, fill="#2d4150")
            canvas.create_text(x, bottom + 3, anchor="n", text=f"{time:.1f}", fill="#aebdca")
        for index in range(3):
            value = low + (high - low) * index / 2
            y = y_pixel(value)
            canvas.create_line(left, y, right, y, fill="#2d4150")
            canvas.create_text(left - 7, y, anchor="e", text=f"{value:.1f}", fill="#aebdca")

        for axis, color in enumerate(AXIS_COLORS):
            segment = []
            previous = None
            for time, accel in zip(times[lo:hi], visible):
                if previous is not None and time - previous > MAX_LINE_GAP_S:
                    self._trace(segment, color)
                    segment = []
                segment.extend((x_pixel(time), y_pixel(accel[axis])))
                previous = time
            self._trace(segment, color)
        for axis, event in events:
            if not start <= event["time"] <= self.elapsed or event["confirmed_at"] > self.elapsed:
                continue
            if not low <= event["value"] <= high:
                continue
            x, y = x_pixel(event["time"]), y_pixel(event["value"])
            color = AXIS_COLORS["XYZ".index(axis)]
            if event["kind"] == "midpoint crossing":
                canvas.create_line(x-3, y-3, x+3, y+3, fill=color, width=2)
                canvas.create_line(x-3, y+3, x+3, y-3, fill=color, width=2)
            elif event["kind"] == "settled":
                canvas.create_rectangle(x-3, y-3, x+3, y+3, outline=color)
            else:
                canvas.create_oval(x-4, y-4, x+4, y+4, fill=color, outline="#101820")
        cursor = x_pixel(self.elapsed)
        canvas.create_line(cursor, top, cursor, bottom, fill="#e5edf5", dash=(4, 3))
        if not visible:
            canvas.create_text((left + right) / 2, (top + bottom) / 2,
                               text="No samples in this window", fill="#aebdca")

    def _trace(self, segment, color):
        if len(segment) >= 4:
            self.canvas.create_line(*segment, fill=color, width=2)
        elif segment:
            x, y = segment
            self.canvas.create_oval(x-2, y-2, x+2, y+2, fill=color, outline="")
