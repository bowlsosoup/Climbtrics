"""One-time guided calibration of the live sEMG activation thresholds."""

from math import isfinite
from statistics import mean

import cv2

from wearable_layout import DEVICE_BY_LIMB


class EMGCalibration:
    phases = (("FLEX ARMS", "forearm"), ("FLEX CALVES", "calf"))
    connection_seconds = 2.0
    settle_seconds = 2.0
    average_seconds = 3.0
    result_seconds = 2.0

    def __init__(self):
        self.connected_since = None
        self.phase = 0
        self.started = None
        self.traces = {}
        self.thresholds = {}
        self.finished = False

    @property
    def active(self):
        return self.started is not None and not self.finished

    def check_connections(self, now, connections):
        """Start once, after every wearable has stayed connected together."""
        if self.started is not None:
            return
        if not all(connections.get(limb, False) for limb in DEVICE_BY_LIMB):
            self.connected_since = None
        elif self.connected_since is None:
            self.connected_since = now
        elif now - self.connected_since >= self.connection_seconds:
            self.start(now)

    def start(self, now):
        self.started = now
        limb = self.phases[self.phase][1]
        self.traces = {f"{side}_{limb}": [] for side in ("left", "right")}
        self.latched = False

    def update(self, now, features):
        elapsed = now - self.started
        end = self.settle_seconds + self.average_seconds
        for limb, trace in self.traces.items():
            feature = features.get(limb, {})
            stamp, value = feature.get("sample_time"), feature.get("rms")
            if (not self.latched and feature.get("status") == "ok" and stamp is not None
                    and value is not None and isfinite(value)
                    and self.settle_seconds <= stamp - self.started < end
                    and (not trace or stamp - trace[-1][0] >= .09)):
                trace.append((stamp, value))
        if elapsed < end:
            return
        if not self.latched:
            self.latched = True
            for limb, trace in self.traces.items():
                if (limb not in self.thresholds and len(trace) >= 2
                        and trace[-1][0] - trace[0][0] >= 2.0):
                    value = mean(value for _, value in trace)
                    if value > 0:
                        self.thresholds[limb] = value
                        print(f"[EMG calibration] {limb}: {value:.2f} RMS", flush=True)
        if elapsed < end + self.result_seconds:
            return
        self.phase += 1
        if self.phase == len(self.phases):
            self.finished = True
        else:
            self.start(now)

    def draw(self, image, now, camera_height):
        elapsed = now - self.started
        end = self.settle_seconds + self.average_seconds
        width = image.shape[1]
        height = min(camera_height, image.shape[0])
        font = cv2.FONT_HERSHEY_SIMPLEX
        green, red, magenta = (0, 255, 0), (0, 0, 255), (255, 0, 255)
        cv2.rectangle(image, (0, 0), (width - 1, height - 1), (22, 22, 22), cv2.FILLED)

        title = self.phases[self.phase][0] if elapsed < end else "ACTIVATION VALUES"
        title_color = green if elapsed < self.settle_seconds else red
        size = min(2.4, (width - 24) / cv2.getTextSize(title, font, 1, 3)[0][0])
        text_width, text_height = cv2.getTextSize(title, font, size, 3)[0]
        cv2.putText(image, title, ((width - text_width) // 2, text_height + 12),
                    font, size, title_color, 3, cv2.LINE_AA)
        if elapsed < end:
            action = "Get ready" if elapsed < self.settle_seconds else "Averaging flex"
            deadline = self.settle_seconds if elapsed < self.settle_seconds else end
            cv2.putText(image, f"{action}  {deadline - elapsed:.1f}s",
                        (12, text_height + 37), font, .62, magenta, 1, cv2.LINE_AA)

        top = text_height + 48
        lane = max(1, (height - top) // 2)
        for index, (limb, trace) in enumerate(self.traces.items()):
            y = top + index * lane
            value = self.thresholds.get(limb)
            label = limb.replace("_", " ").title()
            if elapsed >= end:
                label += f"  Latched {value:.2f} RMS" if value is not None else "  No valid average"
            cv2.putText(image, label, (12, y + 17), font, .52, magenta, 1, cv2.LINE_AA)
            base = y + lane - 6
            cv2.line(image, (12, base), (width - 12, base), (110, 110, 110), 1)
            scale = max((value for _, value in trace), default=1.0) or 1.0
            points = [
                (12 + int((stamp - self.started - self.settle_seconds)
                          / self.average_seconds * (width - 24)),
                 base - int(value / scale * max(0, lane - 29)))
                for stamp, value in trace
            ]
            for first, second in zip(points, points[1:]):
                cv2.line(image, first, second, (70, 240, 160), 2, cv2.LINE_AA)
