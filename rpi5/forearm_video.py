"""Record unannotated camera frames, then draw timestamp-aligned motion events."""

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import tempfile

import cv2

from forearm_timing import interpolate_imu_angle
from pose_cpu import draw_pose, landmarks_to_points

EVENT_CONTEXT_FRAMES = 5
ORANGE = (0, 165, 255)
RED = (65, 65, 255)
WHITE = (245, 245, 245)


def event_labels(report, frame_times, start):
    """Index each independent event on the nearest actual camera frame."""
    labels = defaultdict(list)
    for stream, events in (("MODEL", report.camera_events), ("IMU", report.imu_events)):
        for event in events:
            times = [("APEX", event.reading.time)]
            times.extend((name, crossing.time) for name, crossing in
                         (("HORIZONTAL UP", event.rising), ("HORIZONTAL DOWN", event.falling))
                         if crossing is not None)
            for name, stamp in times:
                if not frame_times[0] <= stamp <= frame_times[-1]:
                    continue
                i = bisect_left(frame_times, stamp)
                index = min(range(max(0, i - 1), min(len(frame_times), i + 1)),
                            key=lambda j: abs(frame_times[j] - stamp))
                text = f"{name} {stream} FRAME {index + 1}  {stamp - start:.3f}s"
                for j in range(max(0, index - EVENT_CONTEXT_FRAMES),
                               min(len(frame_times), index + EVENT_CONTEXT_FRAMES + 1)):
                    labels[j].append((text, RED if j == index else ORANGE))
    return labels


def draw_labels(frame, index, elapsed, details, markers):
    font = cv2.FONT_HERSHEY_DUPLEX
    h, w = frame.shape[:2]
    lines = [(f"FRAME {index + 1}   t={elapsed:.3f}s", WHITE), *details, *markers]
    line_height = max(12, min(max(20, round(w * .045)), h // len(lines)))
    cv2.rectangle(frame, (0, 0), (w, line_height * len(lines)), (20, 20, 20), -1)
    for row, (label, color) in enumerate(lines, start=1):
        (width, height), _ = cv2.getTextSize(label, font, 1, 2)
        scale = min((w - 16) / width, (line_height - 5) / height)
        cv2.putText(frame, label, (8, row * line_height - 5), font, scale, color, 2, cv2.LINE_AA)


class ForearmVideo:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix=".forearm-video-", dir=path.parent)
        self.raw_path = Path(self.temp.name) / "source.avi"
        self.start = None
        self.times = []
        self.poses = {}
        self.writer = None
        self.size = None

    def capture(self, frame, stamp):
        """Called by the camera thread before it publishes each frame."""
        if self.start is None or stamp < self.start:
            return
        if self.writer is None:
            h, w = frame.shape[:2]
            self.size = w, h
            self.writer = cv2.VideoWriter(str(self.raw_path), cv2.VideoWriter_fourcc(*"MJPG"),
                                          30, self.size)
            if not self.writer.isOpened():
                raise RuntimeError(f"Could not record camera frames to {self.raw_path}")
        self.writer.write(frame)
        self.times.append(stamp)

    def observe_pose(self, pose, pose_time, frame_number, image_size):
        stamp_ms = getattr(pose, "timestamp_ms", None)
        if stamp_ms is None:
            stamp_ms = int((pose_time - self.start) * 1000)
        if stamp_ms not in self.poses:
            self.poses[stamp_ms] = (landmarks_to_points(pose.pose_landmarks[0], *image_size),
                                    frame_number)

    def render(self, report):
        if not self.times:
            return
        self.writer.release()
        self.writer = None
        duration = self.times[-1] - self.times[0]
        fps = (len(self.times) - 1) / duration if duration > 0 else 30.0
        width, height = self.size
        footer_height = 2 * max(36, round(height * .16))
        annotated = Path(self.temp.name) / "annotated.mp4"
        reader = cv2.VideoCapture(str(self.raw_path))
        writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height + footer_height))
        try:
            if not reader.isOpened() or not writer.isOpened():
                raise RuntimeError(f"Could not render forearm video {self.path}")
            labels = event_labels(report, self.times, self.start)
            cv_angles = {r.frame: r.angle for r in report.camera}
            imu_times = [r.time for r in report.imu]
            for index, stamp in enumerate(self.times):
                ok, frame = reader.read()
                if not ok:
                    raise RuntimeError(f"Camera recording ended at frame {index + 1}")
                capture_ms = int((stamp - self.start) * 1000)
                matched = self.poses.get(capture_ms)
                details = []
                cv_angle = None
                if matched:
                    points, result_frame = matched
                    draw_pose(frame, points)
                    details.append((f"MODEL RESULT {result_frame}", WHITE))
                    cv_angle = cv_angles.get(result_frame)
                imu_angle, _ = interpolate_imu_angle(report.imu, imu_times, stamp)
                angle_text = "   ".join(f"{name} {angle:.1f} deg" for name, angle in
                                        (("MODEL", cv_angle), ("IMU", imu_angle))
                                        if angle is not None)
                if angle_text:
                    details.append((angle_text, WHITE))
                video_frame = cv2.copyMakeBorder(frame, 0, footer_height, 0, 0,
                                                  cv2.BORDER_CONSTANT, value=(20, 20, 20))
                draw_labels(video_frame[height:], index, stamp - self.start, details, labels[index])
                writer.write(video_frame)
        finally:
            reader.release()
            writer.release()
        annotated.replace(self.path)
        print(f"Timestamp-aligned video saved to {self.path}", flush=True)

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.temp.cleanup()
