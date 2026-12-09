"""Save annotated camera frames to a timestamped MP4."""

from datetime import datetime
from pathlib import Path

import cv2


class AssistVideoRecorder:
    def __init__(self, directory=Path(__file__).resolve().parent / "assist-video" / "videos", fps=15):
        self.path = None
        self.directory = Path(directory)
        self.fps = fps
        self.writer = None
        self.start_time = None
        self.next_frame = 0
        self.previous_frame = None
        self.failed = False

    def write(self, frame, timestamp):
        if self.failed:
            return
        if self.writer is None:
            path = self.directory / f"climb_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
            height, width = frame.shape[:2]
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
                )
            except (OSError, cv2.error) as exc:
                self.failed = True
                print(f"[video] Could not start recording: {exc}")
                return
            if not writer.isOpened():
                writer.release()
                self.failed = True
                print(f"[video] Could not open recording at {path}")
                return
            self.path = path
            self.writer = writer
            self.start_time = timestamp
            print(f"[video] Recording to {path}")

        frame_index = int((timestamp - self.start_time) * self.fps)
        # Use capture times so playback speed stays correct when inference varies.
        while self.next_frame < frame_index:
            self.writer.write(self.previous_frame)
            self.next_frame += 1
        if self.next_frame == frame_index:
            self.writer.write(frame)
            self.next_frame += 1
        self.previous_frame = frame

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
