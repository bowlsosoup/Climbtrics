"""Camera and pose timing shared by the live app and timing diagnostic."""

import os
import threading
import time

import cv2

POSE_BACKEND = "cpu" if os.environ.get("POSE_BACKEND", "mx") == "cpu" else "mx"
if POSE_BACKEND == "cpu":
    from pose_cpu import create_pose_landmarker, detect_pose
else:
    from pose_mx import create_pose_landmarker, detect_pose


class CameraError(RuntimeError):
    pass


def is_live_camera(source):
    return isinstance(source, int) or source.startswith(("/dev/video", "/dev/v4l/"))


def open_pose_camera(source=0, *, buffer_size=None):
    live = is_live_camera(source)
    if live:
        device = f"/dev/video{source}" if isinstance(source, int) else source
        if not os.path.exists(device):
            raise CameraError(f"Camera device {device} was not detected. Check the camera connection.")
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        if live:
            raise CameraError(f"Could not open {device} with V4L2. Close other camera apps "
                              "and check the capture node with v4l2-ctl --list-devices.")
        raise CameraError(f"Could not open video {source!r}")
    if live:
        if buffer_size is not None:
            if not isinstance(buffer_size, int) or buffer_size < 1:
                cap.release()
                raise ValueError("Camera buffer size must be a positive integer")
            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


class LatestPoseCamera:
    """Timestamp frames continuously while the live app waits on BLE."""

    def __init__(self, source=0, *, on_frame=None, buffer_size=None):
        self._cap = open_pose_camera(source, buffer_size=buffer_size)
        reported = self._cap.get(cv2.CAP_PROP_BUFFERSIZE)
        self.buffer_size = int(reported) if reported > 0 else None
        self._changed = threading.Condition()
        self._latest = None
        self._closed = False
        self._on_frame = on_frame
        self._worker = threading.Thread(target=self._capture, name="PoseCamera")
        self._worker.start()

    def _capture(self):
        try:
            while True:
                with self._changed:
                    if self._closed:
                        break
                success, frame = self._cap.read()
                frame_time = time.monotonic()
                if not success:
                    break
                if self._on_frame is not None:
                    self._on_frame(frame, frame_time)
                with self._changed:
                    self._latest = frame, frame_time
                    self._changed.notify()
        finally:
            self._cap.release()
            with self._changed:
                self._closed = True
                self._changed.notify_all()

    def read(self, stop_event=None):
        with self._changed:
            while self._latest is None and not self._closed:
                if stop_event is not None and stop_event.is_set():
                    break
                self._changed.wait(timeout=.25 if stop_event is not None else None)
            frame, self._latest = self._latest, None
            return frame if frame is not None else (None, None)

    def close(self):
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._worker.join()


def reset_pose_detection(landmarker):
    if POSE_BACKEND == "cpu":
        # MediaPipe's VIDEO mode keeps tracking state inside the task.
        replacement = create_pose_landmarker()
        try:
            landmarker.close()
        except Exception:
            replacement.close()
            raise
        return replacement
    landmarker.reset_detection()
    return landmarker


def timed_pose(frame, landmarker, frame_time, start_time):
    timestamp_ms = int((frame_time - start_time) * 1000)
    result = detect_pose(frame, landmarker, timestamp_ms)
    result_ms = getattr(result, "timestamp_ms", None)
    return result, frame_time if result_ms is None else start_time + result_ms / 1000
