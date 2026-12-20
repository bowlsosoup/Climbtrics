"""Local browser replay dashboard. Run: python rpi5/dashboard.py

Use --host 0.0.0.0 to allow devices on the Pi's local network to connect.
The dashboard can start and stop live capture and connect Bluetooth audio devices.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import subprocess
import shutil
import re
import signal
import sys
import tempfile
import time

from dashboard_review import build_report
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from dashboard_data import Recording, clean
from bluetooth_audio import BluetoothAudio
from bluetooth_control import bluetooth_command
from replay_reprocess import reprocess_recording

ROOT = Path(__file__).resolve().parent


def write_json_atomic(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(clean(value), allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Dashboard:
    def __init__(self, recordings, wearables, videos=None):
        self.recordings, self.wearables = Path(recordings).resolve(), Path(wearables).resolve()
        self.videos = Path(videos).resolve() if videos is not None else self.recordings
        self.lock = threading.Lock()
        self.cache_key, self.cache = None, None
        self.jobs, self.job_lock = {}, threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Reprocess")
        self.bluetooth_audio = BluetoothAudio()
        self.capture_lock = threading.Lock()
        self.capture_process = None
        self.capture_stderr = None
        self.capture_stopping = False
        self.capture_error = None

    def _capture_status(self):
        if self.capture_process is not None:
            exit_code = self.capture_process.poll()
            if exit_code is not None:
                stderr = self.capture_stderr
                self.capture_stderr = None
                details = ""
                if stderr is not None:
                    with stderr:
                        size = stderr.seek(0, os.SEEK_END)
                        stderr.seek(max(0, size - 8192))
                        details = stderr.read().decode(errors="replace").strip()
                if exit_code != 0 and not (self.capture_stopping and exit_code == -signal.SIGTERM):
                    if details:
                        print(details, file=sys.stderr, flush=True)
                        last_line = details.splitlines()[-1]
                        self.capture_error = last_line.removeprefix("pose_runtime.CameraError: ")[:300]
                    else:
                        self.capture_error = f"Capture exited with code {exit_code}. Check the dashboard terminal."
                self.capture_process = None
                self.capture_stopping = False
        live = bluetooth_command("capture-status").get("state")
        if live:
            return {"state": live}
        if self.capture_process is not None:
            return {"state": "stopping" if self.capture_stopping else "starting"}
        return {"state": "stopped", "error": self.capture_error}

    def capture(self, action=None):
        with self.capture_lock:
            status = self._capture_status()
            if action == "start" and status["state"] == "stopped":
                self.capture_error = None
                command = [sys.executable, "-u", str(ROOT / "main.py"),
                           "--recordings", str(self.recordings), "--videos", str(self.videos)]
                if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                    command.append("--headless")
                stderr = tempfile.TemporaryFile()
                try:
                    self.capture_process = subprocess.Popen(
                        command, cwd=ROOT.parent, start_new_session=True, stderr=stderr)
                except BaseException:
                    stderr.close()
                    raise
                self.capture_stderr = stderr
                return {"state": "starting"}
            if action == "stop" and status["state"] in ("running", "starting"):
                if self.capture_process is not None:
                    self.capture_stopping = True
                reply = bluetooth_command("capture-stop")
                if reply.get("state") == "stopping":
                    return reply
                if self.capture_process is not None:
                    self.capture_process.terminate()
                    return {"state": "stopping"}
                return self._capture_status()
            return status

    def close_capture(self):
        with self.capture_lock:
            process = self.capture_process
            if process is None:
                return
            if process.poll() is None and not self.capture_stopping:
                self.capture_stopping = True
                process.terminate()
        process.wait()
        with self.capture_lock:
            self._capture_status()

    @staticmethod
    def files(root, pattern):
        if not root.exists():
            return {}
        return {path.relative_to(root).as_posix(): path for path in root.rglob(pattern)
                if path.is_file() and path.resolve().is_relative_to(root)
                and not path.name.startswith(".")}

    def paths(self, session, sensor=""):
        path = self.files(self.recordings, "wireframe*.csv").get(session)
        paired = self.files(self.wearables, "*.csv").get(sensor) if sensor else None
        if path is None or sensor and paired is None:
            raise ValueError("Recording or wearable CSV not found")
        return path, paired

    def load(self, session, sensor="", review=False):
        path, paired = self.paths(session, sensor)
        key = (review, tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in (path, paired) if p))
        with self.lock:
            if key != self.cache_key:
                recording = Recording(path, paired)
                if review:
                    recording.keep_tracking()
                self.cache_key, self.cache = key, recording
            return self.cache

    def listing(self, root, pattern):
        return [{"id": name, "name": path.name, "bytes": path.stat().st_size,
                 "modified": path.stat().st_mtime, "reprocessed": "reprocessed" in path.stem}
                for name, path in sorted(self.files(root, pattern).items(),
                                         key=lambda item: item[1].stat().st_mtime, reverse=True)]

    def reprocess(self, session, width, height, video="", sensor="", recorded=False,
                  video_start_csv_s=None, *, background=False):
        _, paired = self.paths(session, sensor)
        video_path = self.files(self.videos, "*.mp4").get(video) if video else None
        if video and video_path is None:
            raise ValueError("Video not found")
        path, _ = self.paths(session)
        if not (isinstance(width, int) and isinstance(height, int) and 1 <= width <= 8192 and 1 <= height <= 8192):
            raise ValueError("Camera dimensions must be integers between 1 and 8192")
        def work():
            with self.job_lock:
                self.jobs[job_id].update(status="running", stage="Building session report…")
            try:
                directory = self.recordings / "reprocessed"
                directory.mkdir(exist_ok=True)
                destination = directory / f"{path.stem}_reprocessed_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
                shutil.copyfile(path, destination) if recorded else reprocess_recording(path, destination, width, height)
                report = build_report(Recording(destination, paired))
                prepared = None
                if video_path:
                    if not shutil.which("ffmpeg"):
                        raise ValueError("Install ffmpeg to prepare browser video")
                    with self.job_lock:
                        self.jobs[job_id]["stage"] = "Preparing browser video"
                    video_directory = self.videos / "reprocessed"
                    video_directory.mkdir(parents=True, exist_ok=True)
                    prepared = video_directory / destination.with_suffix(".mp4").name
                    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video_path),
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-n", str(prepared)], capture_output=True, text=True)
                    if result.returncode:
                        prepared.unlink(missing_ok=True)
                        raise ValueError("Video preparation failed: " + result.stderr[-500:])
                report["video"] = prepared.relative_to(self.videos).as_posix() if prepared else None
                report["source_video"] = video or None
                report["alignment"] = ("Video start is aligned to the recorded CSV clock."
                                       if video_start_csv_s is not None else "Video starts at CSV time zero.")
                if prepared and video_start_csv_s is not None:
                    report["video_start_csv_s"] = video_start_csv_s
                report["source"] = session
                write_json_atomic(destination.with_suffix(".review.json"), report)
                if recorded:
                    write_json_atomic(path.with_suffix(".ready.json"), {"session": destination.relative_to(self.recordings).as_posix()})
                with self.job_lock:
                    self.jobs[job_id].update(status="complete", session=destination.relative_to(self.recordings).as_posix())
            except Exception as exc:
                with self.job_lock:
                    self.jobs[job_id].update(status="error", error=str(exc))
        with self.job_lock:
            if recorded:
                for job in self.jobs.values():
                    if job["source"] == session and job["recorded"]:
                        return dict(job)
            if any(job["status"] in ("pending", "running") for job in self.jobs.values()):
                if background:
                    return {"status": "waiting"}
                if not recorded:
                    raise ValueError("A reprocessing job is already running")
            job_id = uuid4().hex
            self.jobs[job_id] = {"id": job_id, "status": "pending", "source": session,
                                 "recorded": recorded}
            self.executor.submit(work)
        return {"id": job_id, "status": "pending", "source": session}

    def auto_status(self, session, *, background=False):
        path, _ = self.paths(session)
        if path.with_suffix(".review.json").exists():
            return {"status": "complete", "session": session}
        ready = path.with_suffix(".ready.json")
        if ready.exists():
            result = json.loads(ready.read_text())
            self.paths(result["session"])
            return {"status": "complete", **result}
        with self.job_lock:
            for job in self.jobs.values():
                if job["source"] == session and job["recorded"]:
                    return dict(job)
            if background and any(job["status"] in ("pending", "running") for job in self.jobs.values()):
                return {"status": "waiting"}
        if path.with_suffix(".active").exists() or time.time() - path.stat().st_mtime < 15:
            return {"status": "recording"}
        manifest = path.with_suffix(".session.json")
        pairing = json.loads(manifest.read_text()) if manifest.exists() else {}
        # Historical video pairing is conservative: one video within 3 seconds.
        if not pairing.get("video"):
            try:
                stamp = datetime.strptime(path.stem.removeprefix("wireframe_"), "%Y%m%d_%H%M%S_%f")
                matches = []
                for name, video in self.files(self.videos, "climb*.mp4").items():
                    try:
                        delta = abs((datetime.strptime(video.stem.removeprefix("climb_"), "%Y%m%d_%H%M%S_%f") - stamp).total_seconds())
                        if delta <= 3: matches.append(name)
                    except ValueError: pass
                if len(matches) == 1: pairing["video"] = matches[0]
            except ValueError: pass
        return self.reprocess(session, 640, 480, pairing.get("video", ""), recorded=True,
                              video_start_csv_s=pairing.get("video_start_csv_s"), background=background)

    def watch(self, stop):
        while not stop.is_set():
            for name in self.files(self.recordings, "wireframe*.csv"):
                if name.startswith("reprocessed/"): continue
                try: self.auto_status(name, background=True)
                except (ValueError, OSError): pass
            stop.wait(5)


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def json(self, value, status=200):
            data = json.dumps(clean(value), allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            request = urlparse(self.path)
            query = {k: values[0] for k, values in parse_qs(request.query).items()}
            try:
                if request.path == "/api/capture":
                    return self.json(app.capture())
                if request.path == "/api/bluetooth":
                    return self.json(app.bluetooth_audio.request())
                if request.path == "/api/sessions":
                    return self.json(app.listing(app.recordings, "wireframe*.csv"))
                if request.path == "/api/prepare":
                    return self.json(app.auto_status(query.get("id", "")))
                if request.path == "/api/videos":
                    return self.json(app.listing(app.videos, "*.mp4"))
                if request.path == "/api/review":
                    path, _ = app.paths(query.get("id", ""))
                    sidecar = path.with_suffix(".review.json")
                    return self.json(json.loads(sidecar.read_text()) if sidecar.exists() else None)
                if request.path == "/api/video":
                    path = app.files(app.videos, "*.mp4").get(query.get("id", ""))
                    if path is None:
                        raise ValueError("Video not found")
                    size = path.stat().st_size
                    start, end = 0, size - 1
                    requested = self.headers.get("Range")
                    if requested:
                        match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                        if not match or not any(match.groups()):
                            self.send_error(416); return
                        left, right = match.groups()
                        if left:
                            start = int(left); end = min(int(right), end) if right else end
                        else:
                            start = max(0, size - int(right))
                        if start > end or start >= size:
                            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
                    self.send_response(206 if requested else 200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(end - start + 1))
                    if requested:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.end_headers()
                    with path.open("rb") as file:
                        file.seek(start); remaining = end - start + 1
                        while remaining:
                            data = file.read(min(65536, remaining))
                            if not data: break
                            self.wfile.write(data); remaining -= len(data)
                    return
                if request.path == "/api/wearables":
                    return self.json(app.listing(app.wearables, "*.csv"))
                if request.path in ("/api/session", "/api/frames"):
                    recording = app.load(query.get("id", ""), query.get("sensor", ""), query.get("review") == "1")
                    if request.path == "/api/session":
                        return self.json(recording.metadata())
                    start, count = int(query.get("start", 0)), int(query.get("count", 240))
                    if start < 0 or not 1 <= count <= 500:
                        raise ValueError("Invalid frame range")
                    return self.json(recording.chunk(start, count))
                if request.path == "/api/job":
                    with app.job_lock:
                        job = app.jobs.get(query.get("id"))
                        if job is None:
                            raise ValueError("Job not found")
                        return self.json(dict(job))
                if request.path == "/api/download":
                    path, _ = app.paths(query.get("id", ""))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.end_headers()
                    with path.open("rb") as file:
                        while chunk := file.read(65536):
                            self.wfile.write(chunk)
                    return
                assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                          "/style.css": ("style.css", "text/css")}
                if request.path not in assets:
                    return self.json({"error": "Not found"}, 404)
                name, content_type = assets[request.path]
                data = (ROOT / "dashboard_assets" / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type + "; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.json({"error": str(exc)}, 400)

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/reprocess", "/api/bluetooth", "/api/capture"):
                return self.json({"error": "Not found"}, 404)
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self.json({"error": "Cross-origin writes are not permitted"}, 403)
            if path in ("/api/bluetooth", "/api/capture") and self.headers.get_content_type() != "application/json":
                return self.json({"error": "Expected application/json"}, 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                if path == "/api/capture":
                    action = data.get("action")
                    if action not in ("start", "stop"):
                        raise ValueError("Invalid capture action")
                    return self.json(app.capture(action), 202)
                if path == "/api/bluetooth":
                    action = data.get("action")
                    if action not in ("scan", "connect", "disconnect"):
                        raise ValueError("Invalid Bluetooth audio action")
                    return self.json(app.bluetooth_audio.request(action, data.get("address", "")))
                return self.json(app.reprocess(data.get("id"), data.get("width", 640), data.get("height", 480), data.get("video", ""), data.get("sensor", "")), 202)
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                return self.json({"error": str(exc)}, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--recordings", type=Path, default=ROOT / "assist-video" / "csv")
    parser.add_argument("--videos", type=Path, default=ROOT / "assist-video" / "videos")
    parser.add_argument("--wearables", type=Path, default=ROOT.parent / "wearable_data")
    args = parser.parse_args()
    app = Dashboard(args.recordings, args.wearables, args.videos)
    stop = threading.Event()
    watcher = threading.Thread(target=app.watch, args=(stop,), daemon=True)
    watcher.start()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(app))
    print(f"Climbtrics replay dashboard: http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close_capture()
        stop.set(); watcher.join()
        app.executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
