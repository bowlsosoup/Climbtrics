"""Share live capture and wearable controls with the local dashboard."""

import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import struct
import threading


def control_address():
    # Linux abstract sockets are removed automatically when the recorder exits.
    checkout = hashlib.sha256(os.fsencode(Path(__file__).resolve().parent)).hexdigest()[:16]
    return f"\0climbtrics-capture-{os.getuid()}-{checkout}"


class WearableControl:
    def __init__(self, receive, connections):
        self.receive = receive
        self.connections = connections
        self.lock = threading.Lock()
        self.worker = None
        self.stop_event = threading.Event()
        self.error = None
        self.closed = False

    def command(self, action):
        with self.lock:
            if self.closed:
                return {"available": False}
            running = self.worker is not None and self.worker.is_alive()
            if action == "connect" and not running:
                self.stop_event.clear()
                self.error = None
                self.worker = threading.Thread(target=self.run, name="WearableUDPReceiver")
                self.worker.start()
                running = True
            elif action == "disconnect" and running:
                self.stop_event.set()

            return {
                "available": True,
                "running": running,
                "disconnecting": running and self.stop_event.is_set() and self.error is None,
                "devices": self.connections(),
                "error": self.error,
            }

    def run(self):
        def report_error(error):
            with self.lock:
                self.error = str(error)

        self.receive(self.stop_event, report_error)

    def close(self):
        with self.lock:
            self.closed = True
            self.stop_event.set()
        if self.worker is not None:
            self.worker.join()


def serve_control(control, capture_stop=None, capture_ready=None):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            _, uid, _ = struct.unpack("3i", self.request.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
            if uid != os.getuid():
                return
            self.request.settimeout(1)
            action = self.rfile.readline(32).strip()
            if action in (b"status", b"connect", b"disconnect"):
                ready = capture_stop is None or capture_ready.is_set() and not capture_stop.is_set()
                reply = control.command(action.decode("ascii")) if ready else {"available": False}
            elif capture_stop is not None and action in (b"capture-status", b"capture-stop"):
                if action == b"capture-stop":
                    capture_stop.set()
                state = "stopping" if capture_stop.is_set() else (
                    "running" if capture_ready.is_set() else "starting")
                reply = {"state": state}
            else:
                return
            self.wfile.write(json.dumps(reply).encode() + b"\n")

    server = socketserver.UnixStreamServer(control_address(), Handler)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1},
                              name="WearableControl", daemon=True)
    worker.start()
    return server


def capture_command(action="status"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        try:
            connection.connect(control_address())
            connection.sendall(action.encode("ascii") + b"\n")
            with connection.makefile("rb") as reply:
                response = reply.readline(4096)
        except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
            return {"available": False}
        return json.loads(response) if response else {"available": False}
