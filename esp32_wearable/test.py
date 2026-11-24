"""Receive up to five wearable IMU/sEMG streams, labeled by body location."""

import argparse
from dataclasses import dataclass
import re
import socket
import struct
import subprocess
import sys
import threading
import time


DEVICE_LOCATIONS = {
    "climbtrics-imu-1": "left_forearm",
    "climbtrics-imu-2": "right_forearm",
    "climbtrics-imu-3": "left_calf",
    "climbtrics-imu-4": "right_calf",
    "climbtrics-imu-5": "waist",
}
OUTPUT_LOCK = threading.RLock()
RECONNECT_DELAY = 3.0
FRAME_HEADER = struct.Struct("<4sBBH")
BATCH_HEADER = struct.Struct("<qIHH")
SAMPLE_FORMATS = {1: struct.Struct("<H"), 2: struct.Struct("<7f")}
STREAM_NAMES = {1: "sEMG", 2: "IMU"}
MAGIC = b"CLMB"
REPORT_PERIOD = 5.0
MAX_SAMPLES = 32


@dataclass
class Batch:
    kind: int
    timestamp_us: int
    index: int
    rate_hz: int
    samples: list


class Receiver:
    """Buffer partial frames and recover framing after malformed input."""

    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0

    def feed(self, data):
        self.buffer.extend(data)
        batches = []
        while True:
            start = self.buffer.find(MAGIC)
            if start < 0:
                # Preserve a possible split magic prefix for the next read.
                discard = max(0, len(self.buffer) - (len(MAGIC) - 1))
                self.discarded_bytes += discard
                del self.buffer[:discard]
                break
            self.discarded_bytes += start
            del self.buffer[:start]
            if len(self.buffer) < FRAME_HEADER.size:
                break

            _, version, kind, payload_size = FRAME_HEADER.unpack_from(self.buffer)
            sample_format = SAMPLE_FORMATS.get(kind)
            if (version != 1 or sample_format is None or
                    not BATCH_HEADER.size < payload_size <=
                    BATCH_HEADER.size + MAX_SAMPLES * sample_format.size):
                self.discarded_bytes += 1
                del self.buffer[0]
                continue
            if len(self.buffer) < FRAME_HEADER.size + BATCH_HEADER.size:
                break
            timestamp, index, count, rate = BATCH_HEADER.unpack_from(
                self.buffer, FRAME_HEADER.size)
            if (timestamp < 0 or not 1 <= count <= MAX_SAMPLES or
                    not 1 <= rate <= 1000 or
                    payload_size != BATCH_HEADER.size + count * sample_format.size):
                self.discarded_bytes += 1
                del self.buffer[0]
                continue

            frame_size = FRAME_HEADER.size + payload_size
            if len(self.buffer) < frame_size:
                break
            offset = FRAME_HEADER.size + BATCH_HEADER.size
            samples = [sample_format.unpack_from(self.buffer, offset + i * sample_format.size)
                       for i in range(count)]
            batches.append(Batch(kind, timestamp, index, rate, samples))
            del self.buffer[:frame_size]
        return batches


class StreamStats:
    def __init__(self):
        self.received = 0
        self.missing = 0
        self.samples = 0
        self.restarts = 0
        self.latest = None

    def observe(self, batch):
        if self.latest is not None:
            if batch.timestamp_us < self.latest.timestamp_us:
                self.restarts += 1
            else:
                difference = (batch.index - self.latest.index) & 0xFFFFFFFF
                if difference == 0:
                    return False
                self.missing += difference - 1
        self.received += 1
        self.samples += len(batch.samples)
        self.latest = batch
        return True

    def report(self, name):
        expected = self.received + self.missing
        if expected == 0:
            print(f"{name}: packet loss N/A (no batches received)", flush=True)
            return
        print(f"{name}: packet loss {100 * self.missing / expected:.2f}% "
              f"({self.missing} missing, {self.received} received; cumulative), "
              f"{self.samples} samples, {self.latest.rate_hz} Hz nominal, "
              f"{self.restarts} timestamp resets", flush=True)


def print_sample(batch, label=""):
    prefix = f"[{label}] " if label else ""
    sample = batch.samples[-1]
    if batch.kind == 1:
        print(f"{prefix}sEMG batch={batch.index} first_ts_us={batch.timestamp_us} "
              f"latest={sample[0]}", flush=True)
    else:
        quaternion = ", ".join(f"{v:.5f}" for v in sample[:4])
        acceleration = ", ".join(f"{v:.3f}" for v in sample[4:])
        print(f"{prefix}IMU batch={batch.index} first_ts_us={batch.timestamp_us} "
              f"latest q(wxyz)=({quaternion}) "
              f"accel=({acceleration}) m/s^2 (includes gravity)", flush=True)


@dataclass
class DeviceConfig:
    name: str
    location: str
    port: str = None
    address: str = None

    @property
    def label(self):
        return f"{self.name}/{self.location}"


def log(label, message):
    with OUTPUT_LOCK:
        print(f"[{label}] {message}", flush=True)


def resolve_address(name):
    """Resolve a previously discovered/paired BlueZ device by its exact name."""
    try:
        result = subprocess.run(["bluetoothctl", "devices"], capture_output=True,
                                text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise OSError(f"Cannot list BlueZ devices: {error}. "
                      "Install/start BlueZ or specify --device NAME=MAC.") from error
    matches = set()
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"Device ([0-9A-Fa-f:]{17}) (.+)", line.strip())
        if match and match[2] == name:
            matches.add(match[1].upper())
    if len(matches) != 1:
        raise OSError(f"Expected one known device named {name}, found {len(matches)}. "
                      "Scan/pair it with bluetoothctl, or specify --device NAME=MAC.")
    return matches.pop()


class DeviceReceiver(threading.Thread):
    def __init__(self, config, stop, channel=1, verbose=False):
        super().__init__(name=config.name, daemon=True)
        self.config = config
        self.stop = stop
        self.channel = channel
        self.verbose = verbose
        self.lock = threading.Lock()
        self.streams = {kind: StreamStats() for kind in STREAM_NAMES}
        self.status = "waiting"
        self.discarded_bytes = 0
        self.last_received = None

    def open_connection(self):
        if self.config.port:
            import serial
            return serial.Serial(self.config.port, baudrate=115200, timeout=0.2), False
        address = self.config.address or resolve_address(self.config.name)
        if self.stop.is_set():
            raise OSError("Receiver stopped")
        connection = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM,
                                   socket.BTPROTO_RFCOMM)
        try:
            connection.settimeout(10)
            connection.connect((address, self.channel))
            connection.settimeout(0.2)
        except BaseException:
            connection.close()
            raise
        return connection, True

    def run(self):
        while not self.stop.is_set():
            try:
                with self.lock:
                    self.status = "connecting"
                connection, is_socket = self.open_connection()
                # Every new connection needs its own partial-frame buffer.
                receiver = Receiver()
                with connection:
                    with self.lock:
                        self.status = "connected" if is_socket else "serial port open"
                    log(self.config.label, "Connection opened; waiting for batches.")
                    while not self.stop.is_set():
                        try:
                            data = connection.recv(4096) if is_socket else connection.read(4096)
                        except socket.timeout:
                            continue
                        if is_socket and not data:
                            raise OSError("Bluetooth peer disconnected")
                        before = receiver.discarded_bytes
                        batches = receiver.feed(data)
                        with self.lock:
                            self.discarded_bytes += receiver.discarded_bytes - before
                            for batch in batches:
                                accepted = self.streams[batch.kind].observe(batch)
                                if accepted:
                                    self.last_received = time.monotonic()
                                if accepted and self.verbose:
                                    with OUTPUT_LOCK:
                                        print_sample(batch, self.config.label)
            except (OSError, ValueError) as error:
                with self.lock:
                    self.status = "disconnected"
                if not self.stop.is_set():
                    log(self.config.label, f"{error}; retrying in {RECONNECT_DELAY:g}s.")
            self.stop.wait(RECONNECT_DELAY)

    def report(self):
        with self.lock, OUTPUT_LOCK:
            age = (f"{time.monotonic() - self.last_received:.1f}s ago"
                   if self.last_received is not None else "never")
            print(f"[{self.config.label}] {self.status}; last batch: {age}", flush=True)
            for kind, stats in self.streams.items():
                stats.report(f"[{self.config.label}] {STREAM_NAMES[kind]}")
            if self.streams[2].latest is not None and not self.verbose:
                print_sample(self.streams[2].latest, self.config.label)
            if self.discarded_bytes:
                print(f"[{self.config.label}] Framing: {self.discarded_bytes} "
                      "discarded bytes (cumulative)", flush=True)


def parse_assignments(values, option, allow_bare=False):
    assignments = {}
    for value in values:
        if "=" in value:
            name, target = value.split("=", 1)
        elif allow_bare:
            name, target = "climbtrics-imu-1", value
        else:
            raise ValueError(f"{option} requires NAME=VALUE")
        if name not in DEVICE_LOCATIONS or not target:
            raise ValueError(f"Invalid {option}: {value}; use a name from climbtrics-imu-1 to -5")
        if name in assignments:
            raise ValueError(f"Duplicate {option} for {name}")
        assignments[name] = target
    return assignments


def build_configs(ports, addresses):
    if ports.keys() & addresses.keys():
        raise ValueError("Choose either --port or --device for each wearable")
    for address in addresses.values():
        if not re.fullmatch(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", address):
            raise ValueError(f"Invalid Bluetooth address: {address}")
    if len(set(a.upper() for a in addresses.values())) != len(addresses):
        raise ValueError("Each wearable must have a different Bluetooth address")
    if len(set(ports.values())) != len(ports):
        raise ValueError("Each wearable must use a different serial port")
    selected = ports.keys() | addresses.keys()
    configs = []
    for name, location in DEVICE_LOCATIONS.items():
        if selected and name not in selected:
            continue
        port = ports.get(name)
        if not selected and sys.platform == "darwin":
            port = f"/dev/cu.{name}"
        configs.append(DeviceConfig(name, location, port, addresses.get(name)))
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", action="append", default=[], metavar="NAME=PATH",
                        help="Serial device mapping; repeat up to five times. "
                             "A bare path selects climbtrics-imu-1.")
    parser.add_argument("--device", action="append", default=[], metavar="NAME=MAC",
                        help="Linux direct RFCOMM address mapping; repeat up to five times")
    parser.add_argument("--channel", type=int, default=1,
                        help="RFCOMM server channel (default: 1; direct Linux mode only)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print the latest sample from every received batch")
    args = parser.parse_args()
    if not 1 <= args.channel <= 30:
        parser.error("RFCOMM channel must be between 1 and 30")
    try:
        configs = build_configs(parse_assignments(args.port, "--port", allow_bare=True),
                                parse_assignments(args.device, "--device"))
    except ValueError as error:
        parser.error(str(error))
    if any(config.port is None for config in configs):
        if not sys.platform.startswith("linux") or not hasattr(socket, "AF_BLUETOOTH"):
            parser.error("Direct RFCOMM requires Linux Bluetooth support; use --port NAME=PATH")
    if any(config.port is not None for config in configs):
        try:
            import serial
        except ImportError:
            parser.exit(1, "Serial mode requires pyserial: python3 -m pip install pyserial\n")

    stop = threading.Event()
    workers = [DeviceReceiver(config, stop, args.channel, args.verbose) for config in configs]
    for worker in workers:
        log(worker.config.label, "Starting receiver.")
        worker.start()
    try:
        while not stop.wait(REPORT_PERIOD):
            for worker in workers:
                worker.report()
    except KeyboardInterrupt:
        print("\nStopping receivers...", flush=True)
    finally:
        stop.set()
        # Workers use short read timeouts; in-progress connects may take 10 s.
        deadline = time.monotonic() + 11
        for worker in workers:
            worker.join(max(0, deadline - time.monotonic()))
        print("Closed.", flush=True)


if __name__ == "__main__":
    main()
