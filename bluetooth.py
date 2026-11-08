"""Bluetooth Classic SPP receiver using Linux /dev/rfcomm* (no pyserial)."""

import os
import select
import struct
import threading
import time
import tty
from dataclasses import dataclass

from sensors import (
    DEVICE_LOCATIONS, close_log, on_batch, open_log,
    print_metrics, set_connected,
)

RECONNECT_DELAY = 3.0
REPORT_PERIOD = 5.0
MAGIC = b"CLMB"
FRAME_HEADER = struct.Struct("<4sBBH")
BATCH_HEADER = struct.Struct("<qIHH")
SAMPLE_FORMATS = {1: struct.Struct("<H"), 2: struct.Struct("<7f")}
MAX_SAMPLES = 32


@dataclass
class Batch:
    kind: int
    timestamp_us: int
    index: int
    rate_hz: int
    samples: list


class FrameDecoder:
    """Reassemble split/joined RFCOMM byte reads into complete CLMB batches."""

    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0

    def feed(self, data):
        self.buffer.extend(data)
        batches = []

        while True:
            start = self.buffer.find(MAGIC)

            if start < 0:
                discard = max(0, len(self.buffer) - len(MAGIC) + 1)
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

            timestamp_us, index, count, rate_hz = BATCH_HEADER.unpack_from(
                self.buffer, FRAME_HEADER.size
            )

            if (timestamp_us < 0 or not 1 <= count <= MAX_SAMPLES or
                    not 1 <= rate_hz <= 1000 or
                    payload_size != BATCH_HEADER.size + count * sample_format.size):
                self.discarded_bytes += 1
                del self.buffer[0]
                continue

            frame_size = FRAME_HEADER.size + payload_size

            if len(self.buffer) < frame_size:
                break

            offset = FRAME_HEADER.size + BATCH_HEADER.size

            samples = [
                sample_format.unpack_from(
                    self.buffer, offset + i * sample_format.size
                )
                for i in range(count)
            ]

            batches.append(
                Batch(kind, timestamp_us, index, rate_hz, samples)
            )

            del self.buffer[:frame_size]

        return batches


def read_device(name, port, stop_event):
    """Reconnect if needed. The ESP32 is already streaming; no BLE r/s commands."""

    while not stop_event.is_set():
        fd = None

        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)

            # Binary data must bypass terminal line processing
            tty.setraw(fd)

            decoder = FrameDecoder()
            set_connected(name, True)

            print(
                f"[{name}/{DEVICE_LOCATIONS[name]}] Reading {port}",
                flush=True
            )

            while not stop_event.is_set():
                readable, _, _ = select.select([fd], [], [], 0.2)

                if not readable:
                    continue

                try:
                    data = os.read(fd, 4096)
                except BlockingIOError:
                    continue

                if not data:
                    raise OSError("RFCOMM disconnected")

                for batch in decoder.feed(data):
                    on_batch(name, batch)

        except (OSError, ValueError) as exc:
            if not stop_event.is_set():
                print(
                    f"[{name}] {exc}; retrying in {RECONNECT_DELAY:g}s",
                    flush=True
                )

        finally:
            set_connected(name, False)

            if fd is not None:
                os.close(fd)

        stop_event.wait(RECONNECT_DELAY)


def run_bluetooth(stop_event, device_ports):
    """Entry point called by main.py's background thread."""

    workers = []

    try:
        open_log()

        for name, port in device_ports.items():
            if name not in DEVICE_LOCATIONS:
                raise ValueError(f"Unknown Climbtrics wearable: {name}")

            worker = threading.Thread(
                target=read_device,
                args=(name, port, stop_event),
                name=f"RFCOMM-{name}"
            )

            worker.start()
            workers.append(worker)

        #while not stop_event.wait(REPORT_PERIOD):
            #print_metrics()

    except Exception as exc:
        print(f"Bluetooth Classic receiver error: {exc}", flush=True)

    finally:
        for worker in workers:
            worker.join()

        #print_metrics()
        close_log()

        print("Bluetooth Classic receiver stopped", flush=True)