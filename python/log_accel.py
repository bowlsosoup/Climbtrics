#!/usr/bin/env python3
"""Receive Climbtrics accelerometer data over BLE and write a live text log."""
import argparse
import asyncio
from datetime import datetime
import math
from pathlib import Path
import sys
import time

from bleak import BleakClient, BleakScanner

SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
HEADER = "time_s,ax_m_s2,ay_m_s2,az_m_s2,delta_ax_m_s2,delta_ay_m_s2,delta_az_m_s2"

class LineBuffer:
    def __init__(self):
        self.pending = bytearray()

    def feed(self, data):
        self.pending.extend(data)
        if len(self.pending) > 8192:
            self.pending.clear()
            raise ValueError("BLE text buffer overflow; restart recording.")
        lines = []
        while b"\n" in self.pending:
            raw, _, rest = self.pending.partition(b"\n")
            self.pending = bytearray(rest)
            lines.append(raw.decode("utf-8", errors="replace").strip())
        return lines

def valid_row(line):
    fields = line.split(",")
    try:
        return len(fields) == 7 and all(math.isfinite(float(v)) for v in fields)
    except ValueError:
        return False

async def record(args):
    print(f"Scanning for {args.name}... Turn on Bluetooth and power the ESP32.")
    results = await BleakScanner.discover(timeout=10, return_adv=True, service_uuids=[SERVICE])
    matches = [device for device, adv in results.values()
               if (adv.local_name or device.name) == args.name
               and (not args.address or device.address == args.address)]
    if not matches:
        raise RuntimeError("ESP32 not found. Check power, Bluetooth permission, and uploaded sketch. Close other BLE clients.")
    if len(matches) > 1:
        choices = "\n".join(f"  {d.name}: {d.address}" for d in matches)
        raise RuntimeError("Multiple matching boards. Run with --address and one of these IDs:\n" + choices)
    device = matches[0]
    output = args.output or Path("logs") / ("accelerometer_ble_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".txt")
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    queue = asyncio.Queue(maxsize=2000)
    disconnected = asyncio.Event()
    framing_error = []
    buffer = LineBuffer()
    count = 0

    def notification(_, data):
        try:
            for line in buffer.feed(data):
                queue.put_nowait(line)
        except (ValueError, asyncio.QueueFull) as exc:
            framing_error.append(str(exc) or "Logging queue overflow.")

    try:
        with output.open("x", encoding="utf-8", buffering=1) as log:
            log.write(f"# Started: {datetime.now().astimezone().isoformat()}\n# Device: {device.name} {device.address}\n")
            print(f"Saving to: {output}")
            async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
                await client.start_notify(TX, notification)
                print("Connected. Keep still for calibration. Control+C stops recording.")
                await client.write_gatt_char(RX, b"r", response=True)
                ready = False
                deadline = time.monotonic() + 15
                last_data = time.monotonic()
                while True:
                    if framing_error:
                        raise RuntimeError(framing_error[0])
                    if disconnected.is_set() and queue.empty():
                        raise RuntimeError("Bluetooth disconnected. Saved rows remain; rerun to reconnect and recalibrate.")
                    try:
                        line = await asyncio.wait_for(queue.get(), timeout=1)
                    except asyncio.TimeoutError:
                        line = ""
                    if line.startswith("#"):
                        log.write(line + "\n")
                        print(line)
                        if line.startswith("# ERROR"):
                            raise RuntimeError("Sensor error; see the text log.")
                    elif line == HEADER:
                        log.write(HEADER + "\n")
                        print(HEADER, flush=True)
                        ready = True
                        last_data = time.monotonic()
                    elif line and ready:
                        if valid_row(line):
                            log.write(line + "\n")
                            print(line, flush=True)
                            count += 1
                            last_data = time.monotonic()
                        else:
                            log.write("# Discarded malformed BLE line: " + line + "\n")
                    now = time.monotonic()
                    if not ready and now > deadline:
                        raise RuntimeError("Calibration header not received. Restart ESP32 and logger.")
                    if ready and now - last_data > 10:
                        raise RuntimeError("No samples for 10 seconds. Check the ESP32.")
    finally:
        if output.exists():
            print(f"\nLog: {output}\nRecorded {count} samples in this session.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Climbtrics-Accel")
    parser.add_argument("--address", help="Optional device UUID from this Mac to select one of several boards")
    parser.add_argument("--output", type=Path, help="New .txt path; existing files are never overwritten")
    args = parser.parse_args()
    try:
        asyncio.run(record(args))
    except KeyboardInterrupt:
        print("Recording stopped.")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
