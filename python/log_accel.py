"""Receive the ESP32's packed 26-byte samples and save raw values to CSV."""
import asyncio
import csv
import struct
import sys
from datetime import datetime

from bleak import BleakClient, BleakScanner

NAME = "ESP32-EMG-IMU"
DATA_UUID = "8a100002-6e31-4c70-9d51-45c3ba21f901"
SAMPLE = struct.Struct("<IHH9h")  # Little-endian; no padding.
HEADER = "us,seq,emg,gx,gy,gz,ax,ay,az,mx,my,mz".split(",")


async def main(path):
    print(f"Searching for {NAME}...")
    device = await BleakScanner.find_device_by_name(NAME, timeout=15)
    if device is None:
        raise RuntimeError("ESP32 not found. Check power and Bluetooth.")

    disconnected = asyncio.Event()
    count = 0
    with open(path, "x", newline="") as file:  # Refuse to overwrite.
        writer = csv.writer(file)
        writer.writerow(HEADER)

        def receive(_, payload):
            nonlocal count
            if len(payload) != 7 * SAMPLE.size:
                print(f"Ignoring unexpected packet: {len(payload)} bytes")
                return
            writer.writerows(SAMPLE.iter_unpack(payload))
            count += 7

        try:
            async with BleakClient(
                device, disconnected_callback=lambda _: disconnected.set()
            ) as client:
                # macOS handles MTU negotiation automatically.
                if client.mtu_size < 185:
                    raise RuntimeError(f"MTU {client.mtu_size}; need at least 185")
                await client.start_notify(DATA_UUID, receive)
                print(f"Recording to {path}. Press Ctrl+C to stop.")
                while not disconnected.is_set():
                    try:
                        await asyncio.wait_for(disconnected.wait(), timeout=1)
                    except asyncio.TimeoutError:
                        pass
                    file.flush()
                    print(f"\r{count} samples saved", end="", flush=True)
                print("\nESP32 disconnected.")
        finally:
            file.flush()
            print(f"\nSaved {count} samples to {path}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime(
        "samples_%Y%m%d_%H%M%S.csv"
    )
    try:
        asyncio.run(main(path))
    except KeyboardInterrupt:
        pass
