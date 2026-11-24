#!/usr/bin/env python3
"""Print wearable sEMG samples. Install: python3 -m pip install bleak"""

import argparse
import asyncio
import struct

from bleak import BleakClient, BleakScanner

TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class Receiver:
    def __init__(self):
        self.buffer = bytearray()

    def notification(self, characteristic, data):
        self.buffer.extend(data)
        while True:
            start = self.buffer.find(b"CLMB")
            if start < 0:
                # Keep any partial magic at the end of a notification.
                self.buffer[:] = self.buffer[-3:]
                return
            del self.buffer[:start]
            if len(self.buffer) < 8:
                return
            version, kind, payload_size = struct.unpack_from("<BBH", self.buffer, 4)
            if version != 1 or kind not in (1, 2) or not 16 <= payload_size <= 912:
                del self.buffer[0]
                continue
            if len(self.buffer) < 24:
                return
            timestamp, batch, count, rate = struct.unpack_from("<qIHH", self.buffer, 8)
            sample_size = 2 if kind == 1 else 28
            if not 1 <= count <= 32 or payload_size != 16 + count * sample_size:
                del self.buffer[0]
                continue
            packet_size = 8 + payload_size
            if len(self.buffer) < packet_size:
                return
            if kind == 1:
                samples = struct.unpack_from(f"<{count}H", self.buffer, 24)
                print(f"sEMG batch={batch} ts_us={timestamp} rate={rate}Hz samples={list(samples)}", flush=True)
            del self.buffer[:packet_size]


async def main(args):
    print(f"Scanning for {args.address or args.name}...", flush=True)
    if args.address:
        device = await BleakScanner.find_device_by_address(args.address, timeout=20)
    else:
        device = await BleakScanner.find_device_by_filter(
            lambda device, adv: (adv.local_name or device.name) == args.name,
            timeout=20,
        )
    if device is None:
        raise RuntimeError("Wearable not found. Check its power, name, and Bluetooth adapter.")

    disconnected = asyncio.Event()
    receiver = Receiver()
    async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
        await client.start_notify(TX_UUID, receiver.notification)
        print(f"Connected to {device.address}; waiting for sEMG (Ctrl+C to stop).", flush=True)
        await disconnected.wait()
    print("Wearable disconnected.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="climbtrics-imu-4")
    parser.add_argument("--address", help="Connect by Bluetooth address instead of name")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1, f"Error: {exc}\n")
