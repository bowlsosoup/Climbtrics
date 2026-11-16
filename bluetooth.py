"""BLE discovery, reconnects, and decoding for Climbtrics wearables."""

import asyncio
import math
import struct
import time
from dataclasses import dataclass

from bleak import BleakClient, BleakScanner

from sensors import DEVICE_LOCATIONS, close_log, on_batch, open_log, set_connected

SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
SEMG_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
IMU_UUID = "6e400004-b5a3-f393-e0a9-e50e24dcca9e"
# Must match SAMPLE_SEMG_F and SAMPLE_IMU_F in the compact wearable firmware.
SAMPLE_RATES = {1: 50, 2: 100}
COMPACT_HEADER = struct.Struct("<cHqIH")

RECONNECT_DELAY = 3.0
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
    """Reassemble split/joined legacy BLE notifications into complete CLMB batches."""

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



def decode_notification(kind, data):
    """Decode one compact batch; never retain fragments across notifications."""
    if len(data) < COMPACT_HEADER.size:
        raise ValueError("Truncated batch header")
    magic, payload_size, timestamp, index, count = COMPACT_HEADER.unpack_from(data)
    sample_format = SAMPLE_FORMATS[kind]
    if (magic != b"B" or timestamp < 0 or not 1 <= count <= MAX_SAMPLES or
            payload_size != 14 + count * sample_format.size or
            len(data) != 3 + payload_size):
        raise ValueError("Invalid batch header or length")
    samples = list(sample_format.iter_unpack(data[COMPACT_HEADER.size:]))
    if kind == 2 and not all(math.isfinite(v) for sample in samples for v in sample):
        raise ValueError("Nonfinite IMU sample")
    return Batch(kind, timestamp, index, SAMPLE_RATES[kind], samples)


async def receive_device(name, device, queue):
    disconnected = asyncio.Event()
    legacy = FrameDecoder()
    notifications = 0
    decoded = 0

    def record_notification(data):
        nonlocal notifications
        notifications += 1
        if notifications == 1:
            print(f"[{name}] First notification: {len(data)} bytes; "
                  f"prefix={bytes(data[:24]).hex(' ')}", flush=True)

    def enqueue(batch):
        nonlocal decoded
        decoded += 1
        if decoded == 1:
            print(f"[{name}] First decoded batch: kind={batch.kind}, "
                  f"samples={len(batch.samples)}, rate={batch.rate_hz}Hz", flush=True)
        try:
            queue.put_nowait((name, batch))
        except asyncio.QueueFull:
            # Drop whole batches; subsequent batch indices expose the gap.
            pass

    def compact_callback(kind):
        def notification(characteristic, data):
            record_notification(data)
            try:
                enqueue(decode_notification(kind, data))
            except ValueError as exc:
                print(f"[{name}] Dropped notification: {exc}", flush=True)
        return notification

    def legacy_callback(characteristic, data):
        record_notification(data)
        for batch in legacy.feed(data):
            if batch.kind != 2 or all(math.isfinite(v) for sample in batch.samples for v in sample):
                enqueue(batch)

    try:
        async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
            compact = client.services.get_characteristic(IMU_UUID) is not None
            if compact:
                await client.start_notify(SEMG_UUID, compact_callback(1))
                await client.start_notify(IMU_UUID, compact_callback(2))
            else:
                await client.start_notify(SEMG_UUID, legacy_callback)
            # Let the firmware enforce minimum MTU. BlueZ's public mtu_size
            # can report 23 even when a larger MTU has been negotiated.
            set_connected(name, True)
            print(f"[{name}/{DEVICE_LOCATIONS[name]}] BLE connected to {device.address} "
                  f"({'compact' if compact else 'legacy'} protocol)", flush=True)
            while not disconnected.is_set():
                try:
                    await asyncio.wait_for(disconnected.wait(), timeout=5)
                except asyncio.TimeoutError:
                    if decoded == 0:
                        print(f"[{name}] Waiting for data: {notifications} notifications, "
                              f"0 decoded batches, {legacy.discarded_bytes} discarded bytes. "
                              + ("Check wearable acquisition and notification transmission."
                                 if notifications == 0 else
                                 "Notification bytes do not form valid batches for the selected protocol."),
                              flush=True)
    finally:
        set_connected(name, False)


async def consume_batches(queue):
    while True:
        name, batch = await queue.get()
        try:
            # Keep CSV writes and processing off the BLE event loop.
            await asyncio.to_thread(on_batch, name, batch)
        finally:
            queue.task_done()


async def run_ble(stop_event, device_addresses=None):
    """Share one scanner across wearables; reconnect without RFCOMM bindings.

    Keys are logical names from DEVICE_LOCATIONS. Values are optional BLE
    addresses; None discovers by name. The wearable-N naming is also accepted.
    """
    targets = dict(device_addresses) if device_addresses is not None else dict.fromkeys(DEVICE_LOCATIONS)
    for name, address in targets.items():
        if name not in DEVICE_LOCATIONS:
            raise ValueError(f"Unknown Climbtrics wearable: {name}")
        if address is not None and (not isinstance(address, str) or address.startswith('/dev/')):
            raise ValueError(f"{name}: configure a BLE address or None, not an RFCOMM port")
    queue = asyncio.Queue(maxsize=512)
    sessions = {}
    retry_at = {}
    consumer = asyncio.create_task(consume_batches(queue))

    async def session(name, device):
        try:
            await receive_device(name, device, queue)
        except Exception as exc:
            print(f"[{name}] BLE: {exc}; retrying in {RECONNECT_DELAY:g}s", flush=True)
        finally:
            retry_at[name] = time.monotonic() + RECONNECT_DELAY

    def discovered(device, advertisement):
        if stop_event.is_set():
            return
        advertised_name = advertisement.local_name or device.name
        for name, address in targets.items():
            if name in sessions and not sessions[name].done():
                continue
            if time.monotonic() < retry_at.get(name, 0):
                continue
            matches = (device.address.lower() == address.lower() if address else
                       advertised_name in (name, name.replace('-imu-', '-wearable-')))
            if matches:
                sessions[name] = asyncio.create_task(session(name, device))
                break

    try:
        async with BleakScanner(detection_callback=discovered):
            while not stop_event.is_set():
                if consumer.done():
                    consumer.result()
                await asyncio.sleep(0.1)
    finally:
        for task in sessions.values():
            task.cancel()
        await asyncio.gather(*sessions.values(), return_exceptions=True)
        if not consumer.done():
            drained = asyncio.create_task(queue.join())
            try:
                await asyncio.wait((drained, consumer), return_when=asyncio.FIRST_COMPLETED)
            finally:
                drained.cancel()
                await asyncio.gather(drained, return_exceptions=True)
        consumer_error = consumer.exception() if consumer.done() and not consumer.cancelled() else None
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        if consumer_error is not None:
            raise consumer_error


def run_bluetooth(stop_event, device_addresses=None):
    """Thread entry point used by main.py."""
    try:
        open_log()
        asyncio.run(run_ble(stop_event, device_addresses))
    except Exception as exc:
        print(f"BLE receiver error: {exc}", flush=True)
        stop_event.set()
    finally:
        close_log()
        print("BLE receiver stopped", flush=True)
