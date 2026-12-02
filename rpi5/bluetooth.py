"""BLE discovery, reconnects, and decoding for Climbtrics wearables."""

import asyncio
import math
import struct
import time
from dataclasses import dataclass

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

from ble_clock import ClockObservation
from sensors import (DEVICE_LOCATIONS, close_log, latest_imu_age, on_batch,
                     get_clock_fit, open_log, record_pi_clock_write, refresh_clock, set_connected)

SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
SEMG_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
IMU_UUID = "6e400004-b5a3-f393-e0a9-e50e24dcca9e"
CLOCK_UUID = "6e400005-b5a3-f393-e0a9-e50e24dcca9e"
LIVE_UUID = "6e400006-b5a3-f393-e0a9-e50e24dcca9e"
CLOCK_TIMESYNC_UUID = "6e400007-b5a3-f393-e0a9-e50e24dcca9e"
CLOCK_REPLY = struct.Struct("<q")  # esp_timer_get_time(), microseconds since boot
CLOCK_TIMESYNC_REPLY = struct.Struct("<qq")  # Read callback entry and reply preparation
CLOCK_TIMESYNC_WRITE = struct.Struct("<qqi")  # wearable us, Pi monotonic us, rate correction ppb
CLOCK_PROBES = 6
CLOCK_MIN_REPLIES = 3
CLOCK_PROBE_TIMEOUT_S = 0.25
CLOCK_MAX_UNCERTAINTY_S = 0.050
CLOCK_REFRESH_S = 60.0
CLOCK_RESYNC_DELAY_S = 0.500  # Age of the latest IMU sample on the Pi clock
CLOCK_RESYNC_CHECK_S = 0.25   # Require two consecutive checks above the limit
CLOCK_RESYNC_COOLDOWN_S = 5.0
# Must match SAMPLE_SEMG_F and SAMPLE_IMU_F in the compact wearable firmware.
SAMPLE_RATES = {1: 50, 2: 100}
COMPACT_HEADER = struct.Struct("<cHqIH")

RECONNECT_DELAY = 3.0
MISSING_DEVICE_RESCAN_S = 12.0  # Leave airtime for active telemetry between scans.
MAX_RECEIVER_QUEUE_AGE_S = 0.15  # Time waiting on the Pi after BLE receipt.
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
    pi_timestamp: bool = False


class FrameDecoder:
    """Reassemble the BLE stream into complete CLMB batches."""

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

            if (version not in (1, 2) or sample_format is None or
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
                Batch(kind, timestamp_us, index, rate_hz, samples, pi_timestamp=version == 2)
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


def clock_characteristic(client):
    for uuid in (CLOCK_TIMESYNC_UUID, CLOCK_UUID):
        if client.services.get_characteristic(uuid) is not None:
            return uuid
    return None


async def measure_clock(name, client, uuid):
    """Bound Pi monotonic time minus wearable time using fresh GATT reads."""
    if uuid is None:
        print(f"[{name}] Clock sync unavailable on wearable.", flush=True)
        return None

    extended = uuid == CLOCK_TIMESYNC_UUID
    reply_format = CLOCK_TIMESYNC_REPLY if extended else CLOCK_REPLY
    lower, upper = -math.inf, math.inf
    replies = 0
    best_rtt = math.inf
    previous_us = -1
    for _ in range(CLOCK_PROBES):
        sent = time.monotonic()
        try:
            data = await asyncio.wait_for(
                client.read_gatt_char(uuid, use_cached=False), CLOCK_PROBE_TIMEOUT_S
            )
        except (asyncio.TimeoutError, BleakError, OSError):
            if not client.is_connected:
                break
            continue
        received = time.monotonic()
        if len(data) != reply_format.size:
            continue
        stamps = reply_format.unpack(data)
        request_us, reply_us = stamps[0], stamps[-1]
        if request_us <= previous_us or reply_us < request_us:
            continue
        previous_us = request_us
        # A request cannot reach the wearable before the Pi sends it. The
        # response cannot reach the Pi before the wearable prepares it.
        lower = max(lower, sent - request_us / 1e6)
        upper = min(upper, received - reply_us / 1e6)
        best_rtt = min(best_rtt, received - sent)
        replies += 1

    uncertainty = (upper - lower) / 2
    if replies >= CLOCK_MIN_REPLIES and 0 <= uncertainty <= CLOCK_MAX_UNCERTAINTY_S:
        print(f"[{name}] Clock sync ready ({replies}/{CLOCK_PROBES} reads, "
              f"best RTT {best_rtt * 1000:.1f} ms, offset uncertainty "
              f"+/-{uncertainty * 1000:.1f} ms).", flush=True)
        return ClockObservation(request_us / 1e6, (lower + upper) / 2, uncertainty,
                                received, replies, best_rtt, "extended" if extended else "legacy")
    print(f"[{name}] Clock sync inconclusive ({replies}/{CLOCK_PROBES} reads).", flush=True)
    return None


async def send_pi_clock(name, client, uuid, fit):
    """Give the wearable an anchor on Pi monotonic time and the measured rate."""
    if fit is None:
        return False
    if uuid != CLOCK_TIMESYNC_UUID:
        return True
    anchor = fit.observations[-1].device_s
    payload = CLOCK_TIMESYNC_WRITE.pack(round(anchor * 1e6),
                                       round(fit.host_time(anchor) * 1e6),
                                       round(fit.rate_error * 1e9))
    try:
        await asyncio.wait_for(client.write_gatt_char(uuid, payload, response=True),
                               CLOCK_PROBE_TIMEOUT_S)
    except (asyncio.TimeoutError, BleakError, OSError) as exc:
        print(f"[{name}] Could not write Pi clock to wearable: {exc}", flush=True)
        return False
    else:
        record_pi_clock_write(name, time.monotonic())
        print(f"[{name}] Pi clock sent to wearable ({fit.rate_error * 1e6:+.1f} ppm).",
              flush=True)
        return True


def next_clock_refresh(clock_ready):
    retry_s = min(CLOCK_REFRESH_S, CLOCK_RESYNC_COOLDOWN_S)
    return time.monotonic() + (CLOCK_REFRESH_S if clock_ready else retry_s)


async def receive_device(name, device, queue, connected_event=None):
    disconnected = asyncio.Event()
    notifications = 0
    decoded = 0

    def record_notification(data):
        nonlocal notifications
        notifications += 1
        if notifications == 1:
            print(f"[{name}] First notification: {len(data)} bytes; "
                  f"prefix={bytes(data[:24]).hex(' ')}", flush=True)

    def enqueue(batch, received, host_time, session):
        nonlocal decoded
        decoded += 1
        if decoded == 1:
            print(f"[{name}] First decoded batch: kind={batch.kind}, "
                  f"samples={len(batch.samples)}, rate={batch.rate_hz}Hz", flush=True)
        if queue.full():
            queue.get_nowait()
            queue.task_done()
        queue.put_nowait((name, batch, received, host_time, session))

    def batch_callback(kind, session, decoder):
        def notification(characteristic, data):
            received, host_time = time.monotonic(), time.time()
            record_notification(data)
            if kind is None:
                for batch in decoder.feed(data):
                    if batch.kind != 2 or all(math.isfinite(v) for sample in batch.samples for v in sample):
                        enqueue(batch, received, host_time, session)
                return
            try:
                enqueue(decode_notification(kind, data), received, host_time, session)
            except ValueError as exc:
                print(f"[{name}] Dropped notification: {exc}", flush=True)
        return notification

    async def subscribe(client, streams, session):
        # A pause can split a CLMB frame. Each subscription owns its decoder
        # and timing session, including callbacks already queued by BlueZ.
        decoder = FrameDecoder()
        for uuid, kind in streams:
            await client.start_notify(uuid, batch_callback(kind, session, decoder))
        return decoder

    try:
        async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
            clock_uuid = clock_characteristic(client)
            observation = await measure_clock(name, client, clock_uuid)
            if observation is None:
                print(f"[{name}] Using packet arrival timing.", flush=True)
            session = set_connected(name, True, clock_observation=observation)
            clock_ready = observation is not None
            if observation is not None and clock_uuid == CLOCK_TIMESYNC_UUID:
                clock_ready = await send_pi_clock(name, client, clock_uuid, get_clock_fit(name))
            if client.services.get_characteristic(LIVE_UUID) is not None:
                protocol = "confirmed CLMB"
                streams = ((LIVE_UUID, None),)
            elif client.services.get_characteristic(IMU_UUID) is not None:
                protocol = "compact"
                streams = ((SEMG_UUID, 1), (IMU_UUID, 2))
            else:
                protocol = "legacy"
                streams = ((SEMG_UUID, None),)
            legacy = await subscribe(client, streams, session)
            # Let the firmware enforce minimum MTU. BlueZ's public mtu_size
            # can report 23 even when a larger MTU has been negotiated.
            if connected_event is not None:
                connected_event.set()
            print(f"[{name}/{DEVICE_LOCATIONS[name]}] BLE connected to {device.address} "
                  f"({protocol} protocol)", flush=True)
            check_interval = CLOCK_RESYNC_CHECK_S if clock_uuid else 5.0
            next_report = time.monotonic() + 5.0
            next_refresh = next_clock_refresh(clock_ready)
            retry_after = 0.0
            late_on_last_check = False
            while not disconnected.is_set():
                try:
                    await asyncio.wait_for(disconnected.wait(), timeout=check_interval)
                    break
                except asyncio.TimeoutError:
                    pass
                now = time.monotonic()
                if decoded == 0 and now >= next_report:
                    print(f"[{name}] Waiting for data: {notifications} notifications, "
                          f"0 decoded batches, {legacy.discarded_bytes} discarded bytes. "
                          + ("Check wearable acquisition and notification transmission."
                             if notifications == 0 else
                             "Notification bytes do not form valid batches for the selected protocol."),
                          flush=True)
                    next_report = now + 5.0
                if not clock_uuid or now < retry_after:
                    continue
                age = latest_imu_age(name, now)
                late = age is not None and age > CLOCK_RESYNC_DELAY_S
                if not (late and late_on_last_check):
                    late_on_last_check = late
                    if not late and now >= next_refresh:
                        observation = await measure_clock(name, client, clock_uuid)
                        clock_ready = False
                        if observation is not None and not disconnected.is_set():
                            fit = refresh_clock(name, session, observation)
                            clock_ready = await send_pi_clock(name, client, clock_uuid, fit)
                        next_refresh = next_clock_refresh(clock_ready)
                    continue

                print(f"[{name}] Clock resync: newest IMU sample is {age * 1000:.0f} ms old. "
                      "Pausing notifications for clock reads.", flush=True)
                # The wearable drains its send queues while telemetry is unsubscribed.
                # Other devices continue streaming during this wearable's handshake.
                for uuid, _ in streams:
                    await client.stop_notify(uuid)
                observation = await measure_clock(name, client, clock_uuid)
                if disconnected.is_set():
                    break
                if observation is None:
                    print(f"[{name}] Resuming with the previous timing estimate.", flush=True)
                session = set_connected(name, True, clock_observation=observation,
                                        keep_timing=observation is None, refit=True)
                clock_ready = observation is not None
                if observation is not None and clock_uuid == CLOCK_TIMESYNC_UUID:
                    clock_ready = await send_pi_clock(name, client, clock_uuid, get_clock_fit(name))
                legacy = await subscribe(client, streams, session)
                retry_after = time.monotonic() + CLOCK_RESYNC_COOLDOWN_S
                next_refresh = next_clock_refresh(clock_ready)
                late_on_last_check = False
    finally:
        set_connected(name, False)


async def consume_batches(queue):
    while True:
        name, batch, received, host_time, session = await queue.get()
        try:
            # During a processing stall, catch up to current BLE arrivals.
            # A delayed radio delivery still keeps its true acquisition time.
            if not queue.empty() and time.monotonic() - received > MAX_RECEIVER_QUEUE_AGE_S:
                continue
            # Keep CSV writes and processing off the BLE event loop.
            await asyncio.to_thread(on_batch, name, batch, received, host_time, session)
        finally:
            queue.task_done()


async def run_ble(stop_event, device_addresses=None):
    """Connect sequentially, then maintain concurrent BLE notification sessions.

    Scanning is stopped before opening each connection. Missing or disconnected
    wearables are retried while successfully connected wearables keep streaming.
    """
    targets = (dict(device_addresses) if device_addresses is not None
               else dict.fromkeys(DEVICE_LOCATIONS))
    for name, address in targets.items():
        if name not in DEVICE_LOCATIONS:
            raise ValueError(f"Unknown Climbtrics wearable: {name}")
        if address is not None and (
            not isinstance(address, str) or address.startswith('/dev/')
        ):
            raise ValueError(f"{name}: expected a BLE address or None")

    queue = asyncio.Queue(maxsize=512)
    consumer = asyncio.create_task(consume_batches(queue))
    sessions = {}
    retry_at = {name: 0.0 for name in targets}

    async def session(name, device, connected_event):
        try:
            await receive_device(name, device, queue, connected_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[{name}] Connection/stream error: {exc}", flush=True)
        finally:
            retry_at[name] = time.monotonic() + RECONNECT_DELAY

    try:
        while not stop_event.is_set():
            if consumer.done():
                consumer.result()

            # Remove old sessions so disconnected devices can reconnect.
            for name, task in list(sessions.items()):
                if task.done():
                    try:
                        task.result()
                    except asyncio.CancelledError:
                        pass
                    del sessions[name]

            pending = [name for name in targets
                       if name not in sessions and time.monotonic() >= retry_at[name]]
            if not pending:
                await asyncio.sleep(0.5)
                continue

            # Collect advertisements for a limited time, and fully stop the
            # scanner before attempting a connection (BlueZ adapter friendly).
            #print(f"[BLE] Scanning for: {', '.join(pending)}", flush=True)
            discovered = await BleakScanner.discover(timeout=3.0, return_adv=True)
            matches = {}
            for device, advertisement in discovered.values():
                advertised_name = advertisement.local_name or device.name or ""
                #print(f"[BLE] Found {advertised_name!r} @ {device.address}", flush=True)
                for name in pending:
                    address = targets[name]
                    name_matches = advertised_name in (
                        name, name.replace('-imu-', '-wearable-')
                    )
                    if ((address and device.address.lower() == address.lower()) or
                            (address is None and name_matches)):
                        matches.setdefault(name, device)

            if sessions:
                next_scan = time.monotonic() + MISSING_DEVICE_RESCAN_S
                for name in pending:
                    if name not in matches:
                        retry_at[name] = next_scan

            # Establish one new connection per scan cycle; wait for its BLE
            # subscriptions to start before scanning for another wearable.
            candidate = next(((name, matches[name]) for name in pending
                              if name in matches), None)
            if candidate is None:
                #print("[BLE] No pending wearables found; retrying", flush=True)
                await asyncio.sleep(0.5)
                continue

            name, device = candidate
            print(f"[BLE] Connecting {name} @ {device.address}", flush=True)
            connected_event = asyncio.Event()
            task = asyncio.create_task(session(name, device, connected_event))
            sessions[name] = task
            try:
                wait_ready = asyncio.create_task(connected_event.wait())
                done, _ = await asyncio.wait(
                    (wait_ready, task), timeout=15.0,
                    return_when=asyncio.FIRST_COMPLETED
                )
                if wait_ready in done and connected_event.is_set():
                    print(f"[BLE] {name} subscribed; connecting remaining devices", flush=True)
                elif task in done:
                    print(f"[BLE] {name} connection exited before subscription", flush=True)
                else:
                    print(f"[BLE] {name} connection timeout; retrying later", flush=True)
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    retry_at[name] = time.monotonic() + RECONNECT_DELAY
            finally:
                wait_ready.cancel()
                await asyncio.gather(wait_ready, return_exceptions=True)
            await asyncio.sleep(0.3)
    finally:
        for task in sessions.values():
            task.cancel()
        await asyncio.gather(*sessions.values(), return_exceptions=True)
        # The consumer writes incoming batches independently of BLE sessions.
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)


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
