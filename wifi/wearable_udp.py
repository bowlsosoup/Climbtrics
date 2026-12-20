"""Receive wearable telemetry and synchronize clocks over UDP."""

import errno
import math
import os
import secrets
import socket
import struct
import time
from dataclasses import dataclass, field

from wearable_clock import ClockObservation
from sensors import (DEFAULT_WEARABLES, close_log, on_batch, open_log,
                     record_pi_clock_write, refresh_clock, set_connected)
from wearable_layout import DEVICE_LOCATIONS

PI_ADDRESS = "10.42.0.1"
PORT = 50000
HEADER = struct.Struct("<4sBBII")
MAGIC = b"CTW1"
HELLO, PROBE, REPLY, CLOCK, ACK, DATA = range(1, 7)
PROBE_ID = struct.Struct("<I")
CLOCK_REPLY = struct.Struct("<Iqq")
CLOCK_UPDATE = struct.Struct("<Iqqi")
FRAME = struct.Struct("<4sBBHqIHH")
SAMPLES = {1: struct.Struct("<H"), 2: struct.Struct("<7f")}
MAX_DATAGRAM = 1200
PEER_TIMEOUT = 3.0
PROBE_TIMEOUT = 0.25
CLOCK_REFRESH = 30.0


@dataclass
class Batch:
    kind: int
    timestamp_us: int
    index: int
    rate_hz: int
    samples: list
    pi_timestamp: bool


def decode_batches(payload):
    """Validate every whole CLMB frame before accepting the datagram."""
    batches = []
    offset = 0
    while offset < len(payload):
        if len(payload) - offset < FRAME.size:
            raise ValueError("Truncated frame")
        magic, version, kind, size, timestamp, index, count, rate = FRAME.unpack_from(payload, offset)
        sample_format = SAMPLES.get(kind)
        end = offset + 8 + size
        if (magic != b"CLMB" or version not in (1, 2) or sample_format is None
                or not 1 <= count <= 32 or not 1 <= rate <= 1000 or timestamp < 0
                or end > len(payload) or size != 16 + count * sample_format.size):
            raise ValueError("Invalid frame")
        samples = list(sample_format.iter_unpack(payload[offset + FRAME.size:end]))
        if kind == 2 and not all(math.isfinite(value) for sample in samples for value in sample):
            raise ValueError("Invalid IMU sample")
        batches.append(Batch(kind, timestamp, index, rate, samples, version == 2))
        offset = end
    return batches


@dataclass
class Peer:
    address: tuple
    boot: int
    last_seen: float
    session: int | None = None
    next_sync: float = 0.0
    attempts: int = 0
    probe: int = 0
    sent: float = 0.0
    deadline: float = 0.0
    ack: int | None = None
    observations: list = field(default_factory=list)
    indices: dict = field(default_factory=dict)


def send_control(sock, packet, address):
    try:
        sock.sendto(packet, address)
    except OSError as exc:
        # Wait for rediscovery if the hotspot or peer temporarily disappears.
        if exc.errno not in (errno.ENETUNREACH, errno.ENETDOWN, errno.EHOSTUNREACH,
                             errno.EADDRNOTAVAIL, errno.ENOBUFS):
            raise


def advance_clock(sock, peer, device, token, now, name):
    if now < max(peer.deadline, peer.next_sync):
        return
    if peer.attempts < 6:
        peer.probe += 1
        peer.attempts += 1
        peer.sent = time.monotonic()
        peer.deadline = peer.sent + PROBE_TIMEOUT
        send_control(sock, HEADER.pack(MAGIC, PROBE, device, peer.boot, token)
                    + PROBE_ID.pack(peer.probe), peer.address)
        return

    replies = peer.observations
    peer.observations = []
    peer.attempts = 0
    peer.next_sync = now + 5
    peer.ack = None
    if len(replies) < 3 or peer.session is None:
        return
    lower = max(reply[0] for reply in replies)
    upper = min(reply[1] for reply in replies)
    uncertainty = (upper - lower) / 2
    if not 0 <= uncertainty <= 0.050:
        return
    _, _, device_time, received, _ = replies[-1]
    observation = ClockObservation(device_time, (lower + upper) / 2, uncertainty,
                                   received, len(replies), min(reply[4] for reply in replies), "udp")
    fit = refresh_clock(name, peer.session, observation)
    if fit is None:
        return
    peer.ack = peer.probe
    send_control(sock, HEADER.pack(MAGIC, CLOCK, device, peer.boot, token)
                + CLOCK_UPDATE.pack(peer.ack, round(device_time * 1e6),
                                    round(fit.host_time(device_time) * 1e6),
                                    round(fit.rate_error * 1e9)), peer.address)


def receive_udp(stop_event, devices=DEFAULT_WEARABLES, *, bind=None):
    """Receive selected wearables until stopped. The caller owns CSV logging."""
    names = {int(name.rsplit("-", 1)[1]): name for name in devices if name in DEVICE_LOCATIONS}
    peers = {}
    token = secrets.randbelow(2**32 - 1) + 1
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(bind if bind is not None else (os.environ.get("CLIMBTRICS_UDP_BIND", PI_ADDRESS), PORT))
        sock.settimeout(0.02)
        print(f"Wearable UDP receiver listening on {sock.getsockname()}", flush=True)
        try:
            while not stop_event.is_set():
                now = time.monotonic()
                for device, peer in list(peers.items()):
                    name = names[device]
                    if now - peer.last_seen >= PEER_TIMEOUT:
                        set_connected(name, False)
                        del peers[device]
                    else:
                        advance_clock(sock, peer, device, token, now, name)
                try:
                    packet, address = sock.recvfrom(MAX_DATAGRAM + 1)
                except socket.timeout:
                    continue
                received = time.monotonic()
                if not HEADER.size <= len(packet) <= MAX_DATAGRAM:
                    continue
                magic, kind, device, boot, receiver = HEADER.unpack_from(packet)
                if magic != MAGIC or device not in names or boot == 0:
                    continue
                name = names[device]
                payload = packet[HEADER.size:]
                peer = peers.get(device)
                if kind == HELLO and not payload and receiver == 0:
                    if peer is None or (peer.boot, peer.address) != (boot, address):
                        if peer is not None:
                            set_connected(name, False)
                        peers[device] = Peer(address, boot, received)
                    continue
                if (peer is None or (peer.boot, peer.address) != (boot, address)
                        or receiver != token):
                    continue
                if kind == REPLY and len(payload) == CLOCK_REPLY.size:
                    probe, entered, replied = CLOCK_REPLY.unpack(payload)
                    if (probe == peer.probe and peer.sent <= received <= peer.deadline
                            and 0 <= entered <= replied):
                        lower, upper = peer.sent - entered / 1e6, received - replied / 1e6
                        if lower <= upper:
                            peer.observations.append((lower, upper, entered / 1e6,
                                                      received, received - peer.sent))
                        peer.deadline = received + 0.02
                        peer.sent = math.inf  # Ignore duplicate replies until the next probe.
                elif kind == ACK and len(payload) == PROBE_ID.size:
                    if PROBE_ID.unpack(payload)[0] == peer.ack:
                        record_pi_clock_write(name, received)
                        peer.ack = None
                        peer.next_sync = received + CLOCK_REFRESH
                elif kind == DATA:
                    try:
                        batches = decode_batches(payload)
                    except ValueError:
                        continue
                    if not batches:
                        continue
                    peer.last_seen = received
                    if peer.session is None:
                        peer.session = set_connected(name, True)
                        print(f"[{name}/{DEVICE_LOCATIONS[name]}] UDP streaming from {address}", flush=True)
                    host_time = time.time()
                    for batch in batches:
                        previous = peer.indices.get(batch.kind)
                        if previous is not None and not 0 < (batch.index - previous) % 2**32 < 2**31:
                            continue
                        peer.indices[batch.kind] = batch.index
                        on_batch(name, batch, received, host_time, peer.session)
        finally:
            for device in peers:
                set_connected(names[device], False)


def run_wearable_udp(stop_event, devices=DEFAULT_WEARABLES, *, on_error=None):
    """Capture thread entry point with CSV logging."""
    try:
        open_log()
        receive_udp(stop_event, devices)
    except Exception as exc:
        print(f"Wearable UDP receiver error: {exc}", flush=True)
        if on_error is not None:
            on_error(exc)
        stop_event.set()
    finally:
        close_log()
