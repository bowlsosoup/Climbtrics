import sys
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import bluetooth
    import sensors


class ClockHandshakeTest(unittest.IsolatedAsyncioTestCase):
    async def test_asymmetric_and_delayed_reads(self):
        pi_time = 100.
        true_offset = 87.
        # Each pair is the request and reply delay in seconds.
        delays = iter([(.003, .090), (.100, .003), (.020, .020),
                       (.010, .015), (.060, .070), (.010, .020)])

        async def read(uuid, *, use_cached):
            nonlocal pi_time
            self.assertEqual(uuid, bluetooth.CLOCK_UUID)
            self.assertFalse(use_cached)
            request, reply = next(delays)
            device_us = round((pi_time + request - true_offset) * 1e6)
            pi_time += request + reply
            return bluetooth.CLOCK_REPLY.pack(device_us)

        client = Mock()
        client.read_gatt_char = AsyncMock(side_effect=read)
        with patch.object(bluetooth, "time") as clock:
            clock.monotonic.side_effect = lambda: pi_time
            offset = await bluetooth.measure_clock_offset("test", client)
        self.assertAlmostEqual(offset, true_offset)
        self.assertEqual(client.read_gatt_char.await_count, bluetooth.CLOCK_PROBES)

    async def test_old_firmware_and_unusable_replies(self):
        client = Mock()
        client.read_gatt_char = AsyncMock()
        client.services.get_characteristic.return_value = None
        self.assertIsNone(await bluetooth.measure_clock_offset("test", client))
        client.read_gatt_char.assert_not_awaited()

        client.services.get_characteristic.return_value = object()
        stale = bluetooth.CLOCK_REPLY.pack(42)
        client.read_gatt_char.side_effect = [TimeoutError(), b"", stale, stale, stale, stale]
        self.assertIsNone(await bluetooth.measure_clock_offset("test", client))


class ImuFrameTimingTest(unittest.TestCase):
    name = "climbtrics-imu-1"
    limb = sensors.DEVICE_LOCATIONS[name]

    def setUp(self):
        # Isolate the device from the application's global histories and metrics.
        for mapping, value in (
            (sensors.stats, {"connected": False, "session": 0,
                             "streams": {2: sensors.create_stream_stats()}}),
            (sensors.imu_history, deque()),
            (sensors.clock_candidates, deque()),
            (sensors.sensor_history, {"IMU": deque()}),
            (sensors.handshake_offsets, None),
        ):
            self.enterContext(patch.dict(mapping, {self.name: value}))

    def send(self, index, device_us, arrival, session):
        sample = (1., 0., 0., 0., 0., 0., 9.8)
        batch = bluetooth.Batch(2, device_us, index, 100, [sample] * 5)
        sensors.on_batch(self.name, batch, arrival, 0., session)

    def test_late_batch_still_matches_its_original_camera_frame(self):
        session = sensors.set_connected(self.name, True, clock_offset_s=90.)
        self.send(0, 10000000, 100.05, session)
        self.send(1, 10050000, 100.65, session)
        samples = sensors.get_imu_samples(100.07, .005, .005)[self.limb]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["sample_index"], 2)
        self.assertTrue(samples[0]["clock_ready"])
        self.assertGreater(samples[0]["clock_jitter_s"], .5)
        self.assertNotIn(self.limb, sensors.get_imu_samples(100.65))

    def test_reconnect_discards_old_fit_and_queued_batches(self):
        old = sensors.set_connected(self.name, True, clock_offset_s=90.)
        self.send(0, 10000000, 100.05, old)
        sensors.set_connected(self.name, False)
        new = sensors.set_connected(self.name, True, clock_offset_s=150.)
        self.send(1, 10050000, 150.8, old)
        self.send(0, 1000000, 151.05, new)
        samples = list(sensors.imu_history[self.name])
        self.assertEqual(len(samples), 5)
        self.assertEqual(samples[0]["host_aligned_time"], 151.)
        self.assertTrue(samples[0]["clock_ready"])

        fallback = sensors.set_connected(self.name, True)
        for i in range(8):
            self.send(i + 1, 1050000 + 50000 * i, 151.10 + .05 * i, fallback)
        samples = list(sensors.imu_history[self.name])
        self.assertFalse(samples[0]["clock_ready"])
        self.assertTrue(samples[-1]["clock_ready"])
        self.assertAlmostEqual(samples[-1]["host_aligned_time"], 151.45)
