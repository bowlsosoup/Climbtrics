import asyncio
import sys
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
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


class StreamResyncTest(unittest.IsolatedAsyncioTestCase):
    async def exercise_stream(self, *, compact, new_offset, confirmed=False):
        name = "climbtrics-imu-1"
        client = Mock()
        client.services.get_characteristic.side_effect = lambda uuid: (
            object() if (uuid == bluetooth.CLOCK_UUID or
                         (compact and uuid == bluetooth.IMU_UUID) or
                         (confirmed and uuid == bluetooth.LIVE_UUID)) else None
        )
        client.start_notify = AsyncMock()
        client.stop_notify = AsyncMock()
        connection = AsyncMock()
        connection.__aenter__.return_value = client
        queue = asyncio.Queue()
        checks = []
        # A spike, a healthy reading, then sustained late data. Continuing
        # late data during cooldown must not trigger another handshake.
        ages = iter([None, .501, .500, .62, .72])

        def age(device, now):
            self.assertEqual(device, name)
            checks.append(now)
            return next(ages, .8)

        with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
              patch.object(bluetooth, "CLOCK_RESYNC_CHECK_S", .005),
              patch.object(bluetooth, "latest_imu_age", side_effect=age),
              patch.object(bluetooth, "measure_clock_offset", new_callable=AsyncMock) as measure,
              patch.object(bluetooth, "set_connected", side_effect=[1, 2, None]) as install):
            def clock_read(device, peer):
                if measure.await_count == 1:
                    return 87.
                self.assertEqual(len(checks), 5)
                return new_offset

            measure.side_effect = clock_read
            task = asyncio.create_task(bluetooth.receive_device(name, Mock(), queue))
            try:
                stream_count = 2 if compact else 1
                async with asyncio.timeout(2):
                    while client.start_notify.await_count < 2 * stream_count:
                        await asyncio.sleep(.005)
                        if task.done():
                            await task
                            self.fail("BLE session ended before telemetry resumed")
                self.assertEqual(client.stop_notify.await_count, stream_count)
                await asyncio.sleep(.03)
                self.assertEqual(len(checks), 5)
                self.assertEqual(measure.await_count, 2)
                install.assert_called_with(name, True, clock_offset_s=new_offset,
                                           keep_timing=new_offset is None)
                # A callback still pending on the old subscription keeps its
                # original clock generation even after notifications resume.
                payload = bluetooth.SAMPLE_FORMATS[2].pack(1, 0, 0, 0, 0, 0, 0)
                if compact:
                    frame = bluetooth.COMPACT_HEADER.pack(b"B", 14 + len(payload), 1, 0, 1) + payload
                else:
                    payload = bluetooth.BATCH_HEADER.pack(1, 0, 1, 100) + payload
                    frame = bluetooth.FRAME_HEADER.pack(b"CLMB", 1, 2, len(payload)) + payload
                callbacks = client.start_notify.await_args_list
                if confirmed:
                    self.assertEqual([call.args[0] for call in callbacks], [bluetooth.LIVE_UUID] * 2)
                    # Firmware may coalesce IMU and sEMG frames or split them across ATT MTUs.
                    emg = bluetooth.BATCH_HEADER.pack(2, 1, 1, 50) + b"\x12\x00"
                    frame += bluetooth.FRAME_HEADER.pack(b"CLMB", 1, 1, len(emg)) + emg
                for call in (callbacks[stream_count - 1], callbacks[-1]):
                    if confirmed:
                        for pos in range(0, len(frame), 20):
                            call.args[1](None, frame[pos:pos + 20])
                    else:
                        call.args[1](None, frame)
                for generation in (1, 2):
                    for kind in ((2, 1) if confirmed else (2,)):
                        item = queue.get_nowait()
                        self.assertEqual((item[-1], item[1].kind), (generation, kind))
            finally:
                connect.call_args.kwargs["disconnected_callback"](client)
                await asyncio.wait_for(task, 1)

    async def test_late_imu_rehandshakes_and_rotates_legacy_subscription(self):
        await self.exercise_stream(compact=False, new_offset=87.6)

    async def test_inconclusive_resync_resumes_both_compact_streams(self):
        await self.exercise_stream(compact=True, new_offset=None)

    async def test_confirmed_stream_handles_joined_and_fragmented_batches(self):
        await self.exercise_stream(compact=False, confirmed=True, new_offset=87.6)

    async def test_receiver_recovers_after_worker_stall(self):
        queue = asyncio.Queue()
        for receipt in (5., 5.1, 5.84, 5.9, 6.):
            queue.put_nowait(("climbtrics-imu-3", object(), receipt, 0., 1))
        with (patch.object(bluetooth, "time") as clock,
              patch.object(bluetooth.asyncio, "to_thread", new_callable=AsyncMock) as submit):
            clock.monotonic.return_value = 6.
            worker = asyncio.create_task(bluetooth.consume_batches(queue))
            try:
                await asyncio.wait_for(queue.join(), 1)
                self.assertEqual([call.args[3] for call in submit.await_args_list], [5.9, 6.])
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    async def test_missing_wearable_scans_back_off_while_another_streams(self):
        arm, calf = "climbtrics-imu-1", "climbtrics-imu-3"
        stop = asyncio.Event()
        scans, connections = [], []
        now = 0.
        real_sleep = asyncio.sleep

        async def sleep(seconds):
            nonlocal now
            now += seconds
            await real_sleep(0)

        async def discover(**kwargs):
            scans.append(now)
            names = (arm, calf) if len(scans) == 3 else (arm,)
            return {n: (Mock(address=n), Mock(local_name=n)) for n in names}

        async def receive(name, device, queue, ready):
            connections.append(name)
            ready.set()
            if name == calf:
                stop.set()
            await asyncio.Event().wait()

        with (patch.object(bluetooth, "time") as clock,
              patch.object(bluetooth.asyncio, "sleep", sleep),
              patch.object(bluetooth.BleakScanner, "discover", discover),
              patch.object(bluetooth, "receive_device", receive)):
            clock.monotonic.side_effect = lambda: now
            await asyncio.wait_for(bluetooth.run_ble(stop, dict.fromkeys((arm, calf))), 2)
        self.assertEqual(connections, [arm, calf])
        self.assertEqual(len(scans), 3)
        self.assertGreaterEqual(scans[2] - scans[1], bluetooth.MISSING_DEVICE_RESCAN_S)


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

    def test_overlay_can_see_a_sample_excluded_from_coaching(self):
        session = sensors.set_connected(self.name, True, clock_offset_s=90.)
        self.send(0, 10000000, 100.65, session)
        samples, timing = sensors.get_imu_frame_data(100.8, 100.7, .5, .3, (self.limb,))
        self.assertNotIn(self.limb, samples)
        self.assertAlmostEqual(timing[self.limb]["nearest"]["host_aligned_time"], 100.04)
        self.assertTrue(timing[self.limb]["handshake"])

        samples, timing = sensors.get_imu_frame_data(101., None, .5, .3, (self.limb,))
        self.assertFalse(samples)
        self.assertIsNone(timing[self.limb]["nearest"])
        self.assertAlmostEqual(timing[self.limb]["packet_age_s"], .35)
        _, timing = sensors.get_imu_frame_data(105., 105., .5, .3, (self.limb,))
        self.assertIsNone(timing[self.limb]["nearest"])
        self.assertAlmostEqual(timing[self.limb]["packet_age_s"], 4.35)

    def test_resync_age_uses_newest_sample_and_resets_with_session(self):
        session = sensors.set_connected(self.name, True, clock_offset_s=90.)
        self.assertIsNone(sensors.latest_imu_age(self.name, 100.))
        self.send(0, 10000000, 100.60, session)
        self.assertAlmostEqual(sensors.latest_imu_age(self.name, 100.60), .56)
        sensors.get_imu_samples(104.)  # pose history has expired
        self.assertAlmostEqual(sensors.latest_imu_age(self.name, 104.), 3.96)
        resumed = sensors.set_connected(self.name, True, keep_timing=True)
        self.send(1, 10050000, 104., session)  # old notification after the pause
        self.assertAlmostEqual(sensors.latest_imu_age(self.name, 104.), 3.96)
        self.send(2, 10100000, 104., resumed)
        self.assertAlmostEqual(sensors.latest_imu_age(self.name, 104.), 3.86)
        self.assertEqual(sensors.handshake_offsets[self.name], 90.)
        sensors.set_connected(self.name, True, clock_offset_s=90.1)
        self.assertIsNone(sensors.latest_imu_age(self.name, 104.))
