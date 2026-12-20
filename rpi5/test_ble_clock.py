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
            observation = await bluetooth.measure_clock("test", client, bluetooth.CLOCK_UUID)
        self.assertAlmostEqual(observation.offset_s, true_offset)
        self.assertEqual(client.read_gatt_char.await_count, bluetooth.CLOCK_PROBES)

    async def test_old_firmware_and_unusable_replies(self):
        client = Mock()
        client.read_gatt_char = AsyncMock()
        client.services.get_characteristic.return_value = None
        self.assertIsNone(await bluetooth.measure_clock("test", client,
                                                       bluetooth.clock_characteristic(client)))
        client.read_gatt_char.assert_not_awaited()

        client.services.get_characteristic.return_value = object()
        stale = bluetooth.CLOCK_REPLY.pack(42)
        client.read_gatt_char.side_effect = [TimeoutError(), b"", stale, stale, stale, stale]
        self.assertIsNone(await bluetooth.measure_clock("test", client, bluetooth.CLOCK_UUID))

    async def test_extended_read_excludes_wearable_callback_time(self):
        now = 100.

        async def read(uuid, *, use_cached):
            nonlocal now
            self.assertEqual(uuid, bluetooth.CLOCK_TIMESYNC_UUID)
            self.assertFalse(use_cached)
            stamps = [round((now - 87. + delay) * 1e6) for delay in (.002, .122)]
            now += .124
            return bluetooth.CLOCK_TIMESYNC_REPLY.pack(*stamps)

        client = Mock()
        client.read_gatt_char = AsyncMock(side_effect=read)
        with patch.object(bluetooth, "time") as clock:
            clock.monotonic.side_effect = lambda: now
            observation = await bluetooth.measure_clock("test", client,
                                                        bluetooth.clock_characteristic(client))
        self.assertEqual(observation.protocol, "extended")
        self.assertAlmostEqual(observation.offset_s, 87.)
        self.assertAlmostEqual(observation.uncertainty_s, .002)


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
              patch.object(bluetooth, "measure_clock", new_callable=AsyncMock) as measure,
              patch.object(bluetooth, "set_connected", side_effect=[1, 2, None]) as install):
            startup = bluetooth.ClockObservation(13., 87., .002, 100., 6, .004, "legacy")
            new_probe = (bluetooth.ClockObservation(14., new_offset, .002, 101., 6, .004, "legacy")
                         if new_offset is not None else None)

            def clock_read(device, peer, uuid):
                if measure.await_count == 1:
                    return startup
                self.assertEqual(len(checks), 5)
                return new_probe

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
                install.assert_called_with(name, True, clock_observation=new_probe,
                                           keep_timing=new_probe is None, refit=True)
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

    async def test_pi_clock_is_sent_before_telemetry_subscription(self):
        name = "climbtrics-imu-1"
        probe = bluetooth.ClockObservation(13., 87., .002, 100., 6, .004, "extended")
        client = Mock()
        client.services.get_characteristic.return_value = object()
        client.write_gatt_char = AsyncMock()
        connection = AsyncMock()
        connection.__aenter__.return_value = client
        with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
              patch.object(bluetooth, "measure_clock", new_callable=AsyncMock, return_value=probe)):
            async def subscribe(uuid, callback):
                client.write_gatt_char.assert_awaited_once_with(
                    bluetooth.CLOCK_TIMESYNC_UUID,
                    bluetooth.CLOCK_TIMESYNC_WRITE.pack(13_000_000, 100_000_000, 0),
                    response=True,
                )
                connect.call_args.kwargs["disconnected_callback"](client)

            client.start_notify = AsyncMock(side_effect=subscribe)
            await bluetooth.receive_device(name, Mock(), asyncio.Queue())
            client.start_notify.assert_awaited_once()

    async def test_clmb_firmware_streams_over_notifications_by_default(self):
        # Indications cap throughput and self-disconnect with many wearables.
        client = Mock()
        client.services.get_characteristic.side_effect = lambda uuid: (
            object() if uuid in (bluetooth.CLOCK_UUID, bluetooth.LIVE_UUID,
                                 bluetooth.SEMG_UUID) else None
        )
        connection = AsyncMock()
        connection.__aenter__.return_value = client
        for prefer_confirmed, expected in ((False, bluetooth.SEMG_UUID),
                                           (True, bluetooth.LIVE_UUID)):
            with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
                  patch.object(bluetooth, "PREFER_CONFIRMED_STREAM", prefer_confirmed),
                  patch.object(bluetooth, "measure_clock", AsyncMock(return_value=None))):
                async def subscribe(uuid, callback):
                    connect.call_args.kwargs["disconnected_callback"](client)

                client.start_notify = AsyncMock(side_effect=subscribe)
                await asyncio.wait_for(
                    bluetooth.receive_device("climbtrics-imu-1", Mock(), asyncio.Queue()), 1)
                self.assertEqual(client.start_notify.await_args.args[0], expected)

    async def test_silent_link_does_not_trigger_clock_resync(self):
        # A fading link delivers nothing; pausing notifications would issue GATT
        # writes the wearable cannot answer and tear the link down.
        client = Mock()
        client.services.get_characteristic.side_effect = lambda uuid: (
            object() if uuid in (bluetooth.CLOCK_UUID, bluetooth.SEMG_UUID) else None)
        client.start_notify = AsyncMock()
        client.stop_notify = AsyncMock()
        connection = AsyncMock()
        connection.__aenter__.return_value = client
        with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
              patch.object(bluetooth, "CLOCK_RESYNC_CHECK_S", .03),
              patch.object(bluetooth, "CLOCK_RESYNC_DELAY_S", .02),
              patch.object(bluetooth, "latest_imu_age", return_value=5.0),
              patch.object(bluetooth, "measure_clock", AsyncMock(return_value=None))):
            task = asyncio.create_task(
                bluetooth.receive_device("climbtrics-imu-1", Mock(), asyncio.Queue()))
            await asyncio.sleep(.2)
            connect.call_args.kwargs["disconnected_callback"](client)
            await asyncio.wait_for(task, 1)
        client.stop_notify.assert_not_awaited()

    async def test_periodic_refresh_does_not_pause_notifications(self):
        name = "climbtrics-imu-1"
        probe = bluetooth.ClockObservation(80., 87., .002, 167., 6, .004, "extended")
        fit = sensors.update_clock_fit(None, probe)
        client = Mock()
        client.services.get_characteristic.return_value = object()
        client.start_notify = AsyncMock()
        client.stop_notify = AsyncMock()
        connection = AsyncMock()
        connection.__aenter__.return_value = client
        with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
              patch.object(bluetooth, "CLOCK_RESYNC_CHECK_S", .001),
              patch.object(bluetooth, "CLOCK_REFRESH_S", .001),
              patch.object(bluetooth, "latest_imu_age", return_value=.03),
              patch.object(bluetooth, "measure_clock", new_callable=AsyncMock,
                           side_effect=[None, probe]),
              patch.object(bluetooth, "set_connected", return_value=7),
              patch.object(bluetooth, "refresh_clock", return_value=fit) as refresh):
            async def write(uuid, payload, *, response):
                self.assertEqual(uuid, bluetooth.CLOCK_TIMESYNC_UUID)
                self.assertTrue(response)
                self.assertEqual(bluetooth.CLOCK_TIMESYNC_WRITE.unpack(payload),
                                 (80_000_000, 167_000_000, 0))
                connect.call_args.kwargs["disconnected_callback"](client)

            client.write_gatt_char = AsyncMock(side_effect=write)
            await asyncio.wait_for(bluetooth.receive_device(name, Mock(), asyncio.Queue()), 1)
            refresh.assert_called_once_with(name, 7, probe)
            client.write_gatt_char.assert_awaited_once()
            client.start_notify.assert_awaited_once()
            client.stop_notify.assert_not_awaited()

    async def test_relay_routes_children_and_handles_child_reconnect(self):
        name = sensors.DEVICE_BY_LIMB["waist"]
        left = sensors.DEVICE_BY_LIMB["left_calf"]
        right = sensors.DEVICE_BY_LIMB["right_calf"]
        probe = bluetooth.ClockObservation(13., 87., .002, 100., 6, .004, "legacy")
        client = Mock()
        client.services.get_characteristic.side_effect = lambda uuid: (
            object() if uuid in (bluetooth.RELAY_UUID, bluetooth.CLOCK_UUID) else None
        )
        ready = asyncio.Event()
        queue = asyncio.Queue()
        connection = AsyncMock()
        connection.__aenter__.return_value = client

        def frame(source, epoch, timestamp):
            version, kind = (3, source << 4 | 2) if source else (1, 2)
            prefix = bluetooth.RELAY_EPOCH.pack(epoch) if source else b""
            payload = (prefix + bluetooth.BATCH_HEADER.pack(timestamp, 0, 1, 100)
                       + bluetooth.SAMPLE_FORMATS[2].pack(1, 0, 0, 0, 0, 0, 0))
            return bluetooth.FRAME_HEADER.pack(b"CLMB", version, kind, len(payload)) + payload

        async def subscribe(uuid, callback):
            self.assertEqual(uuid, bluetooth.RELAY_UUID)
            data = frame(0, 0, 13_000_000) + frame(3, 1, 13_010_000) + frame(4, 9, 13_020_000)
            for start in range(0, len(data), 20):
                callback(None, data[start:start + 20])
            ready.set()

        client.start_notify = AsyncMock(side_effect=subscribe)
        with (patch.object(bluetooth, "BleakClient", return_value=connection) as connect,
              patch.object(bluetooth, "measure_clock", AsyncMock(return_value=probe)),
              patch.object(bluetooth, "set_connected", side_effect=[1, 2, 3, 4, None, None, None]) as install):
            task = asyncio.create_task(bluetooth.receive_device(name, Mock(), queue))
            try:
                await asyncio.wait_for(ready.wait(), 1)
                callback = client.start_notify.await_args.args[1]
                callback(None, frame(3, 2, 13_030_000))
                callback(None, frame(4, 9, 13_040_000))
                expected = [(name, 1), (left, 2), (right, 3), (left, 4), (right, 3)]
                for index, (source, session) in enumerate(expected):
                    item = queue.get_nowait()
                    self.assertEqual((item[0], item[4]), (source, session))
                    self.assertEqual(item[1].timestamp_us, 13_000_000 + index * 10_000)
                self.assertTrue(queue.empty())
                self.assertEqual([call.kwargs["clock_observation"] for call in install.call_args_list],
                                 [probe] * 4)
            finally:
                connect.call_args.kwargs["disconnected_callback"](client)
                await asyncio.wait_for(task, 1)
            self.assertEqual({call.args for call in install.call_args_list[-3:]},
                             {(name, False), (left, False), (right, False)})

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
        arm = sensors.DEVICE_BY_LIMB["left_forearm"]
        relay = sensors.DEVICE_BY_LIMB["waist"]
        stop = asyncio.Event()
        scans, connections = [], []
        now = 0.
        real_sleep = asyncio.sleep

        async def sleep(seconds):
            nonlocal now
            now += seconds
            await real_sleep(0)

        async def find_device(matches_pending, *, timeout, bluez):
            scans.append(now)
            names = (arm, relay) if len(scans) == 3 else (arm,)
            for name in names:
                device = Mock(address=name)
                if matches_pending(device, Mock(local_name=name)):
                    return device
            await sleep(timeout)
            return None

        async def receive(name, device, queue, ready, activity=None):
            connections.append(name)
            ready.set()
            if name == relay:
                stop.set()
            await asyncio.Event().wait()

        with (patch.object(bluetooth, "time") as clock,
              patch.object(bluetooth.asyncio, "sleep", sleep),
              patch.object(bluetooth.BleakScanner, "find_device_by_filter", find_device),
              patch.object(bluetooth, "receive_device", receive)):
            clock.monotonic.side_effect = lambda: now
            await asyncio.wait_for(bluetooth.run_ble(stop), 2)
        self.assertEqual(connections, [arm, relay])
        self.assertEqual(len(scans), 3)
        self.assertLess(scans[1] - scans[0], bluetooth.SCAN_TIMEOUT_S)
        self.assertGreaterEqual(scans[2] - scans[1],
                                bluetooth.SCAN_TIMEOUT_S + bluetooth.MISSING_DEVICE_RESCAN_S)

    async def test_stuck_session_is_restarted_and_found_by_address(self):
        # The link dies while a BlueZ call never returns: the session goes
        # silent without ending. On the rescan the name (scan response) is
        # missed at range, so the wearable must be matched by address.
        arm = "climbtrics-imu-1"
        stop = asyncio.Event()
        connections, cancelled = [], []
        now = 0.
        real_sleep = asyncio.sleep

        async def sleep(seconds):
            nonlocal now
            now += seconds
            await real_sleep(0)

        async def find_device(matches_pending, *, timeout, bluez):
            device = Mock(address="AA:BB")
            local_name = arm if not connections else None
            device.name = None
            if matches_pending(device, Mock(local_name=local_name)):
                return device
            await sleep(timeout)
            return None

        async def receive(name, device, queue, ready, activity=None):
            connections.append(name)
            activity[name] = now
            ready.set()
            if len(connections) == 2:
                stop.set()
            try:
                await asyncio.Event().wait()  # stuck: no data, never returns
            except asyncio.CancelledError:
                cancelled.append(now)
                raise

        with (patch.object(bluetooth, "time") as clock,
              patch.object(bluetooth.asyncio, "sleep", sleep),
              patch.object(bluetooth.BleakScanner, "find_device_by_filter", find_device),
              patch.object(bluetooth, "receive_device", receive)):
            clock.monotonic.side_effect = lambda: now
            await asyncio.wait_for(bluetooth.run_ble(stop, {arm: None}), 2)
        self.assertEqual(connections, [arm, arm])
        self.assertGreater(cancelled[0], bluetooth.SESSION_SILENT_S)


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
            (sensors.clock_fits, None),
        ):
            self.enterContext(patch.dict(mapping, {self.name: value}))

    def send(self, index, device_us, arrival, session):
        sample = (1., 0., 0., 0., 0., 0., 9.8)
        batch = bluetooth.Batch(2, device_us, index, 100, [sample] * 5)
        sensors.on_batch(self.name, batch, arrival, 0., session)

    def test_pi_timestamps_survive_refits_and_batches_restart_on_reconnect(self):
        probe = bluetooth.ClockObservation(150., 90., .002, 240., 6, .004, "extended")
        session = sensors.set_connected(self.name, True, clock_observation=probe)
        self.send(20, 150_000_000, 240.06, session)

        def send_pi_batch(index, host_us, current_session):
            sample = bluetooth.SAMPLE_FORMATS[2].pack(1, 0, 0, 0, 0, 0, 0)
            payload = bluetooth.BATCH_HEADER.pack(host_us, index, 1, 100) + sample
            frame = bluetooth.FRAME_HEADER.pack(b"CLMB", 2, 2, len(payload)) + payload
            batch, = bluetooth.FrameDecoder().feed(frame)
            self.assertTrue(batch.pi_timestamp)
            sensors.on_batch(self.name, batch, host_us / 1e6 + .05, 0., current_session)

        send_pi_batch(21, 240_050_000, session)
        self.assertEqual(len(sensors.imu_history[self.name]), 1)
        later_probe = bluetooth.ClockObservation(210., 90.002, .002, 300.002, 6, .004, "extended")
        sensors.refresh_clock(self.name, session, later_probe)
        _, timing = sensors.get_imu_frame_data(240.1, 240.05, .2, .1, (self.limb,))
        self.assertTrue(timing[self.limb]["pi_timestamp"])
        self.assertTrue(timing[self.limb]["nearest"]["clock_ready"])
        self.assertEqual(timing[self.limb]["nearest"]["host_aligned_time"], 240.05)
        self.assertEqual(timing[self.limb]["nearest"]["sample_monotonic_est"], 240.05)
        session = sensors.set_connected(self.name, True, clock_observation=later_probe)
        send_pi_batch(0, 300_050_000, session)
        self.assertEqual(sensors.imu_history[self.name][-1]["host_aligned_time"], 300.05)

    def test_periodic_drift_fit_retimes_buffers_and_resets_on_reconnect(self):
        def observation(device_s):
            offset = 90 + device_s * 50e-6
            return bluetooth.ClockObservation(device_s, offset, .002, device_s + offset,
                                              6, .004, "extended")

        session = sensors.set_connected(self.name, True, clock_observation=observation(10.))
        for stamp in (70., 130.):
            sensors.refresh_clock(self.name, session, observation(stamp))
        self.send(0, 190_000_000, 280.08, session)
        self.assertEqual(sensors.clock_fits[self.name].rate_error, 0.)
        sensors.refresh_clock(self.name, session, observation(190.))
        fit = sensors.clock_fits[self.name]
        self.assertAlmostEqual(fit.rate_error * 1e6, 50.)
        sample = sensors.imu_history[self.name][0]
        self.assertAlmostEqual(sample["host_aligned_time"], 280.0095)
        self.send(1, 191_000_000, 281.08, session)
        sample = sensors.imu_history[self.name][-5]
        self.assertAlmostEqual(sample["host_aligned_time"], 281.00955)
        new_session = sensors.set_connected(self.name, True, clock_observation=observation(3.))
        self.assertNotEqual(new_session, session)
        sensors.refresh_clock(self.name, session, observation(250.))
        self.assertEqual(sensors.clock_fits[self.name].observations, (observation(3.),))
        self.assertEqual(sensors.clock_fits[self.name].rate_error, 0.)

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
