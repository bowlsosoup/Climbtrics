"""Headless dashboard, recording metadata, sensor alignment, and HTTP tests."""

import csv
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from types import SimpleNamespace

import numpy as np

from dashboard import Dashboard, handler_for
from dashboard_data import Recording, rms_series, euler_angles
from dashboard_review import build_report
from pose_layout import BODY_INDICES
from pose_motion import JumpCheck
from wireframe_csv import WireframeCSV
from wearable_layout import IMU_PLACEMENTS, LEGACY_IMU_PLACEMENTS
from wireframe_validation import PoseFrame


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.recordings, self.wearables = self.root / 'recordings', self.root / 'wearables'
        self.recordings.mkdir(); self.wearables.mkdir()
        self.path = self.recordings / 'wireframe_test.csv'
        self.addCleanup(self.temp.cleanup)

    def fixture(self, emg=True, arm=True, imu_devices=IMU_PLACEMENTS):
        writer = WireframeCSV(output_path=self.path, imu_devices=imu_devices)
        points = np.zeros((33, 2)); points[list(BODY_INDICES)] = [100, 120]
        for n in range(20):
            stamp = 100 + n * .02
            packet = dict(host_aligned_time=stamp, device_timestamp_us=round(stamp * 1e6),
                          received_monotonic=stamp, pi_timestamp=True, batch_index=n,
                          sample_index=0, rate_hz=50, clock_jitter_s=.001,
                          clock_ready=True, accel=(1., 2., 3.), quaternion=(1., 0., 0., 0.))
            check = JumpCheck('moving', 'long', 60, 60, False, False,
                              prediction_limit=36, prediction_distance=40,
                              prediction_rejected=True, rejection_reason='test reason',
                              segment_checks=({'segment':'left_forearm','stage':'camera',
                                               'length_px':40.,'expected_px':20.,'limit_px':30.,
                                               'multiplier':1.5,'exceeded':True},))
            labels = tuple('bad' if i == 15 else 'good' for i in range(33))
            frame = PoseFrame(n + 1, 1, stamp, 'good', points.copy(), labels)
            samples = {'left_forearm' if arm else 'waist': [packet]}
            writer.write(frame, 60, points, points, None, pose_time=stamp, imu_samples=samples,
                         jump_checks={15: check}, image_size=(800, 600),
                         emg_rms={'left_forearm': 10 + n} if emg else None,
                         emg_scales={'left_forearm': 100} if emg else None,
                         fused_points=points + [3, 4],
                         fusion_metadata={15: {'source': 'imu', 'decision': 'applied stable IMU override'}},
                         landmarks=[SimpleNamespace(visibility=.25, presence=.9) for _ in range(33)])
        writer.close()

    def test_new_and_legacy_imu_columns_keep_their_body_placement(self):
        self.fixture()
        with self.path.open(newline="") as file:
            row = next(csv.DictReader(file))
        self.assertTrue(row["imu1_samples_json"])
        self.assertEqual(row["imu4_samples_json"], "")
        new_acceleration = Recording(self.path).metadata()["sensors"]["left_forearm"]["acceleration"]
        self.assertTrue(new_acceleration)

        self.path.unlink()
        previous_placements = {**IMU_PLACEMENTS, 1: "right_calf", 4: "left_forearm"}
        self.fixture(imu_devices=previous_placements)
        previous = Recording(self.path).metadata()["sensors"]
        self.assertEqual(previous["left_forearm"]["acceleration"], new_acceleration)
        self.assertEqual(previous["right_calf"]["acceleration"], [])

        self.path.unlink()
        self.fixture(imu_devices=LEGACY_IMU_PLACEMENTS)
        with self.path.open(newline="") as file:
            reader = csv.DictReader(file)
            columns = [name for name in reader.fieldnames if name != "imu_placements_json"]
            rows = list(reader)
        self.assertTrue(rows[0]["imu1_samples_json"])
        with self.path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        legacy = Recording(self.path).metadata()["sensors"]
        self.assertEqual(legacy["left_forearm"]["acceleration"], new_acceleration)
        self.assertEqual(legacy["right_calf"]["acceleration"], [])

    def wearable(self, filename='wearable.csv', shifted=False):
        path = self.wearables / filename
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['placement','sensor','timestamp_s',
                                    'timestamp_us','batch_index','sample_index','emg'])
            writer.writeheader()
            for n in range(20):
                stamp = (1000 if shifted else 100) + n * .02
                writer.writerow(dict(placement='left_forearm', sensor='IMU', timestamp_s=stamp,
                                     timestamp_us=round(stamp * 1e6), batch_index=n, sample_index=0))
                writer.writerow(dict(placement='left_forearm', sensor='SEMG', timestamp_s=stamp,
                                     timestamp_us=round(stamp * 1e6), batch_index=n,
                                     sample_index=0, emg=100 + (10 if n % 2 else -10)))
        return path

    def test_exact_rms_scale_dimensions_and_diagnostics_roundtrip(self):
        self.fixture()
        recording = Recording(self.path)
        data = recording.chunk(0, 1)[0]
        self.assertEqual(recording.metadata()['width'], 800)
        self.assertEqual(recording.metadata()['height'], 600)
        self.assertEqual(data['emg']['left_forearm'], {'rms': 10., 'scale': 100.})
        self.assertEqual(data['joints']['left_wrist']['check']['rejection_reason'], 'test reason')
        self.assertTrue(data['joints']['left_wrist']['rejected'])
        self.assertEqual(len(recording.metadata()['sensors']['left_forearm']['acceleration']), 20)
        self.assertIsNone(data['emg']['right_forearm']['rms'])
        with self.path.open() as f:
            rows = list(csv.reader(f))
        self.assertTrue(all(len(row) == len(rows[0]) for row in rows))
        json.dumps(recording.metadata(), allow_nan=False)
        json.dumps(recording.chunk(0, 20), allow_nan=False)

    def test_all_five_imu_channels_are_available(self):
        self.fixture(arm=False)
        recording = Recording(self.path)
        self.assertEqual(len(recording.accel['waist']), 20)
        self.assertFalse(recording.accel['left_forearm'])

    def test_legacy_data_without_emg_stays_missing(self):
        self.fixture(emg=False)
        recording = Recording(self.path)
        self.assertIsNone(recording.chunk(0, 1)[0]['emg']['left_forearm']['rms'])
        self.assertTrue(any('no EMG RMS' in text for text in recording.warnings))

    def test_matched_wearable_uses_sensor_clock_anchors_and_centered_rms(self):
        self.fixture(emg=False)
        recording = Recording(self.path, self.wearable())
        self.assertEqual(len(recording.raw_emg['left_forearm']), 20)
        self.assertAlmostEqual(recording.rms['left_forearm'][1][1], 10.)
        self.assertIsNotNone(recording.chunk(10, 1)[0]['emg']['left_forearm']['rms'])
        # An unrelated wearable log must not be aligned just because selected.
        unrelated = Recording(self.path, self.wearable('other.csv', shifted=True))
        self.assertFalse(unrelated.rms['left_forearm'])
        self.assertTrue(any('no EMG samples' in text for text in unrelated.warnings))

    def test_recorded_rms_is_not_overwritten_by_paired_sensor_log(self):
        self.fixture()
        recording = Recording(self.path, self.wearable())
        self.assertEqual(recording.chunk(10, 1)[0]['emg']['left_forearm']['rms'], 20.)

    def test_rms_requires_five_samples_and_expires_old_window(self):
        self.assertFalse(rms_series([[i * .02, 100] for i in range(4)]))
        result = rms_series([[i * .02, 100] for i in range(5)] + [[2, 1000]])
        self.assertEqual(result, [[.08, 0.]])

    def test_report_does_not_turn_missing_data_into_strengths(self):
        self.fixture(emg=False)
        report = build_report(Recording(self.path))
        self.assertEqual(report['strengths'], [])
        self.assertEqual(report['improvements'], [])
        self.assertIn('Leg-driven movement', [item['category'] for item in report['unassessed']])

    def test_fused_points_visibility_and_decisions_roundtrip(self):
        self.fixture()
        frame = Recording(self.path).chunk(0, 1)[0]
        joint = frame['joints']['left_wrist']
        self.assertEqual(joint['fused_position'], [103., 124.])
        self.assertEqual(joint['visibility'], .25)
        self.assertEqual(joint['presence'], .9)
        self.assertEqual(joint['fusion']['decision'], 'applied stable IMU override')

    def test_euler_matches_visualizer_convention_and_roundtrips(self):
        self.fixture()
        series = Recording(self.path).metadata()['sensors']['left_forearm']['euler']
        self.assertTrue(series)
        self.assertEqual(series[0][1:], [0., 0., 0.])
        self.assertAlmostEqual(euler_angles([1., 0., 0., -1.])[2], 270.)
        self.assertAlmostEqual(euler_angles([2., 2., 0., 0.])[0], 90.)
        self.assertIsNone(euler_angles([0., 0., 0., 0.]))
        self.assertIsNone(euler_angles([float('nan'), 0., 0., 1.]))
        self.assertIsNone(euler_angles(None))

    def test_review_filters_calibration_and_lost_frames(self):
        self.fixture()
        recording = Recording(self.path)
        recording.frames[0].label = 'lost'
        original_time = recording.frames[1].elapsed
        recording.keep_tracking()
        self.assertEqual(len(recording.frames), 19)
        self.assertEqual(recording.frames[0].elapsed, original_time)
        self.assertEqual(len(recording.extra), 19)

    def test_review_keeps_playback_available_without_tracked_frames(self):
        self.fixture()
        recording = Recording(self.path)
        for frame in recording.frames:
            frame.label = "lost"
        timeline = recording.metadata()["timeline"]
        recording.keep_tracking()
        self.assertEqual(recording.metadata()["timeline"], timeline)
        self.assertIn("No tracked frames", recording.metadata()["review_notice"])

    def test_automatic_preparation_is_cached_and_does_not_reprocess(self):
        self.fixture()
        app = Dashboard(self.recordings, self.wearables)
        self.addCleanup(app.executor.shutdown)
        self.path.with_suffix('.active').touch()
        self.assertEqual(app.auto_status(self.path.name)['status'], 'recording')
        self.path.with_suffix('.active').unlink()
        os.utime(self.path, (time.time() - 60, time.time() - 60))
        with patch('dashboard.reprocess_recording') as tracker:
            job = app.auto_status(self.path.name)
            for _ in range(100):
                state = app.auto_status(self.path.name)
                if state['status'] in ('complete', 'error'): break
                time.sleep(.01)
            self.assertEqual(state['status'], 'complete')
            tracker.assert_not_called()
            self.assertEqual(app.auto_status(self.path.name)['session'], state['session'])

    def test_separate_video_and_csv_directories(self):
        self.fixture()
        videos = self.root / 'videos'; videos.mkdir()
        video = videos / 'climb_test.mp4'; video.write_bytes(b'video')
        app = Dashboard(self.recordings, self.wearables, videos)
        self.addCleanup(app.executor.shutdown)
        self.assertEqual(app.files(app.videos, '*.mp4'), {'climb_test.mp4': video})
        self.assertEqual(app.files(app.recordings, '*.mp4'), {})
        self.assertEqual(app.paths(self.path.name)[0], self.path)

    def test_selected_recording_queues_ahead_of_further_background_work(self):
        self.fixture()
        background = self.path.with_name("wireframe_background.csv")
        next_background = self.path.with_name("wireframe_next.csv")
        for path in (background, next_background):
            path.write_bytes(self.path.read_bytes())
        for path in (self.path, background, next_background):
            os.utime(path, (time.time() - 60, time.time() - 60))

        app = Dashboard(self.recordings, self.wearables)
        self.addCleanup(app.executor.shutdown)
        started, release = threading.Event(), threading.Event()

        def build(recording):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release report generation")
            return build_report(recording)

        with patch("dashboard.build_report", side_effect=build):
            try:
                app.auto_status(background.name, background=True)
                self.assertTrue(started.wait(2))
                queued = app.auto_status(self.path.name)
                self.assertEqual(queued["status"], "pending")
                self.assertEqual(app.auto_status(self.path.name)["id"], queued["id"])
                self.assertEqual(app.auto_status(next_background.name, background=True)["status"], "waiting")
            finally:
                release.set()
            app.executor.shutdown()
        self.assertEqual(app.auto_status(self.path.name)["status"], "complete")

    def test_video_disconnect_does_not_send_a_second_response(self):
        self.fixture()
        video = self.recordings / "sample.mp4"
        video.write_bytes(b"0123456789")
        app = Dashboard(self.recordings, self.wearables)
        self.addCleanup(app.executor.shutdown)
        handler_class = handler_for(app)
        for error in (BrokenPipeError, ConnectionResetError):
            with self.subTest(error=error):
                handler = handler_class.__new__(handler_class)
                handler.path = "/api/video?id=sample.mp4"
                handler.headers = {"Range": "bytes=2-5"}
                handler.send_response = Mock()
                handler.send_header = Mock()
                handler.end_headers = Mock()
                handler.wfile = Mock()
                handler.wfile.write.side_effect = error
                handler.json = Mock()
                handler.do_GET()
                handler.send_response.assert_called_once_with(206)
                handler.wfile.write.assert_called_once_with(b"2345")
                handler.json.assert_not_called()
                self.assertTrue(handler.close_connection)

    def test_http_endpoints_validation_and_reprocess_job(self):
        self.fixture()
        app = Dashboard(self.recordings, self.wearables)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(app))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        def get(path):
            with urlopen(base + path) as response:
                return json.load(response)
        try:
            self.assertEqual(get('/api/sessions')[0]['id'], self.path.name)
            self.assertIsNone(get('/api/review?id=wireframe_test.csv'))
            video = self.recordings / 'sample.mp4'; video.write_bytes(b'0123456789')
            self.assertEqual(get('/api/videos')[0]['id'], 'sample.mp4')
            with urlopen(Request(base + '/api/video?id=sample.mp4', headers={'Range':'bytes=2-5'})) as response:
                self.assertEqual(response.status, 206)
                self.assertEqual(response.headers['Content-Range'], 'bytes 2-5/10')
                self.assertEqual(response.read(), b'2345')
            self.assertEqual(get('/api/session?id=wireframe_test.csv')['frames'], 20)
            self.assertEqual(len(get('/api/frames?id=wireframe_test.csv&start=5&count=3')), 3)
            with urlopen(base + '/') as response:
                self.assertIn(b'Climbtrics', response.read())
            for url in ('/api/session?id=../secret.csv', '/api/frames?id=wireframe_test.csv&count=9999'):
                with self.assertRaises(HTTPError):
                    get(url)
            request = Request(base + '/api/reprocess', data=b'{"id":"wireframe_test.csv"}',
                              headers={'Origin':'http://other.example','Content-Type':'application/json'}, method='POST')
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 403)
            original = self.path.read_bytes()
            def reprocess(source, destination, width, height):
                destination.write_bytes(source.read_bytes())
            with patch('dashboard.reprocess_recording', side_effect=reprocess):
                request = Request(base + '/api/reprocess', data=json.dumps({'id':self.path.name,'width':640,'height':480}).encode(),
                                  headers={'Content-Type':'application/json'}, method='POST')
                with urlopen(request) as response:
                    job = json.load(response)
                for _ in range(100):
                    state = get('/api/job?id=' + job['id'])
                    if state['status'] not in ('pending','running'): break
                    time.sleep(.01)
                self.assertEqual(state['status'], 'complete')
                self.assertTrue((self.recordings / state['session']).exists())
                report = get('/api/review?id=' + state['session'])
                self.assertIn('unassessed', report)
                self.assertIsNone(report['video'])
                self.assertEqual(self.path.read_bytes(), original)
        finally:
            server.shutdown(); server.server_close(); thread.join(); app.executor.shutdown()


if __name__ == '__main__':
    unittest.main()
