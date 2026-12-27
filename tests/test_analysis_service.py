import threading
import unittest
from unittest.mock import patch

import numpy as np

from beam_profiler._camera_base import BaseCamera, FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.application_state import CameraSession
from beam_profiler.camera_operations import read_camera_configuration
from beam_profiler.measurements import Measurements
from tests.fake_camera import FakeBus, FakeCamera, device


def make_session():
    camera = FakeCamera()
    camera.bus = FakeBus('A')
    camera.open()
    camera.start_streaming()
    session = Measurements()
    session.select(CameraSession(1, device(), camera, read_camera_configuration(camera)))
    session.configure(average=True)
    return camera, session


class TestAnalysisLifecycle(unittest.TestCase):
    def test_configuration_change_during_frame_wait_leaves_new_frame_available(self):
        camera, session = make_session()
        read = camera.get_frame_snapshot

        def changed(*args, **kwargs):
            self.assertGreater(kwargs['timeout'], 0)
            self.assertFalse(kwargs['copy'])
            session.configure(threshold=25, adaptive=False)
            camera._publish_frame(np.full((8, 8), 15, np.float32), {})
            return read(*args, **kwargs)

        with patch.object(camera, 'get_frame_snapshot', side_effect=changed), \
                patch.object(session.analysis, 'analyzer') as analyze:
            self.assertFalse(session.analysis.process_next(timeout=.01))
            analyze.assert_not_called()
        self.assertIsNone(session.latest_analysis())
        self.assertTrue(session.analysis.process_next())
        self.assertEqual(session.latest_analysis().result.peak_fluence, 15)
        self.assertFalse(session.analysis.process_next())

    def test_disconnected_application_then_connected_frame(self):
        camera, session = make_session()
        # This lifecycle probe publishes a uniform field, not an isolated spot.
        session.configure(adaptive=False)
        active = session.active
        session.select(None)
        self.assertFalse(session.analysis.process_next())
        session.select(active)
        camera._publish_frame(np.ones((8, 8)), {'frame_num': 0})
        self.assertTrue(session.analysis.process_next())
        self.assertEqual(session.latest_analysis().result.peak_fluence, 1)
        self.assertFalse(session.analysis.process_next())
        self.assertEqual(session.latest_analysis().statistics.sample_count, 1)

    def test_old_work_cannot_publish_after_state_change(self):
        for change in ('disconnect', 'replace', 'threshold', 'reset'):
            with self.subTest(change=change):
                camera, session = make_session()
                entered, release = threading.Event(), threading.Event()
                original = session.analysis.analyzer

                def delayed(frame, settings):
                    entered.set()
                    self.assertTrue(release.wait(2))
                    return original(frame, settings)

                session.analysis.analyzer = delayed
                camera._publish_frame(np.ones((8, 8)), {'frame_num': 1})
                worker = threading.Thread(target=session.analysis.process_next)
                worker.start()
                self.assertTrue(entered.wait(2))
                if change == 'disconnect':
                    session.select(None)
                elif change == 'replace':
                    session.select(CameraSession(2, device('B'), BaseCamera(), session.active.config))
                elif change == 'threshold':
                    session.configure(threshold=4)
                else:
                    session.invalidate()
                release.set()
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertIsNone(session.latest_analysis())
                self.assertIsNone(session.statistics.snapshot())

    def test_frame_error_recovers_on_next_new_frame(self):
        camera, session = make_session()
        camera._publish_frame(np.ones((8, 8)), {'frame_num': 1})
        with patch.object(session.analysis, 'analyzer', side_effect=ValueError('bad frame')):
            with self.assertLogs('beam_profiler.analysis_service', level='ERROR') as log:
                self.assertFalse(session.analysis.process_next())
            self.assertIn('bad frame', log.output[0])
        self.assertEqual(session.error, 'bad frame')
        self.assertFalse(session.analysis.process_next())
        camera._publish_frame(np.ones((8, 8)), {'frame_num': 2})
        self.assertTrue(session.analysis.process_next())
        self.assertFalse(session.error)

    def test_start_is_idempotent_and_idle_worker_wakes_on_first_connection(self):
        camera, session = make_session()
        active = session.active
        session.select(None)
        try:
            session.analysis.start()
            worker = session.analysis._thread
            session.analysis.start()
            self.assertIs(session.analysis._thread, worker)
            self.assertTrue(worker.is_alive())
            published = threading.Event()
            original = session.publish

            def observe(*args):
                result = original(*args)
                if result:
                    published.set()
                return result

            with patch.object(session, 'publish', side_effect=observe):
                camera._publish_frame(np.ones((8, 8)), {'frame_num': 1})
                self.assertFalse(published.wait(0.02))
                session.select(active)
                self.assertTrue(published.wait(2))
            self.assertIsNotNone(session.latest_analysis())
        finally:
            session.analysis.stop()
        self.assertFalse(worker.is_alive())


class TestAnalysisGeometry(unittest.TestCase):
    def test_nonfinite_dark_samples_are_cleared_before_subtraction(self):
        frame = np.zeros((64, 64), dtype=np.float32)
        frame[30:35, 30:35] = 90
        dark = np.zeros_like(frame)
        dark[32, 30:35] = [5, np.inf, np.nan, -np.inf, 5]
        dark.flags.writeable = False
        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                result = analyze_snapshot(FrameSnapshot(frame, {}, 1, 1, 0),
                                          AnalysisSettings(background=dark, adaptive=adaptive))
                self.assertEqual(result.total_power, 25 * 90 - 10)
                self.assertAlmostEqual(result.centroid_x, 32)
                self.assertTrue(np.isnan(dark[32, 32]))

    def analyze(self, frame, width, **kwargs):
        snapshot = FrameSnapshot(frame, {'frame_num': 1}, 1, 1, 0)
        return analyze_snapshot(snapshot, AnalysisSettings(max_width=width, adaptive=False, **kwargs))

    def test_pixel_center_restoration(self):
        y, x = np.indices((1024, 1024))
        frame = (200 * np.exp(-((x - 520) ** 2 + (y - 480) ** 2) / 800)).astype(np.float32)
        for width in (1024, 512, 256):
            result = self.analyze(frame, width)
            self.assertAlmostEqual(result.centroid_x, 520, places=4)
            self.assertAlmostEqual(result.centroid_y, 480, places=4)

    def test_noninteger_axis_scales_and_gaussian_centers(self):
        y, x = np.indices((731, 2053))
        for center_x, center_y in ((1026, 365), (1123.25, 310.75)):
            frame = (200 * np.exp(-((x - center_x) ** 2 / 1800
                                    + (y - center_y) ** 2 / 800))).astype(np.float32)
            for width in (2048, 512, 256):
                with self.subTest(center=(center_x, center_y), width=width):
                    result = self.analyze(frame, width, gaussian=True)
                    self.assertAlmostEqual(result.centroid_x, center_x, delta=0.02)
                    self.assertAlmostEqual(result.centroid_y, center_y, delta=0.02)
                    self.assertGreater(result.gauss_r2, 0.99)
                    self.assertAlmostEqual(result.gauss_cx, center_x, delta=0.03)
                    self.assertAlmostEqual(result.gauss_cy, center_y, delta=0.03)

    def test_thin_roi_and_no_signal_sentinel(self):
        result = self.analyze(np.zeros((4, 5472), dtype=np.float32), 256)
        self.assertEqual(result.centroid_x, 2736)
        self.assertEqual(result.centroid_y, 0.5 * 5472 / 256)
        self.assertEqual(result.d4sigma_wx, 0)
        self.assertEqual(result.frame.shape, (4, 5472))

    def test_profiles_are_always_raw_at_live_centroid(self):
        y, x = np.indices((80, 120))
        frame = (30 + 200 * np.exp(-((x - 60) ** 2 + (y - 40) ** 2) / 50)).astype(np.float32)
        for width in (120, 60):
            result = self.analyze(frame, width, threshold=20,
                                  background=np.full(frame.shape, 30, dtype=np.float32))
            column, row = round(result.centroid_x), round(result.centroid_y)
            np.testing.assert_array_equal(result.col_profile_values, frame[row, :])
            np.testing.assert_array_equal(result.row_profile_values, frame[:, column])


if __name__ == '__main__':
    unittest.main()
