import threading
import unittest
from unittest.mock import patch

import numpy as np

from beam_profiler._camera_base import BaseCamera, FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.camera_session import get_camera_session


def make_session():
    camera = BaseCamera()
    camera._mark_stream_started()
    state = {'mgr': camera, 'demo': False, 'connection_state': 'connected',
             'dark_frame': None, 'average_enabled': True}
    return camera, get_camera_session(state)


class TestAnalysisLifecycle(unittest.TestCase):
    def test_disconnected_application_then_connected_frame(self):
        camera, session = make_session()
        session.state['mgr'] = None
        self.assertFalse(session.analysis.process_next())
        session.state['mgr'] = camera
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
                    session.state['mgr'] = None
                elif change == 'replace':
                    session.state['mgr'] = BaseCamera()
                elif change == 'threshold':
                    session.state['threshold'] = 4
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
            with patch('beam_profiler.analysis_service.traceback.print_exc'):
                self.assertFalse(session.analysis.process_next())
        self.assertEqual(session.state['_analysis_error'], 'bad frame')
        self.assertFalse(session.analysis.process_next())
        camera._publish_frame(np.ones((8, 8)), {'frame_num': 2})
        self.assertTrue(session.analysis.process_next())
        self.assertIsNone(session.state['_analysis_error'])

    def test_repeated_page_builds_reuse_worker_and_can_analyze(self):
        from live_profiler_web import build_app
        state = {'mgr': None, 'demo': False, 'camera_index': -1}
        session = get_camera_session(state)
        try:
            build_app(shared=state)
            worker = session.analysis._thread
            build_app(shared=state)
            build_app(shared=state)
            self.assertIs(session.analysis._thread, worker)
            self.assertTrue(worker.is_alive())
            camera = BaseCamera()
            state.update(mgr=camera, connection_state='connected', _initialized=True)
            published = threading.Event()
            original = session.publish

            def observe(*args):
                result = original(*args)
                if result:
                    published.set()
                return result

            with patch.object(session, 'publish', side_effect=observe):
                camera._publish_frame(np.ones((8, 8)), {'frame_num': 1})
                self.assertTrue(published.wait(2))
            self.assertIsNotNone(session.latest_analysis())
        finally:
            session.analysis.stop()
        self.assertFalse(worker.is_alive())


class TestAnalysisGeometry(unittest.TestCase):
    def analyze(self, frame, width, **kwargs):
        snapshot = FrameSnapshot(frame, {'frame_num': 1}, 1, 1, 0)
        return analyze_snapshot(snapshot, AnalysisSettings(max_width=width, **kwargs))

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
