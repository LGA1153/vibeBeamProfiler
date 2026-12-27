from dataclasses import replace
import math
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from beam_profiler._camera_base import BaseCamera, FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.application_state import CameraSession
from beam_profiler.beam_analysis import analyze_frame
from beam_profiler.camera_operations import read_camera_configuration
from beam_profiler.measurements import Measurements
from tests.fake_camera import FakeBus, FakeCamera, device
from tests.test_beam_analysis import synthetic_gaussian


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
    def test_demo_threshold_accepts_finite_counts_above_full_scale(self):
        session = Measurements(demo=True)
        session.configure(threshold=70000.5)
        self.assertEqual(session.analysis_job()[2].threshold, 70000.5)
        self.assertTrue(session.analysis.process_next())
        self.assertEqual(session.latest_analysis().result.integration.status, 'empty')
        for invalid in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                session.configure(threshold=invalid)
            self.assertEqual(session.options.threshold, 70000.5)
        session.configure(threshold=-1)
        self.assertEqual(session.options.threshold, 0)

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

    def test_thin_roi_uses_the_actual_vertical_scale_for_fwhm_and_moments(self):
        frame = 200 * synthetic_gaussian(9, 4, 0, shape=(23, 2048))
        small = cv2.resize(frame, (512, 5), interpolation=cv2.INTER_AREA)
        local = analyze_frame(small, do_gaussian_fit=False)
        result = self.analyze(frame, 512)
        self.assertAlmostEqual(result.fwhm_x, local.fwhm_x * 4)
        self.assertAlmostEqual(result.fwhm_y, local.fwhm_y * 4.6)
        self.assertAlmostEqual(result.d4sigma_wx, local.d4sigma_wx * 4)
        self.assertAlmostEqual(result.d4sigma_wy, local.d4sigma_wy * 4.6)
        self.assertAlmostEqual(result.ellipticity, result.d4sigma_wy / result.d4sigma_wx)

    def test_tilted_ellipses_match_weighted_raw_coordinates_and_scaled_fit_axes(self):
        for angle in (37, -51):
            with self.subTest(angle=angle):
                frame = 200 * synthetic_gaussian(16, 6, angle, shape=(99, 321))
                small = cv2.resize(frame, (80, 24), interpolation=cv2.INTER_AREA)
                result = self.analyze(frame, 80, gaussian=True)
                sx, sy = 321 / 80, 99 / 24
                # Take independent moments at each analysis pixel's raw ROI center.
                y, x = np.indices(small.shape)
                samples = np.stack(((x.ravel() + .5) * sx - .5, (y.ravel() + .5) * sy - .5))
                covariance = np.cov(samples, aweights=small.ravel(), bias=True)
                eigenvalues, axes = np.linalg.eigh(covariance)
                np.testing.assert_allclose([result.d4sigma_wx, result.d4sigma_wy],
                                           4 * np.sqrt(eigenvalues[::-1]), rtol=1e-10)
                direction = [math.cos(result.d4sigma_theta), math.sin(result.d4sigma_theta)]
                self.assertAlmostEqual(abs(axes[:, 1] @ direction), 1, places=12)
                self.assertAlmostEqual(result.ellipticity, math.sqrt(eigenvalues[0] / eigenvalues[1]))

                # Singular values of the transformed fit map give the two radii.
                local = analyze_frame(small)
                self.assertGreater(result.gauss_r2, .99)
                c, s = math.cos(local.gauss_theta), math.sin(local.gauss_theta)
                transform = np.diag([sx, sy]) @ [[c, -s], [s, c]]
                axes, radii, _ = np.linalg.svd(transform @ np.diag([local.gauss_wx, local.gauss_wy]))
                np.testing.assert_allclose([result.gauss_wx, result.gauss_wy], radii, rtol=1e-10)
                direction = [math.cos(result.gauss_theta), math.sin(result.gauss_theta)]
                self.assertAlmostEqual(abs(axes[:, 0] @ direction), 1, places=12)
                self.assertEqual(result.gauss_r2, local.gauss_r2)

    def test_principal_axes_can_swap_or_collapse_when_restored(self):
        frame = np.ones((23, 2048), np.float32)
        local = analyze_frame(np.ones((5, 512)), do_gaussian_fit=False)
        for major, minor, angle, expected in (
                (8, 4, math.pi / 2, (36.8, 16, math.pi / 2)),
                (11, 10, 0, (46, 44, math.pi / 2)),
                (8, 8, .3, (36.8, 32, math.pi / 2)),
                (11.5 + 1e-9, 10, 0, (46 + 4e-9, 46, 0)),
                (11.5, 10, 0, (46, 46, None)),
                (2, 1e-11, 0, (8, 4.6e-11, 0)),
                (4, 0, math.pi / 4, (math.sqrt(8) * math.hypot(4, 4.6), 0, math.atan2(4.6, 4))),
                (0, 0, 0, (0, 0, None))):
            with self.subTest(major=major, minor=minor, angle=angle):
                measured = replace(local, d4sigma_wx=major, d4sigma_wy=minor, d4sigma_theta=angle,
                                   ellipticity=minor / major if major else 1,
                                   gauss_wx=major, gauss_wy=minor, gauss_theta=angle,
                                   gauss_r2=1 if minor else 0)
                with patch('beam_profiler.analysis_service.analyze_frame', return_value=measured):
                    result = self.analyze(frame, 512, gaussian=True)
                a, b, theta = expected
                self.assertAlmostEqual(result.ellipticity, b / a if a else 1, places=12)
                for metric in ('d4sigma', 'gauss') if minor else ('d4sigma',):
                    widths = getattr(result, metric + '_wx'), getattr(result, metric + '_wy')
                    np.testing.assert_allclose(widths, [a, b], rtol=1e-12)
                    self.assertGreaterEqual(*widths)
                    if theta is not None:
                        self.assertAlmostEqual(math.sin(getattr(result, metric + '_theta') - theta),
                                               0, places=12)

    def test_failed_fit_preserves_legacy_fallback_even_with_nonuniform_scaling(self):
        frame = 200 * synthetic_gaussian(16, 6, 33, shape=(99, 321))
        small = cv2.resize(frame, (80, 24), interpolation=cv2.INTER_AREA)
        with patch('beam_profiler.beam_analysis.curve_fit', side_effect=RuntimeError):
            local = analyze_frame(small)
            result = self.analyze(frame, 80, gaussian=True)
        self.assertEqual(result.gauss_r2, 0)
        self.assertGreater(local.gauss_wy, 0)
        for field in ('gauss_cx', 'gauss_cy', 'gauss_wx', 'gauss_wy'):
            self.assertEqual(getattr(result, field), getattr(local, field) * (321 / 80))
        self.assertEqual(result.gauss_theta, local.gauss_theta)

    def test_nonfinite_fit_is_never_used_to_rotate_axes(self):
        local = analyze_frame(np.ones((5, 512)), do_gaussian_fit=False)
        for field in ('gauss_theta', 'gauss_r2', 'gauss_wx'):
            with self.subTest(field=field):
                measured = replace(local, gauss_wx=8, gauss_wy=4, gauss_theta=.3, gauss_r2=.9)
                setattr(measured, field, math.inf)
                with patch('beam_profiler.analysis_service.analyze_frame', return_value=measured):
                    result = self.analyze(np.ones((23, 2048)), 512, gaussian=True)
                self.assertEqual(getattr(result, field), math.inf)
                self.assertEqual(result.gauss_wy, 16)

    def test_uniform_and_unscaled_measurements_preserve_angles_and_ellipticity(self):
        frame = 200 * synthetic_gaussian(16, 6, 33, shape=(96, 320))
        for scale in (1, 4):
            with self.subTest(scale=scale):
                width = 320 // scale
                small = cv2.resize(frame, (width, 96 // scale), interpolation=cv2.INTER_AREA)
                local = analyze_frame(small)
                result = self.analyze(frame, width, gaussian=True)
                for field in ('d4sigma_wx', 'd4sigma_wy', 'gauss_wx', 'gauss_wy', 'fwhm_x', 'fwhm_y'):
                    self.assertEqual(getattr(result, field), getattr(local, field) * scale)
                for field in ('d4sigma_theta', 'gauss_theta', 'ellipticity', 'gauss_r2'):
                    self.assertEqual(getattr(result, field), getattr(local, field))

    def test_no_signal_placeholders_keep_horizontal_scale_on_both_axes(self):
        for height, rows in ((23, 5), (13, 3), (3, 1)):
            for adaptive in (False, True):
                with self.subTest(height=height, adaptive=adaptive):
                    frame = np.full((height, 2048), 10, np.float32)
                    settings = AnalysisSettings(threshold=11, gaussian=True, adaptive=adaptive)
                    result = analyze_snapshot(FrameSnapshot(frame, {}, 1, 1, 0), settings)
                    self.assertEqual((result.centroid_x, result.centroid_y), (1024, rows * 2))
                    self.assertEqual((result.gauss_cx, result.gauss_cy), (1024, rows * 2))
                    self.assertEqual((result.fwhm_x, result.fwhm_y), (2044, (rows - 1) * 4))
                    self.assertEqual((result.d4sigma_wx, result.d4sigma_wy, result.ellipticity), (0, 0, 1))
                    radius = 4 if rows < 4 else 0
                    self.assertEqual((result.gauss_wx, result.gauss_wy, result.gauss_r2), (radius, radius, 0))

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
