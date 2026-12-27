"""Verify single-frame integration, rejection and recovery on the production path."""

import math
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.integration import moments
from beam_profiler.plots import render_plots
from beam_profiler.presentation import (
    Units, displayed_result, image_axis_angle_difference_degrees, integration_badge_content,
)
from tests.test_beam_analysis import synthetic_gaussian
from tests.web_fixture import WebTest


def analyze(frame, **kwargs):
    return analyze_snapshot(FrameSnapshot(frame, {}, 1, 1, 0), AnalysisSettings(**kwargs))


def spot(x=130.25, y=120.75, *, peak=200, angle=0, major=7.5, minor=5, size=(256, 256)):
    return (peak * synthetic_gaussian(major, minor, angle, shape=size, center=(x, y))).astype(np.float32)


class TestNativeIntegration(unittest.TestCase):
    def test_numpy_bit_depth_does_not_narrow_the_full_scale_or_change_saturation(self):
        frame = np.zeros((32, 48), np.uint16)
        frame[12, 19:23] = [254, 255, 4094, 4095]
        for depth in (12, np.uint8(12), np.int8(12), np.uint16(12)):
            for adaptive in (True, False):
                with self.subTest(dtype=type(depth), adaptive=adaptive), np.errstate(over='raise'):
                    result = analyze(frame, bit_depth=depth, adaptive=adaptive)
                    self.assertEqual(result.saturated_pixel_count, 1)

    def test_two_column_image_is_not_an_opencv_contour(self):
        data = np.array([[1, 3], [2, 4], [5, 1]], np.float32)
        m = moments(data, 23, 11)
        self.assertEqual((m.x, m.y, m.xx, m.yy, m.xy),
                         (23.5, 12.125, .25, .609375, -.1875))

    def test_original_pixels_and_projected_window_for_tilted_ellipse(self):
        frame = spot(1499.25, 401.75, angle=64, major=12, minor=3, size=(731, 2053))
        with patch('cv2.resize', side_effect=AssertionError('resized')), \
                patch('cv2.blur', side_effect=AssertionError('smoothed')):
            result = analyze(frame, max_width=128, gaussian=True)
        info = result.integration
        self.assertTrue(info.accepted)
        self.assertLessEqual(info.iterations, 6)
        self.assertIs(result.frame, frame)
        self.assertAlmostEqual(result.centroid_x, 1499.25, delta=.01)
        self.assertAlmostEqual(result.centroid_y, 401.75, delta=.01)
        self.assertAlmostEqual(result.d4sigma_wx, 48, delta=.1)
        self.assertAlmostEqual(result.d4sigma_wy, 12, delta=.02)
        self.assertLess(image_axis_angle_difference_degrees(
            result.d4sigma_theta, math.radians(64)), .05)
        self.assertGreater(info.box[3], info.box[2])
        self.assertAlmostEqual(result.gauss_cx, 1499.25, delta=.001)
        self.assertAlmostEqual(result.gauss_cy, 401.75, delta=.001)
        self.assertAlmostEqual(result.gauss_wx, 24, delta=.001)
        self.assertAlmostEqual(result.gauss_wy, 6, delta=.001)
        self.assertGreater(result.gauss_r2, .99999)
        self.assertEqual(result.centroid_x, analyze(frame, max_width=2048).centroid_x)

    def test_near_round_spots_use_the_same_sensor_axes_across_aspect_ratios(self):
        boxes = []
        for ratio in (.948, .949, .95, .951, .952):
            frame = spot(23.5, 23.5, major=5, minor=5 * ratio, angle=45, size=(48, 48))
            result = analyze(frame)
            self.assertTrue(result.integration.accepted)
            self.assertAlmostEqual(result.ellipticity, ratio, delta=.001)
            # A 39-pixel window cannot be centered exactly on a half pixel.
            yy, xx = np.mgrid[4:43, 4:43]
            weights = frame[4:43, 4:43].astype(float)
            self.assertAlmostEqual(result.centroid_x, np.average(xx, weights=weights), places=10)
            self.assertAlmostEqual(result.centroid_y, np.average(yy, weights=weights), places=10)
            self.assertAlmostEqual(result.centroid_x, 23.5, delta=.001)
            self.assertAlmostEqual(result.centroid_y, 23.5, delta=.001)
            boxes.append(result.integration.box)
        self.assertEqual(set(boxes), {(4, 4, 39, 39)})

    def test_new_frame_uses_no_position_or_width_from_previous_frames(self):
        first = spot(47.35, 41.3, major=5, minor=5)
        second = spot(175.25, 192.3, major=8, minor=8)
        expected = analyze(second)
        self.assertTrue(analyze(first).integration.accepted)
        self.assertFalse(analyze(first + 1.5).integration.accepted)
        result = analyze(second)
        self.assertTrue(result.integration.accepted)
        self.assertEqual(result.integration, expected.integration)
        self.assertAlmostEqual(result.centroid_x, 175.25, delta=.005)
        self.assertAlmostEqual(result.centroid_y, 192.3, delta=.005)
        self.assertAlmostEqual(result.d4sigma_wy, 32, delta=.04)

    def test_integration_weights_match_direct_sums_not_the_detection_mask(self):
        # The dim shoulder is below the 10% detection cutoff but exactly at Thr.
        frame = np.rint(spot(peak=1800) + 100)
        frame[116:119, 154:157] = 110
        frame[117, 157] = 109
        frame[0, 0] = 4095
        frame[240, 225] = 300
        frame[239, 225] = 91
        dark = np.full((256, 300), 100, np.float32)[:, 20:276]
        frame.setflags(write=False)
        dark.setflags(write=False)
        result = analyze(frame, background=dark, threshold=10, bit_depth=12)
        self.assertTrue(result.integration.accepted)
        x, y, w, h = result.integration.box
        self.assertLessEqual(x, 154)
        self.assertGreater(x + w, 157)
        residual = frame.astype(float) - dark
        weights = residual[y:y+h, x:x+w].copy()
        weights[weights < 10] = 0
        weights /= weights.sum()
        yy, xx = np.mgrid[y:y+h, x:x+w]
        cx, cy = (weights * xx).sum(), (weights * yy).sum()
        dx, dy = xx - cx, yy - cy
        cov = np.array([[(weights * dx**2).sum(), (weights * dx * dy).sum()],
                        [(weights * dx * dy).sum(), (weights * dy**2).sum()]])
        np.testing.assert_allclose([result.centroid_x, result.centroid_y], [cx, cy], rtol=1e-11)
        np.testing.assert_allclose([result.d4sigma_wx, result.d4sigma_wy],
                                   4 * np.sqrt(np.linalg.eigvalsh(cov)[::-1]), rtol=1e-11)
        self.assertEqual(result.peak_fluence, 4095)
        self.assertEqual(result.saturated_pixel_count, 1)
        self.assertEqual(result.clipped_edges, ('top', 'left'))
        self.assertEqual(result.total_power, np.maximum(residual, 0).sum())
        np.testing.assert_array_equal(result.col_profile_values, frame[round(cy), :])
        np.testing.assert_array_equal(result.row_profile_values, frame[:, round(cx)])
        analyze(frame, background=dark + 2)
        self.assertIs(result.frame, frame)
        self.assertEqual(result.frame[117, 157], 109)

    def test_fractional_threshold_keeps_only_pixels_at_or_above_it(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                frame = np.zeros((64, 64), dtype)
                frame[28:36, 28:36] = 200
                frame[31, 38] = 8.25
                frame[31, 39] = np.nextafter(dtype(8.25), dtype(0))
                result = analyze(frame, threshold=8.25)
                self.assertTrue(result.integration.accepted)
                x, y, w, h = result.integration.box
                self.assertGreater(x + w, 39)
                expected = (31.5 * 64 * 200 + 38 * 8.25) / (64 * 200 + 8.25)
                self.assertAlmostEqual(result.centroid_x, expected, places=11)

    def test_decimal_threshold_does_not_round_down_to_a_dimmer_float32_pixel(self):
        frame = np.zeros((64, 64), np.float32)
        frame[28:36, 28:36] = 200
        frame[31, 39] = frame[0, 39] = 16.3
        stored = float(frame[31, 39])
        self.assertLess(stored, 16.3)
        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                above = analyze(frame, threshold=16.3, adaptive=adaptive)
                self.assertTrue(above.integration.accepted)
                self.assertEqual(above.centroid_x, 31.5)
                self.assertEqual(above.clipped_edges, ())
                equal = analyze(frame, threshold=stored, adaptive=adaptive)
                self.assertEqual(equal.clipped_edges, ('top',))
                extra = stored if adaptive else 2 * stored
                expected = (64 * 200 * 31.5 + extra * 39) / (64 * 200 + extra)
                self.assertAlmostEqual(equal.centroid_x, expected, places=10)

    def test_subthreshold_float32_component_cannot_trigger_multiple_spots(self):
        frame = np.zeros((128, 128), np.float32)
        frame[56:72, 56:72] = 100
        frame[13:19, 13:19] = 16.3
        self.assertTrue(analyze(frame, threshold=16.3).integration.accepted)
        equal = analyze(frame, threshold=float(frame[13, 13]))
        self.assertEqual(equal.integration.status, 'multiple')

    def test_single_sample_above_half_height_still_has_two_crossings(self):
        frame = np.rint(spot(x=130, y=120, major=10, minor=.7))
        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                result = analyze(frame, adaptive=adaptive)
                self.assertTrue(result.integration.accepted)
                # Profile around the peak is 72, 200, 72 with a zero baseline.
                self.assertAlmostEqual(result.fwhm_y, 2 * (200 - 100) / (200 - 72))
                self.assertGreater(result.fwhm_x, 20)

    def test_hot_pixel_does_not_replace_the_beam(self):
        frame = spot(peak=30)
        frame[50, 54] = 65535
        result = analyze(frame.astype(np.uint16), bit_depth=16)
        self.assertTrue(result.integration.accepted)
        self.assertAlmostEqual(result.centroid_x, 130.25, delta=.1)
        self.assertEqual(result.saturated_pixel_count, 1)

    def test_ring_hole_is_not_a_second_spot_but_a_bright_core_is(self):
        y, x = np.ogrid[:256, :256]
        radius = np.hypot(x - 128, y - 128)
        ring = (180 * np.exp(-.5 * ((radius - 20) / 2)**2)).astype(np.float32)
        self.assertTrue(analyze(ring).integration.accepted)
        ring[125:132, 125:132] = 170
        self.assertEqual(analyze(ring).integration.status, 'multiple')

    def test_near_cutoff_fragments_need_a_real_gap_for_a_multiple_spot_warning(self):
        frame = np.zeros((160, 160), np.float32)
        frame[64:96, 64:96] = 200
        frame[78:82, 97:101] = 22
        frame[78:82, 96] = 11
        r = analyze(frame)
        self.assertTrue(r.integration.accepted)
        # The connecting pixels remain at their exact original weight.
        x = np.arange(160)
        self.assertAlmostEqual(r.centroid_x, (x * frame).sum() / frame.sum(), places=7)
        frame[78:82, 96] = 9
        self.assertEqual(analyze(frame).integration.status, 'multiple')

    def test_faint_bridge_to_a_distant_spot_does_not_hide_it(self):
        frame = spot() + spot(40, peak=120)
        frame[120, 40:130] += 12
        self.assertEqual(analyze(frame).integration.status, 'multiple')

    def test_fwhm_and_raw_profiles_round_half_pixels_in_camera_coordinates(self):
        frame = np.zeros((64, 64), np.float32)
        frame[25:37, 28:36] = 120
        frame[30] = 0
        frame[30, 30:34] = 240
        result = analyze(frame)
        self.assertTrue(result.integration.accepted)
        self.assertEqual(result.integration.box[1] % 2, 1)
        self.assertEqual(result.centroid_y, 30.5)
        np.testing.assert_array_equal(result.col_profile_values, frame[30])
        self.assertAlmostEqual(result.fwhm_x, 4)

    def test_integer_fixed_point_and_subpixel_convergence_are_distinct(self):
        flat = np.zeros((256, 256), np.float32)
        flat[78:178, 78:178] = 180
        fixed = analyze(flat).integration
        self.assertEqual((fixed.status, fixed.iterations), ('fixed', 1))
        stable = analyze(spot(major=25, minor=25)).integration
        self.assertEqual(stable.status, 'stable')
        self.assertGreaterEqual(stable.iterations, 2)
        self.assertLess(stable.center_change, .05)
        self.assertLess(stable.width_change, .005)

    def test_background_growth_hits_limit_and_can_recover_with_threshold(self):
        frame = spot() + 1.5
        result = analyze(frame, gaussian=True)
        info = result.integration
        self.assertFalse(info.accepted)
        self.assertEqual((info.status, info.iterations), ('limit', 6))
        self.assertGreater(info.width_change, .005)
        self.assertEqual(result.gauss_r2, 0)
        label, shade, tip = integration_badge_content(result)
        self.assertEqual((label, shade), ('Unstable · 6/6', 'warning'))
        self.assertIn('Thr', tip)
        self.assertIn(f'{info.width_change * 100:.2f}%', tip)
        self.assertTrue(analyze(frame, threshold=4).integration.accepted)

    def test_distinct_rejections_and_manual_whole_field(self):
        noise = np.random.default_rng(4).normal(40, .3, (256, 256))
        few = np.zeros((256, 256), np.float32)
        few[120:122, 120:124] = 42
        pair = spot() + spot(40, peak=120)
        for frame, state in [(np.full_like(few, 100), 'weak'), (np.rint(noise), 'weak'),
                             (few, 'small'), (pair, 'multiple'), (spot(8), 'bounds')]:
            with self.subTest(state=state):
                result = analyze(frame)
                self.assertEqual(result.integration.status, state)
                self.assertFalse(result.integration.accepted)
                self.assertEqual(integration_badge_content(result)[1], 'warning')
        self.assertTrue(analyze(pair, threshold=130).integration.accepted)
        whole = analyze(pair, adaptive=False)
        self.assertEqual(whole.integration.status, 'full')
        self.assertAlmostEqual(whole.centroid_x, (130.25 * 200 + 40 * 120) / 320, delta=.01)

    def test_no_signal_preserves_legacy_numbers_including_thin_roi(self):
        for shape, threshold in [((4, 5472), 0), ((80, 120), 101), ((731, 2053), 0)]:
            frame = np.full(shape, 100 if threshold else 0, np.float32)
            kwargs = dict(max_width=256, threshold=threshold, gaussian=True)
            adaptive = analyze(frame, **kwargs)
            legacy = analyze(frame, adaptive=False, **kwargs)
            self.assertEqual(adaptive.integration.status, 'empty')
            for field in ('centroid_x', 'centroid_y', 'gauss_cx', 'gauss_cy', 'gauss_wx',
                          'gauss_wy', 'd4sigma_wx', 'd4sigma_wy', 'fwhm_x', 'fwhm_y',
                          'ellipticity', 'peak_fluence', 'total_power'):
                with self.subTest(shape=shape, field=field):
                    self.assertAlmostEqual(getattr(adaptive, field), getattr(legacy, field))


class TestAdaptivePage(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.camera = await self.cameras.connect(self.a, start=True)
        self.browser = self.build_page()
        self.view = self.browser.view
        self.live = self.view.live
        self.view.settings.average.value = True
        self.beam = spot(32.25, 24.75, major=2.5, minor=1.6, size=(48, 64))

    def frame(self, data):
        self.camera.manager._publish_frame(data, {})
        self.assertTrue(self.stream.analysis.process_next())
        return self.stream.latest_analysis()

    async def test_window_toggle_uses_live_pixel_edges_without_resetting_measurements(self):
        toggle = self.view.settings.show_integration_window
        self.assertTrue(toggle.visible)
        self.assertFalse(toggle.value)
        self.view.state.width = 83  # Rounding gives different horizontal and vertical scales.
        self.frame(self.beam)
        current = self.frame(np.roll(self.beam, 6, axis=1))
        await self.tick(self.browser)
        original = self.live.image.content
        self.assertNotIn('<rect', original)
        toggle.value = True
        await self.tick(self.browser)
        root = ElementTree.fromstring(f'<svg>{self.live.image.content}</svg>')
        rect = root.find("g[@class='beam-marks']/rect")
        x, y, w, h = current.result.integration.box
        self.assertEqual([float(rect.get(k)) for k in ('x', 'y', 'width', 'height')],
                         [x * 83 / 64, y * 62 / 48, w * 83 / 64, h * 62 / 48])
        self.assertEqual(rect.get('fill'), 'none')
        self.assertTrue(rect.get('stroke-dasharray'))
        toggle.value = False
        await self.tick(self.browser)
        self.assertEqual(self.live.image.content, original)
        self.assertIs(self.stream.latest_analysis(), current)
        self.assertEqual(self.live.average.text, 'AVG 2/10')

    async def test_window_follows_attempts_mode_and_page_ownership(self):
        settings = self.view.settings
        settings.show_integration_window.value = True
        failed = self.frame(self.beam + 1.5)
        self.assertEqual(failed.result.integration.status, 'limit')
        await self.tick(self.browser)
        self.assertIn('<rect', self.live.image.content)
        self.assertNotIn('<ellipse', self.live.image.content)
        self.assertFalse(self.live.reference.enabled)
        self.frame(np.zeros_like(self.beam))
        await self.tick(self.browser)
        self.assertNotIn('<rect', self.live.image.content)
        settings.integration.value = 'full'
        self.assertFalse(settings.show_integration_window.visible)
        self.frame(self.beam)
        await self.tick(self.browser)
        self.assertNotIn('<rect', self.live.image.content)
        settings.integration.value = 'adaptive'
        self.assertTrue(settings.show_integration_window.visible)
        self.frame(self.beam)
        stale = self.view.on('markers')
        other = self.build_page()
        await self.click(other, 'Take over')
        await self.tick(other)
        self.assertTrue(other.view.settings.show_integration_window.value)
        self.assertIn('<rect', other.view.live.image.content)
        other.view.settings.show_integration_window.value = False
        stale()
        await self.tick(other)
        self.assertNotIn('<rect', other.view.live.image.content)

    async def test_invalid_frame_cannot_replace_reference_or_enter_average(self):
        self.assertTrue(self.stream.options.adaptive)
        self.assertFalse(self.view.settings.analysis_width.enabled)
        good = self.frame(self.beam)
        await self.tick(self.browser)
        await self.click(self.browser, 'Set Ref')
        reference = self.camera.image.reference
        self.assertIsNotNone(reference)
        bad = self.frame(self.beam + 1.5)
        self.assertIs(displayed_result(bad), bad.result)
        self.assertEqual(bad.statistics, good.statistics)
        await self.tick(self.browser)
        self.assertEqual(self.live.integration.text, 'Unstable · 6/6')
        self.assertEqual(self.live.skipped.text, 'Skipped 1/2')
        self.assertEqual(self.live.average.text, 'AVG 1/10')
        self.assertFalse(self.live.reference.enabled)
        self.assertEqual(self.live.values['centroid'].text, '—')
        self.assertEqual(self.live.values['peak'].text, f'{bad.result.peak_fluence:.0f}')
        self.assertEqual(self.live.alignment['dx'].text, '')
        self.assertNotIn('ΔXY', self.live.image.content)
        self.assertIn('magenta', self.live.image.content)
        await self.click(self.browser, 'Set Ref')
        self.assertIs(self.camera.image.reference, reference)
        profiles, _ = render_plots(bad.result, Units())
        self.assertEqual(profiles.count('<polyline'), 2)
        self.assertNotIn('class="centroid"', profiles)
        self.assertNotIn('class="fwhm"', profiles)
        recovered = self.frame(self.beam)
        await self.tick(self.browser)
        self.assertTrue(self.live.reference.enabled)
        self.assertEqual(recovered.statistics.sample_count, 2)
        self.assertEqual(self.live.skipped.text, 'Skipped 1/3')
        self.assertEqual(recovered.statistics.centroid_x, good.result.centroid_x)
        self.assertIn('ΔXY', self.live.image.content)
        self.assertFalse(self.cameras.notifications)
        self.assertFalse(self.stream.error)

    async def test_skipped_history_expires_and_mode_changes_reset_window(self):
        invalid = self.frame(np.zeros_like(self.beam))
        self.assertIsNone(invalid.statistics)
        for _ in range(30):
            self.frame(self.beam)
        await self.tick(self.browser)
        self.assertEqual(self.live.skipped.text, '')
        self.assertEqual(self.live.average.text, 'AVG 10/10')
        before = self.frame(self.beam + 1.5)
        self.view.settings.integration.value = 'full'
        self.assertTrue(self.view.settings.analysis_width.enabled)
        self.assertIsNone(self.stream.statistics.snapshot())
        self.assertFalse(self.stream.publish(before.configuration_token,
                                             before.frame_snapshot, before.result))
        whole = self.frame(self.beam + 1.5)
        self.assertEqual(whole.recent_windows, ())
        self.assertEqual(whole.statistics.sample_count, 1)
        await self.tick(self.browser)
        self.assertEqual(self.live.integration.text, 'Full ROI')
        stale = self.view.on('integration')
        other = self.build_page()
        await self.click(other, 'Take over')
        self.assertEqual(other.view.settings.integration.value, 'full')
        other.view.settings.integration.value = 'adaptive'
        self.assertIsNone(stale())
        self.assertTrue(self.stream.options.adaptive)
        self.assertIsNone(self.stream.latest_analysis())
