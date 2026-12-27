"""Verify the raw bins and the actual SVG geometry sent to the browser."""

from dataclasses import replace
import re
import unittest
from xml.etree import ElementTree

import numpy as np

from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.plots import histogram, render_plots
from beam_profiler.presentation import Units


def analyze(pixels):
    snapshot = FrameSnapshot(pixels, {}, 1, 1, 0.0)
    return analyze_snapshot(snapshot, AnalysisSettings(max_width=4, adaptive=False))


def panels(result, units=Units()):
    return tuple(ElementTree.fromstring(svg) for svg in render_plots(result, units))


def marker_positions(axis, name):
    return [float(path.get('d').split()[0][1:])
            for path in axis.findall(f'{{*}}path[@class="{name}"]')]


class TestRawPlots(unittest.TestCase):
    def test_nonfinite_pixels_cannot_invalidate_peak_saturation_or_svg(self):
        for adaptive in (True, False):
            for invalid in (np.nan, np.inf, -np.inf):
                with self.subTest(adaptive=adaptive, invalid=invalid):
                    pixels = np.zeros((32, 32), dtype=np.float32)
                    pixels[14:19, 14:19] = 120
                    pixels[16, 16] = invalid
                    pixels[16, 15] = pixels[16, 17] = 255
                    pixels.flags.writeable = False
                    result = analyze_snapshot(FrameSnapshot(pixels, {}, 1, 1, 0.0),
                                              AnalysisSettings(adaptive=adaptive))
                    self.assertEqual(result.peak_fluence, 255)
                    self.assertEqual(result.saturated_pixel_count, 2)
                    self.assertEqual(result.total_power, 22 * 120 + 2 * 255)
                    self.assertIs(result.frame, pixels)
                    self.assertFalse(np.isfinite(pixels[16, 16]))
                    for svg in render_plots(result, Units()):
                        ElementTree.fromstring(svg)
                        self.assertNotRegex(svg.lower(), r'\b(?:nan|inf)\b')

    def test_invalid_only_inputs_do_not_break_raw_plot_axes(self):
        for invalid in (np.nan, np.inf, -np.inf, -1.0):
            with self.subTest(invalid=invalid):
                pixels = np.full((6, 8), invalid, dtype=np.float32)
                counts, edges = histogram(pixels)
                self.assertEqual(counts.sum(), 0)
                self.assertGreater(edges[-1], 0)
                self.assertTrue(np.isfinite(counts).all())
                profiles, chart = panels(analyze(pixels))
                self.assertEqual(marker_positions(chart, 'peak'), [44.0])
                for polyline in profiles.findall('{*}g/{*}polyline'):
                    coordinates = np.array([p.split(',') for p in polyline.get('points').split()], float)
                    self.assertTrue(np.isfinite(coordinates).all())

    def test_black_frame_fast_path_excludes_nonfinite_pixels(self):
        for invalid in (np.inf, -np.inf, np.nan):
            with self.subTest(invalid=invalid):
                frame = np.zeros((10, 10), np.float32)
                frame[0, 0] = invalid
                counts, _ = histogram(frame, peak=0)
                self.assertEqual(counts[0], 99)
                self.assertEqual(counts.sum(), 99)

    def check_bins(self, pixels, limit):
        expected, edges = np.histogram(pixels, bins=64, range=(0, limit))
        counts, actual_edges = histogram(pixels)
        np.testing.assert_array_equal(counts, expected)
        np.testing.assert_array_equal(actual_edges, edges)
        self.assertEqual(counts.dtype, np.int64)

    def test_black_frame_replaces_previous_counts_and_peak(self):
        for peak in (150, 0, 4095):
            frame = np.full((8, 8), peak, dtype=np.float32)
            counts, edges = histogram(frame)
            self.assertEqual(len(counts), 64)
            self.assertEqual(counts.sum(), frame.size)
            self.assertEqual(counts[0], frame.size if peak == 0 else 0)
            self.assertGreater(edges[-1], peak)
            _, chart = panels(analyze(frame))
            box = chart.find('{*}rect')
            left, width = float(box.get('x')), float(box.get('width'))
            x, = marker_positions(chart, 'peak')
            self.assertAlmostEqual(x, left + width * peak / float(edges[-1]), places=3)
            path = chart.find('{*}path[@fill]').get('d')
            bars = [float(y) for y in re.findall(r'V([\d.]+)h', path)]
            self.assertEqual(len(bars), 64)
            self.assertEqual(np.argmin(bars), counts.argmax())
            self.assertGreater(min(bars), float(box.get('y')))

    def test_log_histogram_shows_singletons_and_equal_height_increments_per_decade(self):
        pixels = np.repeat([0, 2, 4, 6], [1, 10, 100, 1000]).astype(np.float32)
        _, chart = panels(analyze(pixels.reshape(1, -1)))
        path = chart.find('{*}path[@fill]').get('d')
        bars = np.array([float(y) for y in re.findall(r'V([\d.]+)h', path)])
        nonempty = bars[bars < bars.max()]
        self.assertEqual(nonempty.size, 4)
        np.testing.assert_allclose(np.diff(nonempty), nonempty[1] - nonempty[0], atol=.002)

    def test_histogram_preserves_bins_after_roi_and_depth_changes(self):
        for count in (256, 4096, 65536, 64):
            pixels = np.arange(count, dtype=np.float32).reshape(8, -1)
            self.check_bins(pixels, int(np.ceil((count - 1) / 10.0)) * 10)

    def test_exact_and_adjacent_float32_edges_including_roundoff_prone_ranges(self):
        for peak, limit in ((0, 1), (9.25, 10), (10, 11), (160, 161), (849, 850),
                            (1369, 1370), (4095, 4100), (65535, 65540)):
            edges = np.linspace(0, limit, 65, dtype=np.float32)[1:-1]
            samples = np.stack((np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)))
            pixels = np.append(samples[samples < peak], np.float32(peak)).reshape(1, -1)
            with self.subTest(limit=limit):
                self.check_bins(pixels, limit)

    def test_large_single_bin_is_exact_above_float32_integer_precision(self):
        pixels = np.zeros((4097, 4097), dtype=np.float32)
        counts, _ = histogram(pixels, peak=0)
        self.assertEqual(counts[0], 4097**2)
        self.assertEqual(counts[1:].sum(), 0)
        pixels[::2, ::2] = 850
        self.check_bins(pixels, 851)

    def test_multiblock_raw_counts_preserve_fractional_data_and_original_pixels(self):
        rng = np.random.default_rng(31)
        for peak, limit in ((255, 260), (4095, 4100), (65535, 65540), (643.5, 650)):
            pixels = rng.uniform(0, peak, (1347, 1701)).astype(np.float32)
            edges = np.linspace(0, limit, 65, dtype=np.float32)[1:-1]
            edges = edges[edges <= peak]
            pixels[:3, :len(edges)] = np.stack(
                (np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)))
            pixels[-1, -1] = peak
            original = pixels.copy()
            pixels.flags.writeable = False
            with self.subTest(peak=peak):
                self.check_bins(pixels, limit)
                np.testing.assert_array_equal(pixels, original)

    def test_axis_cache_tracks_pitch_and_never_replays_intensities(self):
        result = analyze(np.arange(48, dtype=np.float32).reshape(6, 8))
        for pitch, sample in ((2.5, 1.25), (1.2, 2.5), (2.5, 3.75)):
            values = np.full(8, sample, dtype=np.float64)
            updated = replace(result, col_profile_values=values)
            profiles, _ = panels(updated, Units('um', pitch))
            text = profiles.find('{*}g/{*}polyline').get('points')
            points = np.array([pair.split(',') for pair in text.split()], float)
            np.testing.assert_allclose(points[:, 0], np.arange(8) * pitch)
            np.testing.assert_array_equal(points[:, 1], values)

    def test_strides_fractional_noise_and_non_camera_inputs(self):
        rng = np.random.default_rng(12)
        data = rng.uniform(0, 249, (93, 127)).astype(np.float32)
        data[0, 0] = 249
        for frame in (data[::2, ::3], data.T, data.astype(np.float64), data.astype(np.uint16)):
            frame.flags.writeable = False
            self.check_bins(frame, 250)
        data[0, 1] = -1e-14
        self.check_bins(data, 250)

    def test_units_centers_profiles_and_width_markers_follow_the_new_publication(self):
        pixels = np.arange(48, dtype=np.float32).reshape(6, 8)
        result = replace(analyze(pixels), fwhm_x=2, fwhm_y=3)
        profiles, _ = panels(result, Units('um', 2.5))
        x_axis, y_axis = profiles.findall('{*}g')
        for axis, positions, values, center, width in (
            (x_axis, result.col_profile_x, result.col_profile_values, result.centroid_x, 2),
            (y_axis, result.row_profile_y, result.row_profile_values, result.centroid_y, 3),
        ):
            signal = axis.find('{*}polyline')
            points = np.array([pair.split(',') for pair in signal.get('points').split()], float)
            np.testing.assert_allclose(points[:, 0], positions * 2.5)
            np.testing.assert_allclose(points[:, 1], values)
            self.assertIn('µm', axis.itertext())
            translate, scale = re.findall(r'\(([^ ]+)', signal.get('transform'))
            actual = marker_positions(axis, 'centroid') + marker_positions(axis, 'fwhm')
            expected = np.array([center, center-width/2, center+width/2]) * 2.5
            np.testing.assert_allclose(actual, float(translate) + expected * float(scale), atol=.001)
        empty = analyze(np.zeros((2, 3), dtype=np.float32))
        # A flat slice spans its first and last samples under the existing
        # half-height definition. Test absent markers separately below.
        self.assertEqual((empty.fwhm_x, empty.fwhm_y), (2, 1))
        profiles, _ = panels(empty)
        for axis, width in zip(profiles.findall('{*}g'), (3, 2)):
            points = axis.find('{*}polyline').get('points').split()
            self.assertEqual(points, [f'{i},0' for i in range(width)])
            self.assertIn('px', axis.itertext())
            self.assertEqual(len(marker_positions(axis, 'fwhm')), 2)
        profiles, _ = panels(replace(empty, fwhm_x=0, fwhm_y=0))
        for axis in profiles.findall('{*}g'):
            self.assertFalse(marker_positions(axis, 'fwhm'))

    def test_both_svg_panels_render_with_no_active_gui(self):
        result = analyze(np.arange(64, dtype=np.float32).reshape(8, 8))
        profiles, chart = render_plots(result, Units())
        self.assertIn('X Profile', profiles)
        self.assertIn('Y Profile', profiles)
        self.assertIn('Pixel value', chart)
        self.assertTrue(all('<svg' in svg and '</svg>' in svg for svg in (profiles, chart)))
