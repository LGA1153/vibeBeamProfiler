"""Retained Matplotlib artists always show only the current raw measurements."""

from dataclasses import replace
import unittest

import numpy as np

from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, analyze_snapshot
from beam_profiler.plots import PlotFigures, render_plots
from beam_profiler.presentation import Units


def analyze(pixels):
    snapshot = FrameSnapshot(pixels, {}, 1, 1, 0.0)
    return analyze_snapshot(snapshot, AnalysisSettings(max_width=4, adaptive=False))


class TestRawPlots(unittest.TestCase):
    def test_black_frame_replaces_previous_counts_and_peak(self):
        plots = PlotFigures()
        for peak in (150, 0, 4095):
            frame = np.full((8, 8), peak, dtype=np.float32)
            result = analyze(frame)
            plots.update_histogram(result)
            axis, = plots.histogram.axes
            self.assertEqual(list(axis.lines[0].get_xdata()), [peak, peak])
            self.assertEqual(sum(bar.get_height() for bar in axis.patches), frame.size)
            self.assertEqual(axis.patches[0].get_height(), frame.size if peak == 0 else 0)
            self.assertEqual(axis.get_yscale(), 'log')
            self.assertEqual(len(axis.patches), 64)
            self.assertGreater(axis.get_xlim()[1], peak)
            self.assertGreater(axis.get_ylim()[1], frame.size)

    def test_histogram_preserves_bins_after_roi_and_depth_changes(self):
        plots = PlotFigures()
        for count in (256, 4096, 65536, 64):
            pixels = np.arange(count, dtype=np.float32).reshape(8, -1)
            result = analyze(pixels)
            plots.update_histogram(result)
            axis, = plots.histogram.axes
            maximum = int(np.ceil((count - 1) / 10.0)) * 10
            expected, edges = np.histogram(pixels, bins=64, range=(0, maximum))
            np.testing.assert_array_equal([bar.get_height() for bar in axis.patches], expected)
            np.testing.assert_allclose([bar.get_x() for bar in axis.patches], edges[:-1])

    def test_units_centers_profiles_and_width_markers_follow_the_new_publication(self):
        plots = PlotFigures()
        pixels = np.arange(48, dtype=np.float32).reshape(6, 8)
        result = replace(analyze(pixels), fwhm_x=2, fwhm_y=3)
        plots.update_profiles(result, Units('um', 2.5))
        x_axis, y_axis = plots.profiles.axes
        for axis, positions, values, center, width in (
            (x_axis, result.col_profile_x, result.col_profile_values, result.centroid_x, 2),
            (y_axis, result.row_profile_y, result.row_profile_values, result.centroid_y, 3),
        ):
            signal, marker, left, right = axis.lines
            np.testing.assert_allclose(signal.get_xdata(), positions * 2.5)
            np.testing.assert_allclose(signal.get_ydata(), values)
            self.assertEqual(axis.get_xlabel(), 'µm')
            for line, pos in ((marker, center), (left, center-width/2), (right, center+width/2)):
                self.assertTrue(line.get_visible())
                self.assertAlmostEqual(line.get_xdata()[0], pos * 2.5)
        empty = analyze(np.zeros((2, 3), dtype=np.float32))
        # A flat slice spans its first and last samples under the existing
        # half-height definition. Test absent markers separately below.
        self.assertEqual((empty.fwhm_x, empty.fwhm_y), (2, 1))
        plots.update_profiles(empty, Units())
        for axis, width in ((x_axis, 3), (y_axis, 2)):
            signal, marker, left, right = axis.lines
            np.testing.assert_array_equal(signal.get_xdata(), np.arange(width))
            np.testing.assert_array_equal(signal.get_ydata(), np.zeros(width))
            self.assertEqual(axis.get_xlabel(), 'px')
            self.assertTrue(left.get_visible() and right.get_visible())
            self.assertLess(axis.get_ylim()[1], 1)
        plots.update_profiles(replace(empty, fwhm_x=0, fwhm_y=0), Units())
        for axis in plots.profiles.axes:
            self.assertFalse(any(line.get_visible() for line in axis.lines[2:]))

    def test_both_svg_panels_render_with_no_active_gui(self):
        result = analyze(np.arange(64, dtype=np.float32).reshape(8, 8))
        profiles, histogram = render_plots(result, Units())
        self.assertIn('X Profile', profiles)
        self.assertIn('Y Profile', profiles)
        self.assertIn('Pixel value', histogram)
        self.assertTrue(all('<svg' in svg and '</svg>' in svg for svg in (profiles, histogram)))
