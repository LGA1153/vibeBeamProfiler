"""Measurement semantics at the boundary between analysis and display."""

from dataclasses import replace
import math
import unittest

import numpy as np

from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import AnalysisSettings, AnalysisSnapshot, analyze_snapshot
from beam_profiler.application_state import Reference
from beam_profiler.measurement_statistics import RollingBeamStatistics
from beam_profiler.presentation import (
    Units, displayed_result, measurement_warning_badge_content, readouts,
)


class TestReadouts(unittest.TestCase):
    def setUp(self):
        frame = np.zeros((16, 32), dtype=np.float32)
        self.raw = FrameSnapshot(frame, {}, 1, 1, 0)
        self.empty = analyze_snapshot(self.raw, AnalysisSettings(gaussian=True, adaptive=False))
        self.measured = replace(
            self.empty, centroid_x=10, centroid_y=7, d4sigma_wx=12, d4sigma_wy=6,
            d4sigma_theta=math.radians(-5), fwhm_x=4.5, fwhm_y=3.5, gauss_wx=7,
            gauss_wy=2.5, gauss_theta=math.radians(3), gauss_r2=.98765,
            peak_fluence=255, total_power=5432, ellipticity=.5)
        self.reference = Reference.measured(replace(
            self.measured, centroid_x=8, centroid_y=9, d4sigma_wx=10,
            d4sigma_theta=math.radians(5), gauss_wx=6, gauss_theta=math.radians(176)))

    def test_full_gaussian_diameter_is_used_for_results_reference_and_delta(self):
        fields = readouts(self.measured, '1/e²', True, Units('um', 2.5), self.reference, 'size')
        self.assertEqual(fields.values['major'], '35.00 µm')
        self.assertEqual(fields.values['minor'], '12.50 µm')
        self.assertEqual(fields.values['centroid'], '(25.0, 17.5) µm')
        self.assertEqual(fields.values['ellipt'], '0.5000')
        self.assertEqual(fields.values['peak'], '255')
        self.assertEqual(fields.values['power'], '5432')
        self.assertEqual(fields.alignment['ref_width'], '1/e² Diameter 30.0×12.5  θ 176.0°')
        self.assertEqual(fields.alignment['dtheta'], 'Δθ 7.0°')
        self.assertEqual(fields.overlay, 'Δ1/e² Diameter Maj/Min +5.0, +0.0 µm')

    def test_d4sigma_angles_wrap_and_fwhm_hides_angle_but_preserves_overlay(self):
        fields = readouts(self.measured, 'D4σ', False, Units(), self.reference, 'position')
        self.assertEqual(fields.values['major'], '12.00 px')
        self.assertEqual(fields.values['theta'], '175.0°')
        self.assertEqual(fields.values['r2'], '')
        self.assertEqual(fields.overlay, 'ΔXY +2.0, -2.0 px')
        self.assertEqual(fields.alignment['dtheta'], 'Δθ 10.0°')
        fields = readouts(self.measured, 'FWHM', False, Units('mm', 10), self.reference, 'theta')
        self.assertEqual(fields.names['major'], 'FWHM X')
        self.assertEqual(fields.values['minor'], '0.03500 mm')
        self.assertEqual(fields.names['theta'], '')
        self.assertEqual(fields.values['theta'], '')
        self.assertEqual(fields.alignment['dtheta'], '')
        self.assertEqual(fields.overlay, 'Δθ 10.0°')

    def test_millimetre_alignment_retains_single_pixel_and_subpixel_changes(self):
        units = Units('mm', 2.4)
        measured = replace(self.measured, centroid_x=9, d4sigma_wy=5.5)
        fields = readouts(measured, 'D4σ', False, units, self.reference, 'position')
        self.assertEqual(fields.values['centroid'], '(0.0216, 0.0168) mm')
        self.assertEqual(fields.values['major'], '0.02880 mm')
        self.assertEqual(fields.alignment['ref_centroid'], 'Ref  (0.0192, 0.0216)')
        self.assertEqual(fields.alignment['ref_width'], 'D4σ 0.0240×0.0144  θ 5.0°')
        self.assertEqual(fields.alignment['dx'], 'Δx +0.0024 mm')
        self.assertEqual(fields.alignment['dy'], 'Δy -0.0048 mm')
        self.assertEqual(fields.overlay, 'ΔXY +0.0024, -0.0048 mm')
        fields = readouts(measured, 'D4σ', False, units, self.reference, 'size')
        self.assertEqual(fields.alignment['dsz_maj'], 'ΔMaj +0.0048 mm')
        self.assertEqual(fields.alignment['dsz_min'], 'ΔMin -0.0012 mm')
        self.assertEqual(fields.overlay, 'ΔMaj/Min +0.0048, -0.0012 mm')

    def test_no_signal_and_unavailable_fit_are_distinct_from_idle(self):
        idle = readouts(None, 'D4σ', False, Units(), None, 'position')
        live = readouts(self.empty, 'D4σ', False, Units(), None, 'position')
        self.assertEqual(idle.values['centroid'], '—')
        self.assertEqual(live.values['centroid'], '(16.0, 8.0) px')
        self.assertEqual(live.values['major'], '0.00 px')
        self.assertEqual(live.values['ellipt'], '1.0000')
        failed = readouts(self.empty, '1/e²', True, Units(), self.reference, 'theta')
        for name in ('major', 'minor', 'theta', 'r2'):
            self.assertEqual(failed.values[name], 'N/A')
        self.assertEqual(failed.overlay, 'Δθ N/A')
        self.assertEqual(failed.alignment['dsz_maj'], 'ΔDiameter Major N/A')

    def test_manual_reference_has_no_size_or_angle_delta(self):
        for mode, expected in [('size', 'ΔSize N/A'), ('theta', 'Δθ N/A')]:
            fields = readouts(self.measured, 'D4σ', False, Units(), Reference(2, 3), mode)
            self.assertEqual(fields.overlay, expected)
            self.assertEqual(fields.alignment['dx'], 'Δx +8.0 px')
            self.assertEqual(fields.alignment['dtheta'], '')
            self.assertEqual(fields.alignment['ref_width'], '')
            self.assertEqual(fields.alignment['ref_peak'], '')

    def test_axis_labels_wrap_to_zero_after_rounding_to_a_tenth(self):
        for metric in ('D4σ', '1/e²'):
            for angle, expected in ((-0.01, '0.0°'), (179.98, '0.0°'), (179.94, '179.9°')):
                with self.subTest(metric=metric, angle=angle):
                    theta = math.radians(angle)
                    result = replace(self.measured, d4sigma_theta=theta, gauss_theta=theta)
                    fields = readouts(result, metric, True, Units(), Reference.measured(result), 'theta')
                    self.assertEqual(fields.values['theta'], expected)
                    self.assertTrue(fields.alignment['ref_width'].endswith('θ ' + expected))

    def test_averaging_retains_current_frame_warnings_and_raw_data(self):
        values = RollingBeamStatistics(4)
        values.add((1, 0), self.empty)
        live = replace(self.measured, saturated_pixel_count=2, clipped_edges=('left', 'top'))
        avg = values.add((1, 1), live)
        displayed = displayed_result(AnalysisSnapshot(self.raw, live, avg, (1, 1, 1)))
        self.assertEqual(displayed.centroid_x, 13)
        self.assertIs(displayed.frame, self.raw.frame)
        sat, edge = measurement_warning_badge_content(displayed, (4, 0, 32, 16), (64, 48))
        self.assertEqual(sat[0], 'SAT WARN')
        self.assertIn('2 raw', sat[2])
        self.assertEqual(edge[0], 'EDGE WARN')
        self.assertIn('left ROI edge', edge[2])
        self.assertIn('top sensor edge', edge[2])
