import math
import unittest

import numpy as np

from beam_profiler.beam_analysis import (
    BeamResult,
    _abc_to_widths_theta,
    _widths_theta_to_abc,
    analyze_frame,
    d4sigma_width,
)
from beam_profiler.measurement_statistics import RollingBeamStatistics
from beam_profiler.image_rendering import make_svg_overlay
from beam_profiler.presentation import (
    image_axis_angle_degrees,
    image_axis_angle_difference_degrees,
    measurement_warning_badge_content,
)


def synthetic_gaussian(sigma_major: float, sigma_minor: float,
                       theta_degrees: float, *,
                       shape: tuple[int, int] = (201, 201),
                       center: tuple[float, float] | None = None) -> np.ndarray:
    """Return a well-contained Gaussian rotated in image coordinates."""
    height, width = shape
    y, x = np.indices((height, width), dtype=np.float64)
    cx, cy = center or (width // 2, height // 2)
    dx = x - cx
    dy = y - cy
    theta = math.radians(theta_degrees)
    major_coordinate = math.cos(theta) * dx + math.sin(theta) * dy
    minor_coordinate = -math.sin(theta) * dx + math.cos(theta) * dy
    return np.exp(-0.5 * (
        (major_coordinate / sigma_major) ** 2
        + (minor_coordinate / sigma_minor) ** 2
    ))


def beam_result_for_overlay(*, gaussian: bool) -> BeamResult:
    return BeamResult(
        centroid_x=50.0,
        centroid_y=40.0,
        gauss_cx=50.0,
        gauss_cy=40.0,
        gauss_wx=16.0,
        gauss_wy=6.0,
        gauss_theta=math.radians(-30.0),
        gauss_amplitude=100.0,
        gauss_offset=0.0,
        gauss_r2=1.0 if gaussian else 0.0,
        d4sigma_wx=40.0,
        d4sigma_wy=12.0,
        d4sigma_theta=math.radians(20.0),
        fwhm_x=0.0,
        fwhm_y=0.0,
        peak_fluence=100.0,
        total_power=1000.0,
        ellipticity=0.3,
    )


class TestD4SigmaSemantics(unittest.TestCase):
    def test_axis_aligned_gaussian_returns_major_width_first(self):
        frame = synthetic_gaussian(10.0, 3.0, 0.0)

        major, minor, theta = d4sigma_width(frame)

        self.assertAlmostEqual(major, 40.0, places=6)
        self.assertAlmostEqual(minor, 12.0, places=6)
        self.assertAlmostEqual(image_axis_angle_degrees(theta), 0.0, places=6)

    def test_rotated_gaussian_pairs_angle_with_major_width(self):
        frame = synthetic_gaussian(12.0, 4.0, 35.0)

        major, minor, theta = d4sigma_width(frame)

        self.assertAlmostEqual(major, 48.0, places=5)
        self.assertAlmostEqual(minor, 16.0, places=5)
        self.assertAlmostEqual(
            image_axis_angle_difference_degrees(theta, math.radians(35.0)),
            0.0,
            places=5,
        )


class TestGaussianFit(unittest.TestCase):
    def test_initial_ellipse_round_trips_image_axis_angle(self):
        for degrees in (0, 35, -35, 90, 115):
            with self.subTest(degrees=degrees):
                theta = math.radians(degrees)
                coefficients = _widths_theta_to_abc(12.0, 4.0, theta)
                _, _, restored = _abc_to_widths_theta(*coefficients)
                self.assertAlmostEqual(
                    image_axis_angle_difference_degrees(restored, theta), 0.0)

    def test_narrow_tilted_spot_with_four_pixel_fit_stride(self):
        for degrees in (30, -30):
            with self.subTest(degrees=degrees):
                frame = synthetic_gaussian(
                    12, 1, degrees, shape=(128, 1024), center=(512.75, 63.25))
                result = analyze_frame(np.rint(210 * frame).astype(np.float32))
                self.assertGreater(result.gauss_r2, 0.999)
                self.assertAlmostEqual(result.gauss_cx, 512.75, delta=0.05)
                self.assertAlmostEqual(result.gauss_cy, 63.25, delta=0.05)
                self.assertAlmostEqual(2 * result.gauss_wx, 48, delta=0.1)
                self.assertAlmostEqual(2 * result.gauss_wy, 4, delta=0.1)
                self.assertAlmostEqual(
                    image_axis_angle_degrees(result.gauss_theta), degrees % 180, delta=0.05)

    def test_singular_or_indefinite_quadratic_is_not_an_ellipse(self):
        for b in (1.0, 2.0):
            with self.subTest(b=b), self.assertRaises(ValueError):
                _abc_to_widths_theta(1.0, b, 1.0)

    def test_invalid_fit_uses_moments_and_leaves_gaussian_average_intact(self):
        # This stripe grows brighter toward both ends, so its least-squares
        # quadratic has negative curvature along the vertical axis.
        y, x = np.indices((64, 64))
        stripe = (180 + (y - 32) ** 2 / 16) * np.exp(-0.5 * ((x - 32) / 4) ** 2)
        invalid = analyze_frame(np.rint(stripe).astype(np.float32))
        self.assertEqual(invalid.gauss_r2, 0)
        self.assertAlmostEqual(2 * invalid.gauss_wx, invalid.d4sigma_wx)
        self.assertAlmostEqual(2 * invalid.gauss_wy, invalid.d4sigma_wy)
        valid = analyze_frame(210 * synthetic_gaussian(8, 3, 0, shape=(64, 64)))
        statistics = RollingBeamStatistics(window_size=2)
        statistics.add(1, invalid)
        average = statistics.add(2, valid)
        self.assertEqual(average.sample_count, 2)
        self.assertEqual(average.gaussian_sample_count, 1)
        self.assertAlmostEqual(2 * average.gauss_wx, 32)
        self.assertAlmostEqual(2 * average.gauss_wy, 12)

    def test_saturation_and_edge_warnings_allow_valid_fit(self):
        image = synthetic_gaussian(12, 4, 35)[70:140, 96:160]
        frame = np.minimum(255, np.rint(285 * image)).astype(np.float32)
        result = analyze_frame(frame, raw_adc_max_value=255)
        self.assertGreater(result.saturated_pixel_count, 0)
        self.assertIn('left', result.clipped_edges)
        self.assertGreater(result.gauss_r2, 0.99)

    def test_weak_signal_still_skips_gaussian_fit(self):
        for frame in (19 * synthetic_gaussian(8, 3, 0),
                      20 + 30 * synthetic_gaussian(8, 3, 0)):
            result = analyze_frame(frame)
            self.assertEqual((result.gauss_wx, result.gauss_wy, result.gauss_r2), (0, 0, 0))


class TestScalarSemantics(unittest.TestCase):
    def test_peak_uses_full_resolution_raw_frame(self):
        analysis_frame = np.full((2, 3), 10.0)
        full_resolution_raw_frame = np.full((4, 9), 10.0)
        full_resolution_raw_frame[0, 0] = 255.0

        result = analyze_frame(
            analysis_frame,
            do_gaussian_fit=False,
            threshold=20.0,
            full_resolution_raw_frame=full_resolution_raw_frame,
        )

        self.assertEqual(result.peak_fluence, 255.0)

    def test_power_is_prethreshold_background_subtracted_and_area_scaled(self):
        analysis_frame = np.full((2, 3), 10.0)
        dark_frame = np.full((2, 3), 2.0)
        full_resolution_raw_frame = np.full((4, 9), 10.0)

        without_threshold = analyze_frame(
            analysis_frame,
            dark_frame=dark_frame,
            do_gaussian_fit=False,
            threshold=0.0,
            full_resolution_raw_frame=full_resolution_raw_frame,
        )
        with_threshold = analyze_frame(
            analysis_frame,
            dark_frame=dark_frame,
            do_gaussian_fit=False,
            threshold=9.0,
            full_resolution_raw_frame=full_resolution_raw_frame,
        )

        # Six analysis pixels at 8 counts, scaled by 36 / 6 pixels.
        self.assertEqual(without_threshold.total_power, 288.0)
        self.assertEqual(with_threshold.total_power, 288.0)
        self.assertEqual(np.count_nonzero(with_threshold.frame), 0)


class TestMeasurementWarnings(unittest.TestCase):
    def test_saturation_uses_full_resolution_raw_adc_maximum(self):
        analysis_frame = np.zeros((5, 5), dtype=np.float64)
        analysis_frame[2, 2] = 20.0

        for raw_adc_max_value in (255, 4095, 65535):
            with self.subTest(raw_adc_max_value=raw_adc_max_value):
                raw_frame = np.zeros((9, 9), dtype=np.float64)
                raw_frame[4, 4] = raw_adc_max_value

                result = analyze_frame(
                    analysis_frame,
                    do_gaussian_fit=False,
                    threshold=50.0,
                    full_resolution_raw_frame=raw_frame,
                    raw_adc_max_value=raw_adc_max_value,
                )

                self.assertEqual(result.saturated_pixel_count, 1)
                self.assertEqual(result.clipped_edges, ())

    def test_saturation_distinguishes_unknown_and_just_below_full_scale(self):
        frame = np.zeros((7, 7), dtype=np.float64)
        frame[3, 3] = 254.0

        unknown = analyze_frame(
            frame,
            do_gaussian_fit=False,
        )
        known = analyze_frame(
            frame,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )

        self.assertIsNone(unknown.saturated_pixel_count)
        self.assertEqual(known.saturated_pixel_count, 0)

    def test_each_significant_analysis_edge_is_reported_in_stable_order(self):
        edge_positions = {
            "top": (0, 4),
            "right": (4, -1),
            "bottom": (-1, 4),
            "left": (4, 0),
        }
        for edge_name, edge_position in edge_positions.items():
            with self.subTest(edge_name=edge_name):
                one_edge_frame = np.zeros((9, 9), dtype=np.float64)
                one_edge_frame[4, 4] = 100.0
                one_edge_frame[edge_position] = 5.0
                one_edge_result = analyze_frame(
                    one_edge_frame,
                    do_gaussian_fit=False,
                    raw_adc_max_value=255,
                )
                self.assertEqual(
                    one_edge_result.clipped_edges,
                    (edge_name,),
                )

        frame = np.zeros((9, 9), dtype=np.float64)
        frame[4, 4] = 100.0
        frame[0, 4] = 5.0
        frame[4, -1] = 6.0
        frame[-1, 4] = 7.0
        frame[4, 0] = 8.0

        result = analyze_frame(
            frame,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )

        self.assertEqual(
            result.clipped_edges,
            ("top", "right", "bottom", "left"),
        )
        self.assertEqual(result.saturated_pixel_count, 0)

    def test_saturation_and_edge_warnings_can_coexist(self):
        frame = np.zeros((9, 9), dtype=np.float64)
        frame[4, 4] = 100.0
        frame[0, 4] = 255.0

        result = analyze_frame(
            frame,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )

        self.assertEqual(result.saturated_pixel_count, 1)
        self.assertEqual(result.clipped_edges, ("top",))

    def test_centered_and_zero_signal_frames_do_not_warn_about_edges(self):
        centered = np.zeros((9, 9), dtype=np.float64)
        centered[4, 4] = 100.0

        centered_result = analyze_frame(
            centered,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )
        zero_result = analyze_frame(
            np.zeros((9, 9), dtype=np.float64),
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )

        self.assertEqual(centered_result.clipped_edges, ())
        self.assertEqual(zero_result.clipped_edges, ())
        self.assertEqual(zero_result.saturated_pixel_count, 0)

    def test_edge_warning_follows_background_and_threshold_processing(self):
        frame = np.zeros((9, 9), dtype=np.float64)
        frame[4, 4] = 100.0
        frame[0, 4] = 6.0
        dark_frame = np.zeros_like(frame)
        dark_frame[0, 4] = 6.0

        raw_warning = analyze_frame(
            frame,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )
        background_removed = analyze_frame(
            frame,
            dark_frame=dark_frame,
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )
        threshold_removed = analyze_frame(
            frame,
            do_gaussian_fit=False,
            threshold=7.0,
            raw_adc_max_value=255,
        )

        self.assertEqual(raw_warning.clipped_edges, ("top",))
        self.assertEqual(background_removed.clipped_edges, ())
        self.assertEqual(threshold_removed.clipped_edges, ())

    def test_badge_content_distinguishes_sensor_and_roi_edges(self):
        result = analyze_frame(
            np.pad(
                np.array([[255.0]], dtype=np.float64),
                pad_width=4,
            ),
            do_gaussian_fit=False,
            raw_adc_max_value=255,
        )
        result.saturated_pixel_count = 3
        result.clipped_edges = ("top", "right")

        saturation, edge = measurement_warning_badge_content(
            result,
            roi=(10, 0, 20, 20),
            sensor_size=(100, 100),
        )
        unavailable = measurement_warning_badge_content(
            None,
            roi=None,
            sensor_size=None,
        )

        self.assertEqual(saturation[:2], ("SAT WARN", "warning"))
        self.assertIn("3 raw full-scale pixel(s)", saturation[2])
        self.assertEqual(edge[:2], ("EDGE WARN", "warning"))
        self.assertIn("top sensor edge", edge[2])
        self.assertIn("right ROI edge", edge[2])
        self.assertEqual(unavailable[0][0], "SAT --")
        self.assertEqual(unavailable[1][0], "EDGE --")


class TestAngleAndGaussianDisplaySemantics(unittest.TestCase):
    def test_axis_angles_are_normalized_to_half_turn(self):
        self.assertAlmostEqual(
            image_axis_angle_degrees(math.radians(-30.0)), 150.0)
        self.assertAlmostEqual(image_axis_angle_degrees(math.pi), 0.0)
        self.assertAlmostEqual(
            image_axis_angle_degrees(math.radians(390.0)), 30.0)
        self.assertAlmostEqual(
            image_axis_angle_degrees(math.radians(179.999999)),
            179.999999,
        )

    def test_axis_angle_difference_wraps_across_zero(self):
        self.assertAlmostEqual(
            image_axis_angle_difference_degrees(
                math.radians(179.0), math.radians(1.0)),
            2.0,
        )

    def test_gaussian_analysis_values_remain_one_over_e_squared_radii(self):
        a, b, c = _widths_theta_to_abc(
            sigma_x=8.0,
            sigma_y=3.0,
            theta=math.radians(25.0),
        )

        major_radius, minor_radius, _ = _abc_to_widths_theta(a, b, c)

        self.assertAlmostEqual(major_radius, 16.0)
        self.assertAlmostEqual(minor_radius, 6.0)

    def test_overlay_uses_gaussian_radius_and_d4sigma_half_diameter(self):
        gaussian_svg = make_svg_overlay(
            beam_result_for_overlay(gaussian=True), 100, 80)
        d4sigma_svg = make_svg_overlay(
            beam_result_for_overlay(gaussian=False), 100, 80)

        self.assertIn('rx="16.0" ry="6.0"', gaussian_svg)
        self.assertIn('rotate(150.0 50.0 40.0)', gaussian_svg)
        self.assertIn('rx="20.0" ry="6.0"', d4sigma_svg)


if __name__ == '__main__':
    unittest.main()
