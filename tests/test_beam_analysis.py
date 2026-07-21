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
from live_profiler_web import (
    image_axis_angle_degrees,
    image_axis_angle_difference_degrees,
    make_svg_overlay,
)


def synthetic_gaussian(sigma_major: float, sigma_minor: float,
                       theta_degrees: float) -> np.ndarray:
    """Return a well-contained Gaussian rotated in image coordinates."""
    height = width = 201
    y, x = np.indices((height, width), dtype=np.float64)
    dx = x - width // 2
    dy = y - height // 2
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
