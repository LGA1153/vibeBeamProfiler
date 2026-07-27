import math
import unittest

import numpy as np

from beam_profiler.beam_analysis import BeamResult, analyze_frame
from beam_profiler.measurement_statistics import (
    RollingBeamStatistics,
    apply_averaged_statistics,
)


def beam_result(
        value: float,
        *,
        d4sigma_theta_degrees: float = 0.0,
        gauss_theta_degrees: float = 0.0,
        gaussian_valid: bool = True,
        frame: np.ndarray | None = None,
        saturated_pixel_count: int | None = None,
        clipped_edges: tuple[str, ...] = (),
) -> BeamResult:
    return BeamResult(
        centroid_x=value,
        centroid_y=value + 1.0,
        gauss_cx=value + 2.0,
        gauss_cy=value + 3.0,
        gauss_wx=value + 4.0,
        gauss_wy=value + 5.0,
        gauss_theta=math.radians(gauss_theta_degrees),
        gauss_amplitude=value + 6.0,
        gauss_offset=value + 7.0,
        gauss_r2=(value / 100.0 if gaussian_valid else 0.0),
        d4sigma_wx=value + 8.0,
        d4sigma_wy=value + 9.0,
        d4sigma_theta=math.radians(d4sigma_theta_degrees),
        fwhm_x=value + 10.0,
        fwhm_y=value + 11.0,
        peak_fluence=value + 12.0,
        total_power=value + 13.0,
        ellipticity=value / 100.0,
        saturated_pixel_count=saturated_pixel_count,
        clipped_edges=clipped_edges,
        row_profile_y=np.array([1.0, 2.0]),
        row_profile_values=np.array([3.0, 4.0]),
        col_profile_x=np.array([5.0, 6.0]),
        col_profile_values=np.array([7.0, 8.0]),
        frame=frame,
    )


def normalized_axis_degrees(theta_radians: float) -> float:
    return math.degrees(theta_radians) % 180.0


class TestRollingBeamStatistics(unittest.TestCase):
    def test_warmup_duplicate_rejection_and_window_eviction(self):
        statistics = RollingBeamStatistics(window_size=2)

        first = statistics.add("frame-1", beam_result(10.0))
        duplicate = statistics.add("frame-1", beam_result(100.0))
        second = statistics.add("frame-2", beam_result(30.0))
        third = statistics.add("frame-3", beam_result(50.0))

        self.assertEqual(first.sample_count, 1)
        self.assertEqual(duplicate.sample_count, 1)
        self.assertEqual(duplicate.centroid_x, 10.0)
        self.assertEqual(second.sample_count, 2)
        self.assertEqual(second.centroid_x, 20.0)
        self.assertEqual(third.sample_count, 2)
        self.assertEqual(third.centroid_x, 40.0)

    def test_reset_and_window_change_clear_samples(self):
        statistics = RollingBeamStatistics(window_size=3)
        statistics.add(1, beam_result(10.0))

        statistics.reset()
        self.assertIsNone(statistics.snapshot())

        statistics.add(2, beam_result(20.0))
        statistics.set_window_size(4)
        self.assertEqual(statistics.window_size, 4)
        self.assertIsNone(statistics.snapshot())

    def test_axis_angles_wrap_across_half_turn(self):
        statistics = RollingBeamStatistics(window_size=2)

        statistics.add(
            1,
            beam_result(
                10.0,
                d4sigma_theta_degrees=179.0,
                gauss_theta_degrees=179.0,
            ),
        )
        result = statistics.add(
            2,
            beam_result(
                20.0,
                d4sigma_theta_degrees=1.0,
                gauss_theta_degrees=1.0,
            ),
        )

        self.assertAlmostEqual(
            normalized_axis_degrees(result.d4sigma_theta), 0.0, places=10
        )
        self.assertAlmostEqual(
            normalized_axis_degrees(result.gauss_theta), 0.0, places=10
        )

    def test_all_displayed_scalar_values_use_per_frame_means(self):
        statistics = RollingBeamStatistics(window_size=2)
        statistics.add(1, beam_result(10.0))
        result = statistics.add(2, beam_result(30.0))

        self.assertEqual(result.centroid_x, 20.0)
        self.assertEqual(result.centroid_y, 21.0)
        self.assertEqual(result.gauss_wx, 24.0)
        self.assertEqual(result.gauss_wy, 25.0)
        self.assertEqual(result.gauss_r2, 0.2)
        self.assertEqual(result.d4sigma_wx, 28.0)
        self.assertEqual(result.d4sigma_wy, 29.0)
        self.assertEqual(result.fwhm_x, 30.0)
        self.assertEqual(result.fwhm_y, 31.0)
        self.assertEqual(result.peak_fluence, 32.0)
        self.assertEqual(result.total_power, 33.0)
        self.assertEqual(result.ellipticity, 0.2)

    def test_invalid_gaussian_samples_are_excluded(self):
        statistics = RollingBeamStatistics(window_size=2)
        statistics.add(1, beam_result(10.0, gaussian_valid=True))
        result = statistics.add(2, beam_result(90.0, gaussian_valid=False))

        self.assertEqual(result.sample_count, 2)
        self.assertEqual(result.gaussian_sample_count, 1)
        self.assertEqual(result.gauss_wx, 14.0)
        self.assertEqual(result.gauss_r2, 0.1)

        statistics.reset()
        invalid_only = statistics.add(
            3, beam_result(90.0, gaussian_valid=False)
        )
        self.assertEqual(invalid_only.gaussian_sample_count, 0)
        self.assertEqual(invalid_only.gauss_wx, 0.0)
        self.assertEqual(invalid_only.gauss_r2, 0.0)

    def test_presentation_result_retains_latest_frame_and_profiles(self):
        statistics = RollingBeamStatistics(window_size=2)
        statistics.add(1, beam_result(10.0))
        averaged = statistics.add(2, beam_result(30.0))
        frame = np.ones((4, 5), dtype=np.float32)
        live = beam_result(100.0, frame=frame)

        presentation = apply_averaged_statistics(live, averaged)

        self.assertEqual(presentation.centroid_x, 20.0)
        self.assertIs(presentation.frame, frame)
        self.assertIs(presentation.row_profile_values,
                      live.row_profile_values)
        self.assertIs(presentation.col_profile_values,
                      live.col_profile_values)
        self.assertEqual(presentation.gauss_amplitude,
                         live.gauss_amplitude)

    def test_presentation_result_retains_latest_frame_warnings(self):
        statistics = RollingBeamStatistics(window_size=2)
        statistics.add(
            1,
            beam_result(
                10.0,
                saturated_pixel_count=4,
                clipped_edges=("top",),
            ),
        )
        averaged = statistics.add(2, beam_result(30.0))
        live = beam_result(
            100.0,
            saturated_pixel_count=2,
            clipped_edges=("right", "bottom"),
        )

        presentation = apply_averaged_statistics(live, averaged)

        self.assertEqual(presentation.saturated_pixel_count, 2)
        self.assertEqual(
            presentation.clipped_edges,
            ("right", "bottom"),
        )

    def test_single_no_signal_sample_preserves_existing_sentinel(self):
        no_signal = analyze_frame(
            np.zeros((8, 10), dtype=np.float32),
            do_gaussian_fit=False,
        )
        statistics = RollingBeamStatistics(window_size=10)

        averaged = statistics.add("no-signal", no_signal)
        presentation = apply_averaged_statistics(no_signal, averaged)

        self.assertEqual(presentation.centroid_x, 5.0)
        self.assertEqual(presentation.centroid_y, 4.0)
        self.assertEqual(presentation.d4sigma_wx, 0.0)
        self.assertEqual(presentation.d4sigma_wy, 0.0)
        self.assertEqual(presentation.total_power, 0.0)
        self.assertEqual(presentation.ellipticity, 1.0)


if __name__ == "__main__":
    unittest.main()
