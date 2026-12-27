import math
import unittest

import numpy as np

from beam_profiler.presentation import (
    _format_cursor_gray_value,
    _format_cursor_position_values,
    _map_display_image_position_to_raw_frame_pixel,
    _sample_raw_frame_pixel_value,
)


class TestCursorCoordinateMapping(unittest.TestCase):
    def test_maps_downscaled_display_to_full_resolution_roi_frame(self):
        pixel = _map_display_image_position_to_raw_frame_pixel(
            image_x=12.9,
            image_y=7.1,
            display_width=100,
            display_height=50,
            frame_width=1000,
            frame_height=500,
        )

        self.assertEqual(pixel, (129, 71))

    def test_maps_upscaled_display_to_raw_pixel(self):
        pixel = _map_display_image_position_to_raw_frame_pixel(
            image_x=203.9,
            image_y=102.1,
            display_width=400,
            display_height=200,
            frame_width=100,
            frame_height=50,
        )

        self.assertEqual(pixel, (50, 25))

    def test_uses_independent_noninteger_axis_scales(self):
        pixel = _map_display_image_position_to_raw_frame_pixel(
            image_x=100.0,
            image_y=75.0,
            display_width=333,
            display_height=211,
            frame_width=1000,
            frame_height=600,
        )

        self.assertEqual(pixel, (300, 213))

    def test_clamps_coordinates_to_frame_corners(self):
        top_left = _map_display_image_position_to_raw_frame_pixel(
            -0.5, -2.0, 100, 80, 1000, 800
        )
        bottom_right = _map_display_image_position_to_raw_frame_pixel(
            100.0, 80.0, 100, 80, 1000, 800
        )

        self.assertEqual(top_left, (0, 0))
        self.assertEqual(bottom_right, (999, 799))

    def test_rejects_nonfinite_coordinates_and_invalid_dimensions(self):
        self.assertIsNone(
            _map_display_image_position_to_raw_frame_pixel(
                math.nan, 1.0, 10, 10, 10, 10
            )
        )
        self.assertIsNone(
            _map_display_image_position_to_raw_frame_pixel(
                1.0, 1.0, 0, 10, 10, 10
            )
        )


class TestCursorReadout(unittest.TestCase):
    def test_formats_pixel_units_without_duplicate_coordinates(self):
        values = _format_cursor_position_values(
            (12, 34), display_unit='px', pixel_size_um=2.4
        )

        self.assertEqual(values, ('12 px', '34 px', ''))
        self.assertEqual(_format_cursor_gray_value(173.0), '173')

    def test_formats_micrometres_with_raw_pixel_coordinates(self):
        values = _format_cursor_position_values(
            (12, 34), display_unit='um', pixel_size_um=2.4
        )

        self.assertEqual(
            values,
            ('28.8 µm', '81.6 µm', '(12, 34 px)'),
        )

    def test_formats_millimetres_with_raw_pixel_coordinates(self):
        values = _format_cursor_position_values(
            (500, 250), display_unit='mm', pixel_size_um=2.4
        )

        self.assertEqual(
            values,
            ('1.2000 mm', '0.6000 mm', '(500, 250 px)'),
        )
        self.assertEqual(_format_cursor_position_values((1, 2), 'mm', 2.4),
                         ('0.0024 mm', '0.0048 mm', '(1, 2 px)'))

    def test_uses_placeholder_without_a_cursor_pixel(self):
        self.assertEqual(
            _format_cursor_position_values(
                None, display_unit='px', pixel_size_um=2.4
            ),
            ('--', '--', ''),
        )
        self.assertEqual(_format_cursor_gray_value(None), '--')

    def test_samples_full_resolution_raw_frame_without_processing(self):
        raw_frame = np.array(
            [[10.0, 20.0], [30.0, 173.0]], dtype=np.float32
        )
        processed_frame = np.zeros_like(raw_frame)

        raw_value = _sample_raw_frame_pixel_value(raw_frame, (1, 1))
        processed_value = _sample_raw_frame_pixel_value(
            processed_frame, (1, 1)
        )

        self.assertEqual(raw_value, 173.0)
        self.assertEqual(processed_value, 0.0)

    def test_nonfinite_raw_value_is_unavailable(self):
        raw_frame = np.array([[np.nan]], dtype=np.float32)

        raw_value = _sample_raw_frame_pixel_value(raw_frame, (0, 0))

        self.assertIsNone(raw_value)
        self.assertEqual(_format_cursor_gray_value(raw_value), '--')


if __name__ == '__main__':
    unittest.main()
