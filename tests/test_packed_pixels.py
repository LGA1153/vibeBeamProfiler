import ctypes
from types import SimpleNamespace
import unittest

import numpy as np

from beam_profiler import utils
from beam_profiler.camera_hikvision import HikvisionCamera


class TestPackedPixels(unittest.TestCase):
    def decode(self, fmt, data, width, height):
        source = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        return utils.buffer_to_numpy(source, width, height, fmt)

    def test_native_counts_for_both_members_of_each_pair(self):
        # The first triples are from MV-CS200-10UM. Additional triples
        # distinguish each low nibble, the high bytes and the ADC maximum.
        for fmt, payload, expected in [
            (utils.PIXEL_TYPE_MONO10_PACKED, '03 12 03 12 31 ab ff 33 ff 00 cc 00',
             [[14, 13, 73, 687], [1023, 1023, 0, 0]]),
            (utils.PIXEL_TYPE_MONO12_PACKED, '03 26 03 12 31 ab ff ff ff 00 c4 00',
             [[54, 50, 289, 2739], [4095, 4095, 4, 12]]),
        ]:
            with self.subTest(fmt=fmt):
                result = self.decode(fmt, bytes.fromhex(payload), 4, 2)
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result, expected)

    def test_incomplete_packed_rows_are_rejected(self):
        for fmt in (utils.PIXEL_TYPE_MONO10_PACKED, utils.PIXEL_TYPE_MONO12_PACKED):
            with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                self.decode(fmt, bytes(12), 3, 2)

    def test_every_native_count_survives_in_both_positions_across_rows(self):
        for fmt, depth in ((utils.PIXEL_TYPE_MONO10_PACKED, 10),
                           (utils.PIXEL_TYPE_MONO12_PACKED, 12)):
            with self.subTest(depth=depth):
                count = 2**depth
                scale = count // 256
                # Two different permutations make adjacent pixels distinguishable.
                expected = []
                data = bytearray()
                for first in range(count):
                    second = (first * 5 + 13) % count
                    expected.extend((first, second))
                    left, lo = divmod(first, scale)
                    right, hi = divmod(second, scale)
                    data.extend((left, lo + 16 * hi, right))
                result = self.decode(fmt, data, 64, len(expected) // 64)
                np.testing.assert_array_equal(result, np.array(expected).reshape(-1, 64))
                self.assertEqual(utils.max_for_pixel_format(fmt), count - 1)

    def test_short_sdk_buffer_is_rejected_before_reading_pixels(self):
        for fmt, required in [(utils.PIXEL_TYPE_MONO8, 4), (utils.PIXEL_TYPE_MONO12, 8),
                              (utils.PIXEL_TYPE_MONO10_PACKED, 6),
                              (utils.PIXEL_TYPE_MONO12_PACKED, 6)]:
            info = SimpleNamespace(nWidth=2, nHeight=2, nFrameLen=required - 1, enPixelType=fmt)
            frame = SimpleNamespace(stFrameInfo=info, pBufAddr=(ctypes.c_ubyte * required)())
            with self.subTest(fmt=fmt):
                self.assertIsNone(HikvisionCamera._convert_frame_to_numpy(None, frame))
