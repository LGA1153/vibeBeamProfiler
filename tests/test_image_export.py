"""Public image export uses the same preview scaling on all camera backends."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from beam_profiler import camera_hikvision as mvs
from beam_profiler._camera_base import BaseCamera


class TestImageExport(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.camera = BaseCamera()

    def test_unicode_path_round_trips_mvs_and_shared_preview(self):
        with patch.object(mvs, '_MVS_AVAILABLE', True):
            mvs_camera = mvs.HikvisionCamera()
        for camera in (self.camera, mvs_camera):
            with self.subTest(camera=type(camera).__name__):
                folder = self.folder / ('\u76f8\u673a_' + type(camera).__name__)
                folder.mkdir()
                path = folder / '\u5149\u6591.png'
                raw = np.array([[0, 2048, 4095]], np.float32)
                camera._publish_frame(raw.copy(), {})
                camera.save_image(str(path))
                self.assertEqual(list(folder.iterdir()), [path])
                np.testing.assert_array_equal(self.read_image(path), [[0, 127, 255]])
                np.testing.assert_array_equal(camera.get_latest_frame(), raw)

    @staticmethod
    def read_image(path):
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)

    def test_preserves_low_counts_and_requested_encoding(self):
        path = self.folder / 'preview.bmp'
        raw = np.array([[0, 9, 127]], np.float32)
        self.camera._publish_frame(raw, {})
        self.camera.save_image(str(path))
        self.assertEqual(path.read_bytes()[:2], b'BM')
        np.testing.assert_array_equal(self.read_image(path), raw)

    def test_invalid_samples_do_not_corrupt_valid_preview_values(self):
        path = self.folder / 'preview.png'
        raw = np.array([[np.inf, -np.inf, np.nan, -1, 512, 1024]], np.float32)
        self.camera._publish_frame(raw.copy(), {})
        self.camera.save_image(str(path))
        np.testing.assert_array_equal(self.read_image(path), [[0, 0, 0, 0, 127, 255]])
        np.testing.assert_array_equal(self.camera.get_latest_frame(), raw)

    def test_write_failure_is_reported(self):
        self.camera._publish_frame(np.zeros((1, 1), np.float32), {})
        with self.assertRaises(OSError):
            self.camera.save_image(str(self.folder / 'missing' / 'image.png'))

    def test_encoder_failure_does_not_overwrite_previous_image(self):
        self.camera._publish_frame(np.zeros((1, 1), np.float32), {})
        path = self.folder / 'previous.png'
        path.write_bytes(b'previous')
        with patch.object(cv2, 'imencode', return_value=(False, None)):
            with self.assertRaises(OSError):
                self.camera.save_image(str(path))
        self.assertEqual(path.read_bytes(), b'previous')

    def test_partial_write_leaves_only_previous_image(self):
        self.camera._publish_frame(np.zeros((1, 1), np.float32), {})
        path = self.folder / 'previous.png'
        path.write_bytes(b'previous')

        def interrupted_write(temp, data):
            with temp.open('wb') as output:
                output.write(data[:5])
                raise OSError('disk full')

        with patch.object(Path, 'write_bytes', interrupted_write):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.camera.save_image(str(path))
        self.assertEqual(path.read_bytes(), b'previous')
        self.assertEqual(list(self.folder.iterdir()), [path])
