import unittest
from unittest.mock import Mock

from beam_profiler._camera_base import BaseCamera, CameraError
from beam_profiler.camera_hikvision import HikvisionCamera


class TestRoiWrites(unittest.TestCase):
    def make_camera(self):
        camera = HikvisionCamera.__new__(HikvisionCamera)
        BaseCamera.__init__(camera)
        camera._cam = object()
        camera.get_sensor_size = Mock(return_value=(640, 480))
        camera.get_int_param_range = Mock(side_effect=lambda name: {
            'min': 32 if name == 'Width' else 4 if name == 'Height' else 0,
            'inc': 4 if name in ('Width', 'OffsetX') else 2,
        })
        camera.set_int_param = Mock(return_value=True)
        camera.get_roi = Mock(return_value=dict(offset_x=4, offset_y=2, width=128, height=64))
        self.addCleanup(setattr, camera, '_cam', None)
        return camera

    def test_below_minimum_rejected_before_any_write(self):
        camera = self.make_camera()
        with self.assertRaisesRegex(CameraError, 'at least 32'):
            camera.set_roi(0, 0, 4, 480)
        camera.set_int_param.assert_not_called()

    def test_partial_write_rejection_does_not_claim_success(self):
        camera = self.make_camera()
        camera.set_int_param.side_effect = [True, True, False]
        with self.assertRaisesRegex(CameraError, 'actual ROI'):
            camera.set_roi(4, 2, 128, 64)

    def test_aligned_request_returns_hardware_readback(self):
        camera = self.make_camera()
        self.assertEqual(camera.set_roi(5, 3, 131, 65), (4, 2, 128, 64))
        self.assertTrue(camera._roi_aligned)
