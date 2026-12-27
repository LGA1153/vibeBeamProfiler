"""Volatile MVS FrameSpecInfo overlays must never count as sensor pixels."""

import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler import camera_hikvision as mvs
from beam_profiler._camera_base import BaseCamera, CameraError, CameraStopError


class _Frame(ctypes.Structure):
    _fields_ = []


class TestFrameInformation(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(mvs, 'MV_FRAME_OUT', _Frame, create=True))
        self.enterContext(patch.object(mvs, 'MV_ACQ_MODE_CONTINUOUS', 2, create=True))
        camera = self.camera = mvs.HikvisionCamera.__new__(mvs.HikvisionCamera)
        BaseCamera.__init__(camera)
        camera._opened = True
        self.sdk = camera._cam = Mock()
        self.sdk.MV_CC_CloseDevice.return_value = self.sdk.MV_CC_DestroyHandle.return_value = 0
        self.sdk.MV_CC_FreeImageBuffer.return_value = self.sdk.MV_CC_StopGrabbing.return_value = 0
        self.sdk.MV_CC_StartGrabbing.return_value = 0
        camera._grab_loop = Mock()
        self.original = {0: False, 2: True, 6: True}
        self.flags = self.original.copy()
        self.selector = 2
        self.mode = 2
        self.reject_modes = set()
        self.blocked = set()
        self.events = []

        def enum(key):
            if key == 'AcquisitionMode':
                return dict(value=self.mode, supported=[0, 2])
            self.assertEqual(key, 'FrameSpecInfoSelector')
            return dict(value=self.selector, supported=list(self.flags))

        def select(key, value):
            if key == 'AcquisitionMode':
                if value not in self.reject_modes:
                    self.mode = value
                return True
            self.assertEqual(key, 'FrameSpecInfoSelector')
            self.selector = value
            return True

        def write(key, value):
            self.assertEqual(key, 'FrameSpecInfo')
            self.events.append((self.selector, value))
            if (self.selector, value) not in self.blocked:
                self.flags[self.selector] = value
            return True

        camera.get_enum_param = enum
        camera.set_enum_param = select
        camera.get_bool_param = lambda key: self.flags[self.selector]
        camera.set_bool_param = write
        self.addCleanup(self.cleanup_camera)

    def cleanup_camera(self):
        self.blocked.clear()
        self.sdk.MV_CC_StopGrabbing.side_effect = None
        self.sdk.MV_CC_StopGrabbing.return_value = 0
        self.camera.close()

    def assert_restored(self):
        self.assertEqual(self.flags, self.original)
        self.assertEqual(self.selector, 2)

    def test_stream_suppresses_overlays_and_restores_only_enabled_fields(self):
        self.camera.start_streaming()
        self.assertFalse(any(self.flags.values()))
        self.assertEqual(self.selector, 2)
        self.camera.stop_streaming()
        self.assert_restored()
        self.assertCountEqual(self.events, [(2, False), (6, False), (2, True), (6, True)])

    def test_overlapping_single_grab_cannot_steal_the_stream_restore_state(self):
        self.mode = 0
        self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.return_value = 7
        with self.assertRaisesRegex(CameraError, 'already active'):
            self.camera._grab_single_frame(100)
        self.sdk.MV_CC_StartGrabbing.assert_called_once()
        self.sdk.MV_CC_StopGrabbing.assert_not_called()
        self.camera.stop_streaming()
        self.sdk.MV_CC_StopGrabbing.assert_called_once()
        self.assertEqual(self.mode, 0)
        self.assert_restored()

    def test_second_native_start_is_blocked_during_single_grab(self):
        def receive(frame, timeout):
            with self.assertRaisesRegex(CameraError, 'already active'):
                self.camera._start_grabbing(continuous=True)
            return 7

        self.sdk.MV_CC_GetImageBuffer.side_effect = receive
        with self.assertRaisesRegex(CameraError, 'GetImageBuffer'):
            self.camera._grab_single_frame(100)
        self.sdk.MV_CC_StartGrabbing.assert_called_once()
        self.sdk.MV_CC_StopGrabbing.assert_called_once()
        self.assert_restored()

    def test_single_grab_reads_original_pixels_and_restores_overlays(self):
        self.mode = 0

        def receive(frame, timeout):
            self.assertEqual(self.mode, 0)
            first = 57 if self.flags[2] else 23
            frame.pBufAddr = (ctypes.c_ubyte * 2)(first, 0)
            frame.stFrameInfo = SimpleNamespace(
                nWidth=2, nHeight=1, nFrameLen=2, enPixelType=0x01080001,
                fExposureTime=12345 if self.flags[2] else 0)
            return 0

        self.sdk.MV_CC_GetImageBuffer.side_effect = receive
        pixels = self.camera._grab_single_frame(1000, expected_exposure_us=12345)
        np.testing.assert_array_equal(pixels, [[23, 0]])
        self.assert_restored()
        self.sdk.MV_CC_FreeImageBuffer.assert_called_once()

    def test_failure_to_suppress_any_field_prevents_start_and_rolls_back(self):
        self.blocked.add((6, False))
        with self.assertRaisesRegex(CameraError, 'FrameSpecInfo'):
            self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.assert_not_called()
        self.assert_restored()

    def test_failed_native_start_restores_overlays(self):
        self.sdk.MV_CC_StartGrabbing.return_value = 7
        with self.assertRaisesRegex(CameraError, 'StartGrabbing'):
            self.camera.start_streaming()
        self.assert_restored()
        self.assertIn((2, False), self.events)

    def test_failed_worker_start_stops_the_native_grab_and_restores_all_settings(self):
        self.mode = 0
        with patch.object(mvs.threading.Thread, 'start', side_effect=RuntimeError('worker failed')):
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.assert_called_once()
        self.sdk.MV_CC_StopGrabbing.assert_called_once()
        self.assertFalse(self.camera.is_streaming)
        self.assertIsNone(self.camera._thread)
        self.assertEqual(self.mode, 0)
        self.assert_restored()

    def test_failed_worker_start_with_failed_native_stop_requires_retry(self):
        self.sdk.MV_CC_StopGrabbing.side_effect = [7, 0]
        with patch.object(mvs.threading.Thread, 'start', side_effect=RuntimeError('worker failed')):
            with self.assertRaisesRegex(CameraStopError, 'StopGrabbing'):
                self.camera.start_streaming()
        self.assertFalse(any(self.flags.values()))
        with self.assertRaises(CameraStopError):
            self.camera.start_streaming()
        self.camera.stop_streaming()
        self.assert_restored()

    def test_failed_driver_stop_defers_restore_until_confirmed(self):
        self.camera.start_streaming()
        self.sdk.MV_CC_StopGrabbing.side_effect = [7, 0]
        with self.assertRaises(CameraStopError):
            self.camera.stop_streaming()
        self.assertFalse(any(self.flags.values()))
        self.camera.stop_streaming()
        self.assert_restored()

    def test_driver_selector_reset_does_not_redirect_a_restore_write(self):
        self.camera.start_streaming()
        self.selector = 0
        self.camera.stop_streaming()
        self.assert_restored()
        self.assertNotIn((0, True), self.events)

    def test_failed_restore_can_retry_without_a_second_native_stop(self):
        self.camera.start_streaming()
        self.blocked.add((2, True))
        with self.assertRaisesRegex(CameraStopError, 'FrameSpecInfo'):
            self.camera.stop_streaming()
        self.assertEqual(self.selector, 2)
        self.assertTrue(self.flags[6])
        with self.assertRaises(CameraStopError):
            self.camera.start_streaming()
        self.blocked.clear()
        self.camera.stop_streaming()
        self.assert_restored()
        self.sdk.MV_CC_StopGrabbing.assert_called_once()
        self.assertIsNone(self.camera.stop_error)

    def test_ignored_selector_prevents_a_grab_without_damaging_original_flags(self):
        self.camera.set_enum_param = Mock(return_value=True)
        with self.assertRaisesRegex(CameraError, 'FrameSpecInfo'):
            self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.assert_not_called()
        self.assert_restored()
        self.assertIsNone(self.camera.stop_error)

    def test_single_fixed_selector_does_not_need_to_be_writable(self):
        self.original = {2: True}
        self.flags = self.original.copy()
        self.camera.set_enum_param = Mock(return_value=False)
        self.camera.start_streaming()
        self.assertFalse(self.flags[2])
        self.camera.stop_streaming()
        self.assert_restored()
        self.camera.set_enum_param.assert_not_called()

    def test_an_exception_during_start_requires_confirmation_before_reenabling_fields(self):
        self.sdk.MV_CC_StartGrabbing.side_effect = RuntimeError('native start error')
        self.sdk.MV_CC_StopGrabbing.side_effect = [7, 0]
        with self.assertRaises(CameraStopError):
            self.camera.start_streaming()
        self.assertFalse(any(self.flags.values()))
        self.camera.stop_streaming()
        self.assert_restored()

    def test_no_frame_information_support_requires_no_writes(self):
        self.camera.get_enum_param = lambda key: None
        self.camera.start_streaming()
        self.camera.stop_streaming()
        self.assertEqual(self.events, [])

    def test_failure_to_read_a_supported_feature_does_not_skip_its_protection(self):
        def access(name, mode):
            mode.value = 4
            return 0

        self.sdk.MV_XML_GetNodeAccessMode.side_effect = access
        enum = self.camera.get_enum_param
        for node in ('AcquisitionMode', 'FrameSpecInfoSelector'):
            read = lambda name, missing=node: None if name == missing else enum(name)
            with self.subTest(node=node), patch.object(self.camera, 'get_enum_param', read):
                with self.assertRaisesRegex(CameraError, node):
                    self.camera.start_streaming()
                self.sdk.MV_CC_StartGrabbing.assert_not_called()
                self.assert_restored()

    def test_unreadable_switch_rolls_back_other_changes(self):
        self.mode = 0
        self.camera.get_bool_param = lambda key: None if self.selector == 6 else self.flags[self.selector]
        with self.assertRaisesRegex(CameraError, 'FrameSpecInfo'):
            self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.assert_not_called()
        self.assert_restored()
        self.assertEqual(self.mode, 0)

    def test_disabled_overlays_are_never_written(self):
        self.original = dict.fromkeys(self.flags, False)
        self.flags = self.original.copy()
        self.camera.start_streaming()
        self.camera.stop_streaming()
        self.assertEqual(self.events, [])
        self.assert_restored()

    def test_driver_selector_reset_is_restored_even_with_all_overlays_off(self):
        self.original = dict.fromkeys(self.flags, False)
        self.flags = self.original.copy()
        self.camera.start_streaming()
        self.selector = 0
        self.camera.stop_streaming()
        self.assertEqual(self.events, [])
        self.assert_restored()

    def test_live_stream_temporarily_uses_continuous_mode(self):
        self.mode = 0
        self.camera.start_streaming()
        self.assertEqual(self.mode, 2)
        self.camera.stop_streaming()
        self.assertEqual(self.mode, 0)
        self.assert_restored()

    def test_unavailable_continuous_mode_cannot_start_a_broken_stream(self):
        self.mode = 0
        self.reject_modes.add(2)
        with self.assertRaisesRegex(CameraError, 'AcquisitionMode'):
            self.camera.start_streaming()
        self.sdk.MV_CC_StartGrabbing.assert_not_called()
        self.assertEqual(self.mode, 0)
        self.assert_restored()
        self.assertIsNone(self.camera.stop_error)

    def test_restore_mode_even_when_an_overlay_failed_to_restore(self):
        self.mode = 0
        self.camera.start_streaming()
        self.assertEqual(self.mode, 2)
        self.blocked.add((2, True))
        with self.assertRaises(CameraStopError):
            self.camera.stop_streaming()
        self.assertEqual(self.mode, 0)
        self.blocked.clear()
        self.camera.stop_streaming()
        self.assert_restored()

    def test_failed_mode_restore_is_retried_without_changing_other_settings(self):
        self.mode = 0
        self.camera.start_streaming()
        self.reject_modes.add(0)
        with self.assertRaisesRegex(CameraStopError, 'AcquisitionMode'):
            self.camera.stop_streaming()
        self.assert_restored()
        self.events.clear()
        self.reject_modes.clear()
        self.camera.stop_streaming()
        self.assertEqual(self.mode, 0)
        self.assertEqual(self.events, [])
        self.sdk.MV_CC_StopGrabbing.assert_called_once()
