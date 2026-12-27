"""MVS high-bandwidth input codes and the decoded analysis range."""

import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler import camera_hikvision as mvs
from beam_profiler.analysis_service import frame_conversion_warning
from beam_profiler.utils import is_hb_format, is_hb_mono, is_mono_format, max_for_pixel_format


class _SdkRecord(ctypes.Structure):
    """Allow the grab loop to zero its SDK structs without loading the MVS DLL."""
    _fields_ = []


class TestHighBandwidthFormats(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            mvs, create=True, _MVS_AVAILABLE=True, MV_FRAME_OUT=_SdkRecord,
            MV_CC_HB_DECODE_PARAM=_SdkRecord, MV_CC_PIXEL_CONVERT_PARAM_EX=_SdkRecord,
            PixelType_Gvsp_Mono8=0x01080001,
        ))
        self.camera = mvs.HikvisionCamera()
        self.camera._cam = Mock()
        self.camera.get_enum_param = Mock(return_value=None)
        self.camera._cam.MV_CC_FreeImageBuffer.return_value = 0

    def test_signed_frame_and_unsigned_property_codes_use_same_native_range(self):
        # Independent MVS PixelType_header.py values, including packed mono.
        for code, bits in ((0x81080001, 8), (0x81100003, 10), (0x810C0004, 10),
                           (0x81100005, 12), (0x810C0006, 12), (0x81100007, 16)):
            for value in (code, ctypes.c_int32(code).value):
                with self.subTest(value=value):
                    self.assertTrue(is_hb_format(value))
                    self.assertTrue(is_hb_mono(value))
                    self.assertFalse(is_mono_format(value))
                    self.camera.get_pixel_format = Mock(return_value={'value': value})
                    self.assertEqual(self.camera.get_bit_depth(), bits)
                    self.assertEqual(self.camera._get_auto_exposure_max_value(), 2**bits - 1)

    def test_color_codes_require_decode_then_mono8_conversion(self):
        for code in (0x81080008, 0x81080046, 0x81100013, 0x810C002A,
                     0x8210001F, 0x82180014, 0x82200017, 0x82300033, 0x82400051):
            for value in (code, ctypes.c_int32(code).value):
                with self.subTest(value=value):
                    self.assertTrue(is_hb_format(value))
                    self.assertFalse(is_hb_mono(value))
                    self.assertEqual(max_for_pixel_format(value), 255)

    def test_plain_and_non_hb_custom_formats_bypass_hb_decode(self):
        for code in (0x01080001, 0x01100005, 0x02180014, 0x02100005, 0xFFFFFFFF):
            self.assertFalse(is_hb_format(code))
            self.assertFalse(is_hb_mono(code))

    def grab_one(self, code, decoded, *, expect_frame=True, output_code=None):
        def receive(frame, timeout):
            self.camera._exit = True
            frame.pBufAddr = (ctypes.c_ubyte * 1)(0)
            frame.stFrameInfo = SimpleNamespace(
                nWidth=2, nHeight=1, nFrameLen=1, enPixelType=ctypes.c_int32(code).value,
                nFrameNum=1, nDevTimeStampHigh=0, nDevTimeStampLow=0,
                fExposureTime=100, fGain=0, nLostPacket=0)
            return 0

        def decode(params):
            params.nWidth, params.nHeight = 2, 1
            params.enDstPixelType = output_code or (code & 0x7FFFFFFF)
            params.pDstBuf[:len(decoded)] = decoded
            params.nDstBufLen = len(decoded)
            return 0

        sdk = self.camera._cam
        sdk.MV_CC_GetImageBuffer.side_effect = receive
        sdk.MV_CC_HBDecode.side_effect = decode
        self.camera._grab_loop()
        sdk.MV_CC_HBDecode.assert_called_once()
        sdk.MV_CC_FreeImageBuffer.assert_called_once()
        snapshot = self.camera.get_frame_snapshot()
        if not expect_frame:
            self.assertIsNone(snapshot)
            return
        self.assertIsNotNone(snapshot, self.camera.get_acquisition_health().last_error)
        return snapshot

    def test_hb_mono12_preserves_adc_values_without_color_warning(self):
        snapshot = self.grab_one(0x81100005, b'\x00\x04\xff\x0f')
        np.testing.assert_array_equal(snapshot.frame, [[1024, 4095]])
        self.camera._cam.MV_CC_ConvertPixelTypeEx.assert_not_called()
        self.assertFalse(frame_conversion_warning(snapshot.metadata))

    def test_signed_mono_stream_is_released_without_publication_or_conversion(self):
        def receive(frame, timeout):
            self._receive_mono(frame)
            frame.stFrameInfo.enPixelType = 0x01080002
            frame.pBufAddr = (ctypes.c_int8 * 2)(-1, 0)
            return 0

        sdk = self.camera._cam
        sdk.MV_CC_GetImageBuffer.side_effect = receive
        self.camera._grab_loop()
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIn('Mono8_Signed', self.camera.get_acquisition_health().last_error)
        sdk.MV_CC_FreeImageBuffer.assert_called_once()
        sdk.MV_CC_ConvertPixelTypeEx.assert_not_called()

    def test_hb_mono_packed_keeps_native_low_bits_and_signed_frame_code(self):
        self.camera.expect_frame_format(2, 1, 0x810C0006)
        snapshot = self.grab_one(0x810C0006, bytes.fromhex('03 26 03'))
        np.testing.assert_array_equal(snapshot.frame, [[54, 50]])
        self.assertFalse(frame_conversion_warning(snapshot.metadata))
        self.camera._cam.MV_CC_ConvertPixelTypeEx.assert_not_called()

    def test_hb_decoder_must_preserve_the_advertised_adc_range(self):
        self.grab_one(0x810C0004, bytes.fromhex('ff ff ff'), expect_frame=False, output_code=0x010C0006)
        self.assertIn('HB decoder', self.camera.get_acquisition_health().last_error)

    def test_hb_color_cannot_publish_a_misidentified_high_depth_mono_frame(self):
        self.grab_one(0x81080009, b'\x00\x04\xff\x0f', expect_frame=False, output_code=0x01100005)
        self.assertIn('HB decoder', self.camera.get_acquisition_health().last_error)

    def test_truncated_hb_color_data_never_reaches_the_converter(self):
        self.grab_one(0x82180014, bytes(5), expect_frame=False)
        self.camera._cam.MV_CC_ConvertPixelTypeEx.assert_not_called()

    def test_wrong_roi_is_rejected_before_allocating_an_hb_decode_buffer(self):
        self.camera.expect_frame_format(2, 1, 0x81100005)
        frame = SimpleNamespace(
            pBufAddr=(ctypes.c_ubyte * 1)(0),
            stFrameInfo=SimpleNamespace(nWidth=3, nHeight=2, nFrameLen=1, enPixelType=0x81100005))
        with self.assertRaisesRegex(mvs.CameraError, 'ROI shape'):
            self.camera._convert_frame_to_numpy(frame)
        self.camera._cam.MV_CC_HBDecode.assert_not_called()

    def test_extended_dimensions_do_not_wrap_in_pixels_or_metadata(self):
        sdk = self.camera._cam

        def receive(frame, timeout):
            self._receive_mono(frame)
            info = frame.stFrameInfo
            info.nWidth, info.nHeight = width & 0xFFFF, height & 0xFFFF
            info.nExtendWidth, info.nExtendHeight = width, height
            info.nFrameLen = info.nFrameLenEx = width * height
            frame.pBufAddr = (ctypes.c_ubyte * info.nFrameLen)()
            frame.pBufAddr[-1] = 251
            return 0

        sdk.MV_CC_GetImageBuffer.side_effect = receive
        for width, height in ((65537, 1), (1, 65536)):
            with self.subTest(width=width, height=height):
                self.camera.expect_frame_format(width, height, 0x01080001)
                self.camera._exit = False
                self.camera._grab_loop()
                snap = self.camera.get_frame_snapshot()
                self.assertIsNotNone(snap)
                self.assertEqual(snap.frame.shape, (height, width))
                self.assertEqual(snap.frame[-1, -1], 251)
                self.assertEqual((snap.metadata['width'], snap.metadata['height']), (width, height))
        self.assertEqual(sdk.MV_CC_FreeImageBuffer.call_count, 2)

    def test_hb_lengths_cannot_wrap_the_sdk_32_bit_fields(self):
        info = SimpleNamespace(nWidth=1, nHeight=1, nFrameLen=1, enPixelType=0x81100005,
                               nFrameLenEx=2**32 + 1)
        frame = SimpleNamespace(pBufAddr=(ctypes.c_ubyte * 1)(0), stFrameInfo=info)
        with self.assertRaisesRegex(mvs.CameraError, '32-bit'):
            self.camera._convert_frame_to_numpy(frame)
        info.nFrameLenEx = 1
        info.nWidth, info.nHeight = 65535, 65535
        # Do not actually allocate this size even if the guard regresses.
        with patch.object(mvs, 'c_ubyte', object()):
            with self.assertRaisesRegex(mvs.CameraError, '32-bit'):
                self.camera._convert_frame_to_numpy(frame)
        self.camera._cam.MV_CC_HBDecode.assert_not_called()

    def test_hb_bayer_preserves_color_warning(self):
        def convert(params):
            self.assertEqual(params.enSrcPixelType, 0x01080009)
            params.pDstBuffer[:2] = b'\x01\xff'
            params.nDstLen = 2
            return 0

        self.camera._cam.MV_CC_ConvertPixelTypeEx.side_effect = convert
        snapshot = self.grab_one(0x81080009, b'\x01\xff')
        np.testing.assert_array_equal(snapshot.frame, [[1, 255]])
        self.assertTrue(frame_conversion_warning(snapshot.metadata))

    def test_hb_rgba16_has_room_for_all_four_channels(self):
        def convert(params):
            self.assertEqual(params.nSrcDataLen, 16)
            params.pDstBuffer[:2] = b'\x10\xfe'
            params.nDstLen = 2
            return 0

        self.camera._cam.MV_CC_ConvertPixelTypeEx.side_effect = convert
        snapshot = self.grab_one(0x82400064, bytes(16))
        np.testing.assert_array_equal(snapshot.frame, [[16, 254]])
        self.assertTrue(frame_conversion_warning(snapshot.metadata))

    def test_truncated_hb_mono_output_is_not_published(self):
        self.grab_one(0x81100005, bytes(3), expect_frame=False)
        self.camera._cam.MV_CC_ConvertPixelTypeEx.assert_not_called()
        self.assertEqual(self.camera.get_acquisition_health().consecutive_errors, 1)

    def _receive_mono(self, frame, *, lost=0):
        self.camera._exit = True
        frame.pBufAddr = (ctypes.c_ubyte * 2)(21, 42)
        frame.stFrameInfo = SimpleNamespace(
            nWidth=2, nHeight=1, nFrameLen=2, enPixelType=0x01080001, nFrameNum=1,
            nDevTimeStampHigh=0, nDevTimeStampLow=0, fExposureTime=100, fGain=0, nLostPacket=lost)
        return 0

    def test_old_packed_format_cannot_reach_stream_or_automatic_exposure(self):
        def receive(frame, timeout):
            self._receive_mono(frame)
            frame.pBufAddr = (ctypes.c_ubyte * 3)(255, 255, 255)
            frame.stFrameInfo.enPixelType = 0x010C0006
            frame.stFrameInfo.nFrameLen = 3
            return 0

        sdk = self.camera._cam
        sdk.MV_CC_GetImageBuffer.side_effect = receive
        self.camera.expect_frame_format(2, 1, 0x010C0004)
        self.camera._grab_loop()
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIn('pixel type', self.camera.get_acquisition_health().last_error)
        self.camera._opened = True
        self.addCleanup(self.camera.close)
        sdk.MV_CC_StartGrabbing.return_value = sdk.MV_CC_StopGrabbing.return_value = 0
        sdk.MV_CC_CloseDevice.return_value = sdk.MV_CC_DestroyHandle.return_value = 0
        with self.assertRaisesRegex(mvs.CameraError, 'pixel type'):
            self.camera._grab_single_frame(1000)
        self.camera.expect_frame_format(2, 1, 0x010C0006)
        np.testing.assert_array_equal(self.camera._grab_single_frame(1000), [[4095, 4095]])
        self.assertEqual(sdk.MV_CC_FreeImageBuffer.call_count, 3)

    def test_stale_stream_exposure_is_discarded_but_absent_metadata_is_allowed(self):
        sdk = self.camera._cam
        self.camera.expect_frame_format(2, 1, 0x01080001, exposure_us=5000)

        def receive(frame, timeout):
            self._receive_mono(frame)
            frame.stFrameInfo.fExposureTime = exposure
            return 0

        sdk.MV_CC_GetImageBuffer.side_effect = receive
        for exposure in (100, float('nan'), 0, 5000):
            with self.subTest(exposure=exposure):
                self.camera._exit = False
                self.camera._grab_loop()
                snapshot = self.camera.get_frame_snapshot()
                if exposure in (0, 5000):
                    self.assertEqual(snapshot.metadata['exposure'], exposure)
                else:
                    self.assertIsNone(snapshot)
                    self.assertIn('exposure', self.camera.get_acquisition_health().last_error)
        self.assertEqual(sdk.MV_CC_FreeImageBuffer.call_count, 4)

    def test_packet_loss_never_publishes_a_plausible_but_incomplete_frame(self):
        sdk = self.camera._cam
        sdk.MV_CC_GetImageBuffer.side_effect = lambda frame, timeout: self._receive_mono(frame, lost=2)
        for _ in range(3):
            self.camera._exit = False
            self.camera._grab_loop()
        self.assertEqual(sdk.MV_CC_FreeImageBuffer.call_count, 3)
        self.assertIsNone(self.camera.get_frame_snapshot())
        health = self.camera.get_acquisition_health()
        self.assertEqual(health.consecutive_errors, 3)
        self.assertIn('packet', health.last_error)
        sdk.MV_CC_GetImageBuffer.side_effect = lambda frame, timeout: self._receive_mono(frame)
        self.camera._exit = False
        self.camera._grab_loop()
        self.assertEqual(self.camera.get_acquisition_health().consecutive_errors, 0)
        np.testing.assert_array_equal(self.camera.get_frame_snapshot().frame, [[21, 42]])

    def test_auto_exposure_rejects_packet_loss_and_frees_the_buffer(self):
        sdk = self.camera._cam
        self.camera._opened = True
        sdk.MV_CC_StartGrabbing.return_value = sdk.MV_CC_StopGrabbing.return_value = 0
        sdk.MV_CC_CloseDevice.return_value = sdk.MV_CC_DestroyHandle.return_value = 0
        self.addCleanup(self.camera.close)
        sdk.MV_CC_GetImageBuffer.side_effect = lambda frame, timeout: self._receive_mono(frame, lost=1)
        with self.assertRaisesRegex(mvs.CameraError, 'packet'):
            self.camera._grab_single_frame(1000)
        sdk.MV_CC_FreeImageBuffer.assert_called_once()
        sdk.MV_CC_StopGrabbing.assert_called_once()

    def test_buffer_release_failure_cannot_report_a_healthy_stream(self):
        sdk = self.camera._cam

        def receive(frame, timeout):
            self._receive_mono(frame)
            self.camera._exit = sdk.MV_CC_GetImageBuffer.call_count > 1
            return 0

        sdk.MV_CC_GetImageBuffer.side_effect = receive
        sdk.MV_CC_FreeImageBuffer.return_value = 7
        self.camera._grab_loop()
        sdk.MV_CC_GetImageBuffer.assert_called_once()
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIn('FreeImageBuffer', self.camera.get_acquisition_health().last_error)

    def test_waiting_for_long_exposure_does_not_count_as_repeated_driver_failure(self):
        sdk = self.camera._cam
        for code in (mvs.MV_E_NODATA, ctypes.c_int32(mvs.MV_E_NODATA).value):
            sdk.MV_CC_GetImageBuffer.return_value = code
            for _ in range(3):
                self.camera._grab_stream_frame(_SdkRecord())
        self.assertEqual(self.camera.get_acquisition_health().consecutive_errors, 0)
        sdk.MV_CC_FreeImageBuffer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
