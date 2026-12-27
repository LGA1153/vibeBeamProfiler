import unittest
from ctypes import POINTER, Structure, c_float, c_ubyte, cast
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler import camera_hikvision as mvs
from beam_profiler._camera_base import BaseCamera, CameraError
from beam_profiler.auto_exposure import (
    AutoExposureStatus,
    auto_exposure_timeout_ms,
    run_auto_exposure,
)
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_photometrics import PhotometricsCamera
from beam_profiler.utils import (
    HB_MONO8,
    HB_MONO10,
    HB_MONO10_PACKED,
    HB_MONO12,
    HB_MONO12_PACKED,
    HB_MONO16,
    max_for_pixel_format,
)


def frame_with_peak(peak, *, median=0.0, shape=(10, 10)):
    frame = np.full(shape, median, dtype=np.float32)
    frame[0, 0] = peak
    return frame


class SimulatedExposureSystem:
    def __init__(
        self,
        exposure_us,
        frame_for_exposure,
        *,
        quantize=None,
        capture_failures=0,
        reject_writes=False,
    ):
        self.exposure_us = float(exposure_us)
        self.frame_for_exposure = frame_for_exposure
        self.quantize = quantize
        self.capture_failures = capture_failures
        self.reject_writes = reject_writes
        self.capture_calls = []
        self.write_calls = []

    def capture(self, expected_exposure_us, timeout_ms):
        self.capture_calls.append((expected_exposure_us, timeout_ms))
        if self.capture_failures:
            self.capture_failures -= 1
            raise TimeoutError("simulated capture timeout")
        return self.frame_for_exposure(self.exposure_us)

    def apply(self, requested_exposure_us):
        self.write_calls.append(float(requested_exposure_us))
        if self.reject_writes:
            raise CameraError("simulated SDK write rejection")
        actual = float(requested_exposure_us)
        if self.quantize is not None:
            actual = float(self.quantize(actual))
        self.exposure_us = actual
        return actual


def run_simulated(
    system,
    *,
    limits=(44.0, 830_000.0),
    max_iterations=16,
):
    return run_auto_exposure(
        initial_exposure_us=system.exposure_us,
        exposure_limits=limits,
        max_value=255.0,
        capture_frame=system.capture,
        apply_exposure=system.apply,
        max_iterations=max_iterations,
    )


class TestAutoExposureController(unittest.TestCase):
    def test_stop_during_full_frame_signal_check_restores_initial_exposure(self):
        cancel = Event()
        system = SimulatedExposureSystem(1000, lambda _: frame_with_peak(100))

        def median(frame):
            cancel.set()
            return 1.0

        with patch('beam_profiler.auto_exposure.np.median', side_effect=median):
            result = run_auto_exposure(
                initial_exposure_us=1000, exposure_limits=(100, 1800), max_value=255,
                capture_frame=system.capture, apply_exposure=system.apply, cancel=cancel)
        self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
        self.assertEqual(result.exposure_us, 1000)
        self.assertEqual(system.write_calls, [1800, 1000])

    def test_stop_during_best_exposure_write_restores_initial_exposure(self):
        cancel = Event()
        peaks = iter((100, 210, 255))
        system = SimulatedExposureSystem(1000, lambda _: frame_with_peak(next(peaks)))

        def apply(request):
            actual = system.apply(request)
            if len(system.write_calls) == 3:
                cancel.set()
            return actual

        result = run_auto_exposure(
            initial_exposure_us=1000, exposure_limits=(100, 50000), max_value=255,
            capture_frame=system.capture, apply_exposure=apply, max_iterations=3, cancel=cancel)
        self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
        self.assertEqual(result.exposure_us, 1000)
        self.assertEqual(system.write_calls[-2:], [2295, 1000])
        self.assertEqual(len(system.capture_calls), 3)

    def test_stop_during_write_skips_further_rounding_attempts(self):
        for actual in (2000, 3000, 4000):
            with self.subTest(actual=actual):
                cancel = Event()
                writes = []

                def apply(request):
                    writes.append(request)
                    cancel.set()
                    return actual if len(writes) == 1 else request

                result = run_auto_exposure(
                    initial_exposure_us=2000, exposure_limits=(1000, 8000),
                    max_value=255, capture_frame=lambda *_: frame_with_peak(160),
                    apply_exposure=apply, cancel=cancel)
                self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
                self.assertEqual(result.exposure_us, 2000)
                self.assertEqual(writes[1:], [] if actual == 2000 else [2000])

    def test_cancelled_second_trial_reports_a_failed_restore(self):
        cancel = Event()

        def capture(exposure):
            if exposure != 5000:
                cancel.set()
                system.reject_writes = True
            return frame_with_peak(100)

        system = SimulatedExposureSystem(5000, capture)
        result = run_auto_exposure(initial_exposure_us=5000, exposure_limits=(44, 830000),
                                   max_value=255, capture_frame=system.capture,
                                   apply_exposure=system.apply, cancel=cancel)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertIn('cancelled', result.detail)
        self.assertIn('restore failed', result.detail)
        self.assertEqual(result.exposure_us, system.exposure_us)
        self.assertNotEqual(result.exposure_us, 5000)

    def test_nonfinite_samples_never_drive_an_exposure_write(self):
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                pixels = frame_with_peak(230)
                pixels[-1, -1] = invalid
                system = SimulatedExposureSystem(1000, lambda _: pixels)
                result = run_simulated(system)
                self.assertEqual(result.status, AutoExposureStatus.CAPTURE_FAILED)
                self.assertEqual(result.exposure_us, 1000)
                self.assertEqual(len(system.capture_calls), 2)
                self.assertEqual(system.write_calls, [])

    def test_invalid_exposure_readback_stops_before_another_capture(self):
        for invalid in (np.nan, np.inf, 0.0, -1, 43.0, 3_000_000.0):
            with self.subTest(invalid=invalid):
                system = SimulatedExposureSystem(
                    1000, lambda _: frame_with_peak(100),
                    quantize=lambda value: invalid if value != 1000 else value)
                result = run_simulated(system)
                self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
                self.assertEqual(len(system.capture_calls), 1)
                self.assertEqual(result.exposure_us, 1000)
                self.assertEqual(system.exposure_us, 1000)

    def test_invalid_initial_readback_cannot_be_clamped_to_a_fictitious_exposure(self):
        system = SimulatedExposureSystem(42, lambda _: frame_with_peak(230))
        with self.assertRaisesRegex(ValueError, 'outside'):
            run_simulated(system)
        self.assertFalse(system.capture_calls)
        self.assertFalse(system.write_calls)

    def test_unreported_step_is_checked_against_the_steady_light_estimate_before_capture(self):
        for initial, peak, expected, status in (
            (2000, 160, [2000, 3000], AutoExposureStatus.CONVERGED),
            (2000, 170, [2000], AutoExposureStatus.RESOLUTION_LIMIT),
            (3000, 170, [3000, 1000, 2000], AutoExposureStatus.RESOLUTION_LIMIT),
        ):
            with self.subTest(initial=initial, peak=peak):
                system = SimulatedExposureSystem(
                    initial, lambda t: frame_with_peak(min(255, peak * t / 2000)),
                    quantize=lambda t: round(t / 1000) * 1000)
                result = run_simulated(system, limits=(1000, 20000))
                self.assertEqual([t for t, _ in system.capture_calls], expected)
                self.assertEqual(result.status, status)
                self.assertEqual(result.exposure_us, expected[-1])
                self.assertEqual(result.exposure_us, system.exposure_us)
                self.assertEqual(result.peak_value, peak * expected[-1] / 2000)

    def test_unchanged_lower_readback_does_not_restore_clipped_starting_exposure(self):
        system = SimulatedExposureSystem(
            2000, lambda t: frame_with_peak(min(255, 154 * t / 1000)),
            quantize=lambda t: round(t / 1000) * 1000)
        result = run_simulated(system, limits=(1000, 20000))
        self.assertEqual(result.status, AutoExposureStatus.RESOLUTION_LIMIT)
        self.assertEqual((system.exposure_us, result.peak_value), (1000, 154))
        self.assertEqual([t for t, _ in system.capture_calls], [2000, 1000])

    def test_rounded_exposure_cannot_cycle_back_to_a_known_bright_setting(self):
        system = SimulatedExposureSystem(
            1000, lambda t: frame_with_peak(min(255, int(34.75 * t / 1000))),
            quantize=lambda t: round(t / 1000) * 1000)
        result = run_simulated(system, limits=(1000, 20000))
        self.assertEqual(result.status, AutoExposureStatus.RESOLUTION_LIMIT)
        self.assertEqual((system.exposure_us, result.peak_value), (6000, 208))
        self.assertEqual([t for t, _ in system.capture_calls].count(7000), 1)

    def test_ignored_rollback_cannot_report_original_exposure_restored(self):
        system = SimulatedExposureSystem(
            1000, lambda _: frame_with_peak(0),
            quantize=lambda value: 830000 if value == 1000 else value)
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertIn('restore failed', result.detail)
        self.assertEqual(result.exposure_us, system.exposure_us)
        self.assertEqual(result.exposure_us, 830000)
        self.assertIsNone(result.peak_value)

    def test_failed_second_write_does_not_attach_a_trial_peak_to_the_original_setting(self):
        system = SimulatedExposureSystem(1000, lambda t: frame_with_peak(min(t // 100, 180)))
        apply = system.apply

        def write(exposure):
            if system.write_calls and exposure != 1000:
                raise CameraError('second write failed')
            return apply(exposure)

        system.apply = write
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertEqual(result.exposure_us, 1000)
        self.assertEqual(len(system.capture_calls), 2)
        self.assertIsNone(result.peak_value)

    def test_unverified_best_exposure_cannot_reuse_an_earlier_peak(self):
        peaks = iter((244.0, 255.0))
        system = SimulatedExposureSystem(1000, lambda _: frame_with_peak(next(peaks)))
        system.quantize = lambda value: system.exposure_us if value == 1000 else value
        result = run_simulated(system, max_iterations=2)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertIn('best measured exposure', result.detail)
        self.assertEqual(result.exposure_us, system.exposure_us)
        self.assertIsNone(result.peak_value)

    def test_one_microsecond_from_a_limit_is_still_a_distinct_tick(self):
        for initial, expected, count in (
            (1_000_000, 1_000_001, 217),
            (1_000_001, 1_000_000, 243),
        ):
            with self.subTest(initial=initial):
                system = SimulatedExposureSystem(
                    initial, lambda t: frame_with_peak(int(t) * count // 1_000_001))
                result = run_auto_exposure(
                    initial_exposure_us=initial, exposure_limits=(1_000_000, 1_000_001),
                    exposure_step_us=1, max_value=255, capture_frame=system.capture,
                    apply_exposure=system.apply)
                self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
                self.assertEqual(result.exposure_us, expected)
                self.assertEqual([t for t, _ in system.capture_calls], [initial, expected])

    def test_cancel_restore_one_tick_off_cannot_report_a_successful_rollback(self):
        cancel = Event()

        def capture(t):
            if t != 1_000_000:
                cancel.set()
            return frame_with_peak(100)

        system = SimulatedExposureSystem(
            1_000_000, capture,
            quantize=lambda t: 1_000_001 if t == 1_000_000 else t)
        result = run_auto_exposure(
            initial_exposure_us=system.exposure_us, exposure_limits=(1, 5_000_000),
            exposure_step_us=1, max_value=255, capture_frame=system.capture,
            apply_exposure=system.apply, cancel=cancel)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertIn("restore failed", result.detail)
        self.assertEqual(result.exposure_us, 1_000_001)

    def test_success_band_includes_85_90_and_95_percent(self):
        for peak in (0.85 * 255.0, 0.90 * 255.0, 0.95 * 255.0):
            with self.subTest(peak=peak):
                system = SimulatedExposureSystem(
                    1000.0,
                    lambda _exposure, value=peak: frame_with_peak(value),
                )
                result = run_simulated(system)
                self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
                self.assertEqual(result.exposure_us, 1000.0)
                self.assertEqual(result.iterations, 1)
                self.assertEqual(system.write_calls, [])

    def test_long_exposure_timeout_retries_with_dynamic_timeout(self):
        system = SimulatedExposureSystem(
            830_000.0,
            lambda _exposure: frame_with_peak(230.0),
            capture_failures=1,
        )
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
        self.assertEqual(len(system.capture_calls), 2)
        self.assertEqual(
            [timeout for _exposure, timeout in system.capture_calls],
            [2830, 2830],
        )

    def test_repeated_capture_failure_restores_original_exposure(self):
        system = SimulatedExposureSystem(
            830_000.0,
            lambda _exposure: frame_with_peak(255.0),
        )

        def capture(expected_exposure_us, timeout_ms):
            if len(system.capture_calls) >= 1:
                system.capture_calls.append((expected_exposure_us, timeout_ms))
                raise TimeoutError("simulated capture timeout")
            system.capture_calls.append((expected_exposure_us, timeout_ms))
            return frame_with_peak(255.0)

        system.capture = capture
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.CAPTURE_FAILED)
        self.assertEqual(result.exposure_us, 830_000.0)
        self.assertEqual(system.exposure_us, 830_000.0)
        self.assertIn(830_000.0, system.write_calls)

    def test_all_black_at_max_is_no_signal_and_restores_original(self):
        system = SimulatedExposureSystem(
            100.0,
            lambda _exposure: np.zeros((10, 10), dtype=np.float32),
        )
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.NO_SIGNAL)
        self.assertEqual(result.peak_value, 0)
        self.assertEqual(result.exposure_us, 100.0)
        self.assertEqual(system.exposure_us, 100.0)
        measured_exposures = [
            round(exposure)
            for exposure, _timeout in system.capture_calls
        ]
        self.assertEqual(measured_exposures, [100, 5000, 250000, 830000])

    def test_meaningful_weak_signal_at_max_retains_maximum(self):
        system = SimulatedExposureSystem(
            830_000.0,
            lambda _exposure: frame_with_peak(100.0, median=10.0),
        )
        result = run_simulated(system)
        self.assertEqual(
            result.status,
            AutoExposureStatus.TOO_DIM_AT_MAXIMUM,
        )
        self.assertEqual(result.exposure_us, 830_000.0)

    def test_saturation_at_minimum_retains_minimum(self):
        system = SimulatedExposureSystem(
            44.0,
            lambda _exposure: frame_with_peak(255.0),
        )
        result = run_simulated(system)
        self.assertEqual(
            result.status,
            AutoExposureStatus.TOO_BRIGHT_AT_MINIMUM,
        )
        self.assertEqual(result.exposure_us, 44.0)

    def test_tiny_saturated_spot_converges_from_maximum(self):
        target_exposure = 1000.0

        def response(exposure_us):
            peak = min(255.0, 0.90 * 255.0 * exposure_us / target_exposure)
            return frame_with_peak(peak, shape=(100, 100))

        system = SimulatedExposureSystem(830_000.0, response)
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
        self.assertLessEqual(result.iterations, 16)
        self.assertIn(
            result.exposure_us,
            [exposure for exposure, _timeout in system.capture_calls],
        )
        self.assertGreaterEqual(result.peak_fraction, 0.85)
        self.assertLessEqual(result.peak_fraction, 0.95)

    def test_write_rejection_is_reported_without_changing_hardware(self):
        system = SimulatedExposureSystem(
            1000.0,
            lambda _exposure: frame_with_peak(100.0),
            reject_writes=True,
        )
        result = run_simulated(system)
        self.assertEqual(
            result.status,
            AutoExposureStatus.EXPOSURE_WRITE_FAILED,
        )
        self.assertEqual(result.exposure_us, 1000.0)
        self.assertEqual(system.exposure_us, 1000.0)
        self.assertIn("write failed", result.detail)

    def test_first_write_readback_failure_rolls_back_a_partial_write(self):
        system = SimulatedExposureSystem(1000.0, lambda _: frame_with_peak(100.0))
        write = system.apply

        def partial_write(exposure_us):
            applied = write(exposure_us)
            if len(system.write_calls) == 1:
                raise CameraError("readback failed after applying exposure")
            return applied

        system.apply = partial_write
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertEqual(system.exposure_us, 1000.0)
        self.assertEqual(result.exposure_us, system.exposure_us)
        self.assertEqual(len(system.write_calls), 2)
        self.assertIn("readback failed", result.detail)

    def test_quantized_hardware_exposure_is_used_for_next_frame(self):
        def quantize(value):
            return round(value / 100.0) * 100.0

        def response(exposure_us):
            return frame_with_peak(min(255.0, exposure_us * 0.1))

        system = SimulatedExposureSystem(
            1000.0,
            response,
            quantize=quantize,
        )
        result = run_simulated(system)
        self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
        self.assertEqual(result.exposure_us, 2300.0)
        self.assertEqual(system.capture_calls[-1][0], 2300.0)

    def test_iteration_limit_restores_best_measured_exposure(self):
        peaks = iter((244.0, 255.0))

        system = SimulatedExposureSystem(
            1000.0,
            lambda _exposure: frame_with_peak(next(peaks)),
        )
        result = run_simulated(system, max_iterations=2)
        self.assertEqual(result.status, AutoExposureStatus.ITERATION_LIMIT)
        self.assertEqual(result.exposure_us, 1000.0)
        self.assertEqual(system.exposure_us, 1000.0)
        self.assertEqual(result.peak_value, 244.0)

    def test_saturated_frame_loses_to_a_measured_lower_peak_at_iteration_limit(self):
        peaks = iter((170, 255))
        system = SimulatedExposureSystem(2000, lambda _: frame_with_peak(next(peaks)))
        result = run_simulated(system, max_iterations=2)
        self.assertEqual(result.status, AutoExposureStatus.ITERATION_LIMIT)
        self.assertEqual(system.exposure_us, 2000)
        self.assertEqual(result.peak_value, 170)

    def test_low_integer_adc_peak_leaves_room_for_quantization(self):
        for step in (None, 1000):
            with self.subTest(step=step):
                trials = []

                def response(exposure):
                    # The first 5-count reading can be almost 6 counts before
                    # integer conversion. A direct 46x increase would saturate.
                    peak = min(255, int(5.75 * exposure / 1000))
                    trials.append(peak)
                    return frame_with_peak(peak)

                system = SimulatedExposureSystem(1000, response)
                result = run_auto_exposure(
                    initial_exposure_us=1000, exposure_limits=(1000, 256000),
                    max_value=255, capture_frame=system.capture, apply_exposure=system.apply,
                    exposure_step_us=step)
                self.assertTrue(result.converged)
                self.assertNotIn(255, trials)

    def test_timeout_formula_covers_830_ms_exposure(self):
        self.assertEqual(auto_exposure_timeout_ms(830_000.0), 2830)
        self.assertEqual(auto_exposure_timeout_ms(44.0), 2001)


class TestHighBandwidthPixelFullScale(unittest.TestCase):
    def test_hb_mono_formats_use_decoded_bit_depth(self):
        expected = {
            HB_MONO8: 255,
            HB_MONO10: 1023,
            HB_MONO10_PACKED: 1023,
            HB_MONO12: 4095,
            HB_MONO12_PACKED: 4095,
            HB_MONO16: 65535,
        }
        for pixel_format, maximum in expected.items():
            with self.subTest(pixel_format=hex(pixel_format)):
                self.assertEqual(
                    max_for_pixel_format(pixel_format),
                    maximum,
                )


class TestSharedBackendController(unittest.TestCase):
    def test_mismatched_single_frame_size_retries_without_driving_exposure(self):
        camera = BaseCamera()
        camera.expect_frame_format(64, 48)
        camera.get_exposure = Mock(return_value=5000)
        camera._get_auto_exposure_max_value = Mock(return_value=255)
        camera.set_exposure = Mock()
        camera._grab_single_frame = Mock(return_value=frame_with_peak(230, shape=(32, 32)))
        result = camera.auto_exposure()
        self.assertEqual(result.status, AutoExposureStatus.CAPTURE_FAILED)
        self.assertIn('ROI', result.detail)
        self.assertEqual(camera._grab_single_frame.call_count, 2)
        camera.set_exposure.assert_not_called()
        camera._grab_single_frame.side_effect = [frame_with_peak(255), frame_with_peak(230, shape=(48, 64))]
        self.assertTrue(camera.auto_exposure().converged)
        camera.set_exposure.assert_not_called()

    def test_both_backends_use_base_auto_exposure_controller(self):
        self.assertNotIn("auto_exposure", HikvisionCamera.__dict__)
        self.assertNotIn("auto_exposure", PhotometricsCamera.__dict__)
        self.assertIs(
            HikvisionCamera.auto_exposure,
            BaseCamera.auto_exposure,
        )
        self.assertIs(
            PhotometricsCamera.auto_exposure,
            BaseCamera.auto_exposure,
        )

    def test_shared_controller_restores_streaming(self):
        class FakeCamera(BaseCamera):
            def __init__(self):
                super().__init__()
                self._opened = True
                self._streaming = True
                self.exposure = 1000.0
                self.stop_calls = 0
                self.start_calls = 0

            def stop_streaming(self):
                self.stop_calls += 1
                self._streaming = False

            def start_streaming(self):
                self.start_calls += 1
                self._streaming = True

            def get_exposure(self):
                return self.exposure

            def set_exposure(self, exposure_us):
                self.exposure = float(exposure_us)
                return self.exposure

            def get_exposure_limits(self):
                return 44.0, 830_000.0

            def _get_auto_exposure_max_value(self):
                return 255.0

            def _grab_single_frame(
                self,
                timeout_ms,
                expected_exposure_us=None,
                *,
                cancel=None,
            ):
                return frame_with_peak(230.0)

        camera = FakeCamera()
        result = camera.auto_exposure()
        self.assertEqual(result.status, AutoExposureStatus.CONVERGED)
        self.assertEqual(camera.stop_calls, 1)
        self.assertEqual(camera.start_calls, 1)
        self.assertTrue(camera.is_streaming)


class FakeHikvisionSdk:
    def __init__(self, *, set_result=0, exposure=1000.0):
        self.set_result = set_result
        self.exposure = exposure
        self.calls = []

    def MV_CC_SetFloatValue(self, name, value):
        self.calls.append((name, value))
        if self.set_result == 0:
            self.exposure = float(value)
        return self.set_result

    def MV_CC_CloseDevice(self):
        return 0

    def MV_CC_DestroyHandle(self):
        return 0


class FakeFrameInfo(Structure):
    _fields_ = [('fExposureTime', c_float)]


class FakeFrameOut(Structure):
    _fields_ = [('pBufAddr', POINTER(c_ubyte)), ('stFrameInfo', FakeFrameInfo)]


class FakeHikvisionGrabSdk:
    def __init__(self, *, exposure_us=830_000.0, get_result=0):
        self.exposure_us = exposure_us
        self.get_result = get_result
        self.start_calls = 0
        self.get_timeouts = []
        self.free_calls = 0
        self.stop_calls = 0
        self.buffer = (c_ubyte * 1)(0)

    def MV_CC_StartGrabbing(self):
        self.start_calls += 1
        return 0

    def MV_CC_GetImageBuffer(self, frame, timeout_ms):
        self.get_timeouts.append(timeout_ms)
        if self.get_result != 0:
            return self.get_result
        frame.pBufAddr = cast(self.buffer, POINTER(c_ubyte))
        frame.stFrameInfo.fExposureTime = self.exposure_us
        return 0

    def MV_CC_FreeImageBuffer(self, _frame):
        self.free_calls += 1
        return 0

    def MV_CC_StopGrabbing(self):
        self.stop_calls += 1
        return 0

    def MV_CC_CloseDevice(self):
        return 0

    def MV_CC_DestroyHandle(self):
        return 0


class TestHikvisionExposureAdapter(unittest.TestCase):
    def setUp(self):
        if not HikvisionCamera.is_sdk_available():
            self.enterContext(patch.multiple(
                mvs, create=True, MV_EXPOSURE_AUTO_MODE_OFF=0, MV_GAIN_MODE_OFF=0,
                MV_FRAME_OUT=FakeFrameOut,
            ))

    def make_camera(self, sdk):
        camera = HikvisionCamera.__new__(HikvisionCamera)
        BaseCamera.__init__(camera)
        camera._cam = sdk
        camera._opened = True
        camera._exposure_us = 1000.0
        camera.get_enum_param = Mock(return_value=None)
        camera._disable_auto_feature = Mock()
        camera.get_float_param = Mock(
            side_effect=lambda name: (
                sdk.exposure if name == "ExposureTime" else None
            )
        )
        return camera

    def test_set_exposure_returns_hardware_readback(self):
        sdk = FakeHikvisionSdk(exposure=1000.0)
        camera = self.make_camera(sdk)
        actual = camera.set_exposure(1234.5)
        self.assertEqual(actual, 1234.5)
        self.assertEqual(camera._exposure_us, 1234.5)
        camera._disable_auto_feature.assert_called_once_with(
            "ExposureAuto",
            0,
        )

    def test_set_exposure_rejection_preserves_cached_value(self):
        sdk = FakeHikvisionSdk(set_result=0x80000100, exposure=1000.0)
        camera = self.make_camera(sdk)
        with self.assertRaisesRegex(CameraError, "0x80000100"):
            camera.set_exposure(2000.0)
        self.assertEqual(camera._exposure_us, 1000.0)

    def test_set_gain_disables_gain_auto(self):
        sdk = FakeHikvisionSdk(exposure=1000.0)
        camera = self.make_camera(sdk)
        camera._gain_db = 0.0
        camera.get_float_param = Mock(return_value=3.0)
        actual = camera.set_gain(3.0)
        self.assertEqual(actual, 3.0)
        camera._disable_auto_feature.assert_called_once_with("GainAuto", 0)

    def test_single_frame_uses_timeout_and_balances_sdk_calls(self):
        sdk = FakeHikvisionGrabSdk()
        camera = self.make_camera(sdk)
        expected = np.ones((2, 2), dtype=np.float32)
        camera._convert_frame_to_numpy = Mock(return_value=expected)
        frame = camera._grab_single_frame(
            timeout_ms=2830,
            expected_exposure_us=830_000.0,
        )
        np.testing.assert_array_equal(frame, expected)
        self.assertEqual(sdk.start_calls, 1)
        self.assertEqual(sdk.get_timeouts, [2830])
        self.assertEqual(sdk.free_calls, 1)
        self.assertEqual(sdk.stop_calls, 1)

    def test_single_frame_rejects_stale_exposure_metadata(self):
        sdk = FakeHikvisionGrabSdk(exposure_us=1000.0)
        camera = self.make_camera(sdk)
        camera._convert_frame_to_numpy = Mock(
            return_value=np.ones((2, 2), dtype=np.float32)
        )
        with self.assertRaisesRegex(CameraError, "does not match"):
            camera._grab_single_frame(
                timeout_ms=2830,
                expected_exposure_us=830_000.0,
            )
        self.assertEqual(sdk.free_calls, 1)
        self.assertEqual(sdk.stop_calls, 1)

    def test_cancellable_grab_keeps_the_same_buffer_wait_budget(self):
        sdk = FakeHikvisionGrabSdk(get_result=mvs.MV_E_NODATA)
        camera = self.make_camera(sdk)
        with self.assertRaisesRegex(CameraError, '2830 ms'):
            camera._grab_single_frame(2830, cancel=Event())
        self.assertEqual(sum(sdk.get_timeouts), 2830)
        self.assertLessEqual(max(sdk.get_timeouts), 250)
        self.assertEqual((sdk.start_calls, sdk.stop_calls, sdk.free_calls), (1, 1, 0))

    def test_cancelled_mvs_grab_frees_a_received_buffer_before_stop(self):
        for code in (mvs.MV_E_NODATA, 0):
            with self.subTest(code=code):
                cancel = Event()
                sdk = FakeHikvisionGrabSdk(get_result=code)
                camera = self.make_camera(sdk)
                original = sdk.MV_CC_GetImageBuffer

                def receive(frame, timeout):
                    cancel.set()
                    return original(frame, timeout)

                sdk.MV_CC_GetImageBuffer = receive
                camera._convert_frame_to_numpy = Mock()
                with self.assertRaisesRegex(CameraError, 'cancelled'):
                    camera._grab_single_frame(2830, cancel=cancel)
                camera._convert_frame_to_numpy.assert_not_called()
                self.assertEqual(sdk.get_timeouts, [250])
                self.assertEqual(sdk.free_calls, int(code == 0))
                self.assertEqual((sdk.start_calls, sdk.stop_calls), (1, 1))


if __name__ == "__main__":
    unittest.main()
