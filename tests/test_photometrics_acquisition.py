"""PVCAM units and non-circular sequence boundaries, without a native driver."""

from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler import camera_photometrics as pvcam
from beam_profiler._camera_base import CameraError
from beam_profiler.auto_exposure import AutoExposureStatus
from tests.test_camera_identity import PhotometricsHandle


class TestPhotometricsAcquisition(unittest.TestCase):
    def setUp(self):
        self.handle = PhotometricsHandle()
        self.handle.sensor_size = (2048, 2048)
        self.handle.rois = [SimpleNamespace(shape=(2048, 2048), s1=0, p1=0)]
        sdk = Mock()
        sdk.get_available_camera_names.return_value = ['PVC-0']
        sdk.select_camera.return_value = self.handle
        constants = SimpleNamespace(EXP_RES_ONE_MILLISEC=0, EXP_RES_ONE_MICROSEC=1,
                                    EXP_RES_ONE_SEC=2, PARAM_EXPOSURE_TIME=5, ATTR_MIN=1, ATTR_MAX=2)
        self.enterContext(patch.multiple(pvcam, _PVCAM_AVAILABLE=True, _PyVCAMCamera=sdk,
                                         _const=constants))
        self.camera = pvcam.PhotometricsCamera()
        self.addCleanup(self.camera.close)

    def test_initial_zero_exposure_reports_one_tick_used_for_capture(self):
        # PyVCAM 2.3.2 initializes exp_time to 0 for a newly selected camera.
        self.handle.exp_time = 0
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 1000)
        self.assertEqual(self.camera.get_status().exposure_us, 1000)
        self.assertEqual(self.camera._to_pvcam_exp(), 1)

    def test_initial_zero_exposure_uses_the_camera_minimum_if_above_one_tick(self):
        self.handle.exp_time = 0
        self.handle.get_param = lambda key, attr: 4 if attr == 1 else 10000
        self.camera.open()
        self.assertEqual(self.camera.get_status().exposure_us, 4000)
        self.assertEqual(self.camera._to_pvcam_exp(), 4)
        self.handle.start_seq = Mock()
        self.handle.finish = Mock()
        self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
        self.camera._grab_single_frame(timeout_ms=2300)
        self.assertEqual(self.handle.start_seq.call_args.kwargs['exp_time'], 4)

    def test_readback_and_writes_use_the_current_resolution_after_readout_change(self):
        self.handle.exp_res = 0
        self.handle.exp_time = 5
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 5000)
        self.camera.set_readout_config(speed_index=2)
        self.handle.exp_res = 1
        self.assertEqual(self.camera.get_status().exposure_us, 5)
        self.handle.exp_res = 0
        self.assertEqual(self.camera.set_exposure(4500), 4000)
        self.assertEqual(self.handle.exp_time, 4)

    def test_units_are_read_without_changing_resolution(self):
        for resolution, tick in ((0, 1000), (1, 1), (2, 1000000)):
            with self.subTest(resolution=resolution):
                self.handle.exp_res = resolution
                self.handle.exp_time = 5
                self.camera.open()
                self.assertEqual(self.camera.get_exposure(), 5 * tick)
                self.handle.get_param = lambda key, attr: 0 if attr == 1 else 10000
                self.assertEqual(self.camera.get_exposure_limits(), (tick, 10000 * tick))
                self.assertEqual(self.camera.set_exposure(9.5 * tick), 9 * tick)
                self.assertEqual(self.handle.exp_time, 9)
                self.assertEqual(self.handle.exp_res, resolution)
                self.camera.close()

    def test_missing_optional_readout_labels_do_not_reduce_the_adc_range(self):
        self.camera.open()
        self.handle.pix_time = None
        self.assertEqual(self.camera.get_status().bit_depth, 16)
        readout = self.camera.get_readout_config()
        self.assertEqual((readout['port'], readout['speed_index'], readout['gain_index']), (0, 1, 1))
        self.handle.bit_depth_host = 0
        with self.assertRaises(CameraError):
            self.camera._get_auto_exposure_max_value()

    def test_auto_exposure_can_increase_by_one_coarse_tick(self):
        self.handle.exp_time = 2
        self.handle.exp_res = 0
        self.handle.bit_depth_host = 8
        self.camera.open()
        self.camera._grab_single_frame = Mock(
            side_effect=lambda **_: np.full((10, 10), self.handle.exp_time * 80, np.float32))
        # At 2 ms the peak is 160. The target estimate of 2.87 ms needs 3 ticks.
        result = self.camera.auto_exposure()
        self.assertTrue(result.converged, result.detail)
        self.assertEqual(result.exposure_us, 3000)
        self.assertEqual(self.handle.exp_time, 3)
        self.assertEqual(self.handle.exp_res, 0)

    def test_auto_exposure_skips_a_tick_predicted_to_overshoot(self):
        self.handle.exp_time = 2
        self.handle.exp_res = 0
        self.handle.bit_depth_host = 8
        self.camera.open()
        self.camera._grab_single_frame = Mock(
            side_effect=lambda **_: np.full((10, 10), self.handle.exp_time * 85, np.float32))
        result = self.camera.auto_exposure()
        self.assertEqual(result.status, AutoExposureStatus.RESOLUTION_LIMIT)
        self.assertEqual(result.exposure_us, 2000)
        self.assertEqual(result.peak_value, 170)
        self.assertEqual(self.handle.exp_time, 2)
        self.camera._grab_single_frame.assert_called_once()

    def test_auto_exposure_backs_off_after_unexpected_saturation(self):
        self.handle.exp_time = 2
        self.handle.exp_res = 0
        self.handle.bit_depth_host = 8
        self.camera.open()
        trials = []

        def grab(**kwargs):
            ticks = self.handle.exp_time
            trials.append(ticks)
            return np.full((10, 10), 255 if ticks >= 3 else 80 * ticks, np.float32)

        self.camera._grab_single_frame = grab
        result = self.camera.auto_exposure()
        self.assertEqual(result.status, AutoExposureStatus.RESOLUTION_LIMIT)
        self.assertEqual(trials, [2, 3, 2])
        self.assertEqual(result.exposure_us, 2000)
        self.assertEqual(result.peak_value, 160)
        self.assertEqual(self.handle.exp_time, 2)

    def test_sudden_light_increase_can_also_saturate_the_previous_tick(self):
        self.handle.exp_time = 2
        self.handle.exp_res = 0
        self.handle.bit_depth_host = 8
        self.camera.open()
        trials = []

        def grab(**kwargs):
            rate = 160 if trials else 80
            ticks = self.handle.exp_time
            trials.append(ticks)
            return np.full((10, 10), min(255, rate * ticks), np.float32)

        self.camera._grab_single_frame = grab
        result = self.camera.auto_exposure()
        self.assertEqual(trials, [2, 3, 2, 1])
        self.assertEqual(result.status, AutoExposureStatus.RESOLUTION_LIMIT)
        self.assertEqual(result.exposure_us, 1000)
        self.assertEqual(result.peak_value, 160)
        self.assertEqual(self.handle.exp_time, 1)

    def test_port_name_is_read_from_the_active_index(self):
        self.handle.readout_ports = {0: 'Normal', 1: 'High speed'}
        self.camera.open()
        self.assertEqual(self.camera.get_status().readout_port, 'Normal')
        self.handle.readout_port = 1
        self.assertEqual(self.camera.get_status().readout_port, 'High speed')

    def test_roi_reset_cannot_succeed_on_driver_error_or_unchanged_crop(self):
        self.camera.open()
        full = self.handle.rois
        self.handle.rois = [SimpleNamespace(shape=(64, 48), s1=12, p1=8)]
        self.handle.reset_rois = Mock(side_effect=RuntimeError('Reset rejected'))
        with self.assertRaisesRegex(CameraError, 'Reset rejected'):
            self.camera.reset_roi()
        self.handle.reset_rois.side_effect = None
        with self.assertRaises(CameraError):
            self.camera.reset_roi()
        self.handle.rois = full
        self.assertEqual(self.camera.reset_roi(), (0, 0, 2048, 2048))

    def test_roi_rejects_invalid_requests_before_reset_and_verifies_the_crop(self):
        self.camera.open()
        self.handle.reset_rois = Mock()
        with self.assertRaises(CameraError):
            self.camera.set_roi(8, 2, 2048, 16)
        self.handle.reset_rois.assert_not_called()
        with self.assertRaises(CameraError):
            self.camera.set_roi(8, 2, 64, 16)
        self.handle.rois = [SimpleNamespace(shape=(64, 16), s1=8, p1=2)]
        self.assertEqual(self.camera.set_roi(8, 2, 64, 16), (8, 2, 64, 16))

    def test_empty_poll_is_an_acquisition_error_and_ends_the_batch(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.poll_frame = Mock(return_value=(None, 0, 0))
        self.handle.finish = Mock(side_effect=lambda: setattr(self.camera, '_exit', True))
        self.camera._grab_loop(4)
        self.handle.poll_frame.assert_called_once()
        self.handle.finish.assert_called_once()
        self.assertEqual(self.camera.get_acquisition_health().consecutive_errors, 1)

    def test_stop_during_long_exposure_finishes_the_current_sequence_once(self):
        self.handle.exp_time = 5000
        self.camera.open()
        entered = Event()

        def wait_for_exposure(timeout_ms, oldestFrame):
            entered.set()
            Event().wait(timeout_ms / 1000)
            raise RuntimeError('Frame timeout. Verify the timeout exceeds the exposure time.')

        self.handle.start_seq = Mock()
        self.handle.poll_frame = Mock(side_effect=wait_for_exposure)
        self.handle.finish = Mock()
        self.camera.start_streaming()
        self.assertTrue(entered.wait(2))
        self.camera.stop_streaming()
        self.assertLessEqual(self.handle.poll_frame.call_args.kwargs['timeout_ms'], 250)
        self.handle.start_seq.assert_called_once()
        self.handle.finish.assert_called_once()
        self.assertIsNone(self.camera.get_acquisition_health().last_error)

    def test_partial_waits_do_not_consume_frames_or_restart_a_sequence(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock(side_effect=lambda: setattr(self.camera, '_exit', True))
        pixel = {'pixel_data': np.full((2, 2), 100, np.uint16)}
        self.handle.poll_frame = Mock(side_effect=[
            RuntimeError('Frame timeout.'), RuntimeError('Frame timeout.'), (pixel, 0, 1)])
        self.camera._grab_loop(1)
        self.handle.start_seq.assert_called_once()
        self.assertEqual(self.handle.poll_frame.call_count, 3)
        self.handle.finish.assert_called_once()
        self.assertEqual(self.camera.get_frame_snapshot().frame.mean(), 100)
        self.assertIsNone(self.camera.get_acquisition_health().last_error)

    def test_full_wait_timeout_counts_as_one_error_and_keeps_the_readout_margin(self):
        self.handle.exp_time = 5125
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock(side_effect=lambda: setattr(self.camera, '_exit', True))
        self.handle.poll_frame = Mock(side_effect=RuntimeError('Frame timeout.'))
        self.camera._grab_loop(1)
        calls = self.handle.poll_frame.call_args_list
        self.assertEqual(sum(call.kwargs['timeout_ms'] for call in calls), 7125)
        self.assertTrue(all(0 < call.kwargs['timeout_ms'] <= 250 for call in calls))
        self.assertEqual(self.camera.get_acquisition_health().consecutive_errors, 1)

    def test_large_roi_batches_finish_without_polling_past_the_last_frame(self):
        self.handle.exp_res = 1
        self.handle.exp_time = 125000
        self.camera.open()
        started, finished, polls = [], [], []

        def start(exp_time, num_frames):
            started.append((exp_time, num_frames))
            polls.append([])

        def poll(timeout_ms, oldestFrame):
            calls = polls[-1]
            if len(calls) >= started[-1][1]:
                raise RuntimeError('Polled past sequence end')
            calls.append((timeout_ms, oldestFrame))
            return {'pixel_data': np.ones((2, 2), np.uint16)}, 0, len(calls)

        def finish():
            finished.append(len(polls[-1]))
            if len(finished) == 2:
                self.camera._exit = True

        self.handle.start_seq, self.handle.poll_frame, self.handle.finish = start, poll, finish
        self.camera.start_streaming()
        self.camera._thread.join(timeout=3)
        self.camera.stop_streaming()
        self.assertIsNone(self.camera.get_acquisition_health().last_error)
        self.assertEqual(len(started), 2)
        for (ticks, count), received, calls in zip(started, finished, polls):
            self.assertEqual(ticks, 125000)
            self.assertGreater(count, 0)
            self.assertLessEqual(2048 * 2048 * 2 * count, 256 * 1024**2)
            self.assertEqual(received, count)
            self.assertEqual(set(calls), {(250, True)})
        self.assertEqual(self.camera.frame_progress[1], sum(finished))
