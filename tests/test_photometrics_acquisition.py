"""PVCAM units and non-circular sequence boundaries, without a native driver."""

from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch

import numpy as np

from beam_profiler import camera_photometrics as pvcam
from beam_profiler._camera_base import CameraError, CameraStopError
from beam_profiler.auto_exposure import AutoExposureStatus
from beam_profiler.camera_operations import read_camera_configuration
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
                                    EXP_RES_ONE_SEC=2, PARAM_EXPOSURE_TIME=5, ATTR_MIN=1, ATTR_MAX=2,
                                    TIMED_MODE=0, STROBED_MODE=1, EXT_TRIG_INTERNAL=1792,
                                    EXT_TRIG_EDGE_RISING=2304)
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

    def test_reopening_a_driver_drops_old_frame_and_size_contract(self):
        self.camera.open()
        self.camera.expect_frame_format(8, 4, exposure_us=4000)
        self.camera._publish_frame(np.full((4, 8), 50, np.float32), {'frame_num': 7})
        self.camera._record_acquisition_error('previous failure')
        self.camera.close()
        self.camera.open()
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIsNone(self.camera.get_latest_frame_info())
        self.assertEqual(self.camera.frame_count, 0)
        self.assertIsNone(self.camera.get_acquisition_health().last_error)
        self.camera._publish_frame(np.full((3, 5), 24, np.float32), {'frame_num': 1})
        self.assertEqual(self.camera.get_frame_snapshot().frame.shape, (3, 5))

    def test_invalid_ticks_do_not_turn_into_a_valid_exposure_or_replace_the_last_value(self):
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 5000)
        for ticks in (0, -1, True, 1.5, 2**32, float('nan'), float('inf')):
            with self.subTest(ticks=ticks):
                self.handle.exp_time = ticks
                self.assertIsNone(self.camera.get_exposure())
                with self.assertRaisesRegex(CameraError, 'exposure readback'):
                    self.camera.get_status()
                self.assertEqual(self.camera._to_pvcam_exp(), 5)

    def test_cached_timing_stays_consistent_after_failed_resolution_change(self):
        self.handle.exp_res = 1
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 5)
        self.handle.exp_res = 0
        self.handle.exp_time = -1
        self.assertIsNone(self.camera.get_exposure())
        self.assertEqual(self.camera._get_auto_exposure_step_us(), 1)
        self.assertEqual(self.camera._to_pvcam_exp(), 5)
        with self.assertRaises(CameraError):
            self.camera.set_exposure(float('inf'))
        self.assertEqual(self.camera._get_auto_exposure_step_us(), 1)
        self.assertEqual(self.camera._to_pvcam_exp(), 5)

    def test_sequence_rejects_exposures_outside_unsigned_32_bit_ticks(self):
        self.handle.get_param = lambda key, attr: 1 if attr == 1 else 2**40
        for unit, ticks in ((0, 1000), (1, 1), (2, 1_000_000)):
            with self.subTest(unit=unit):
                self.handle.exp_res = unit
                self.handle.exp_time = 5
                self.camera.open()
                maximum = (2**32 - 1) * ticks
                self.assertEqual(self.camera.get_exposure_limits(), (ticks, maximum))
                self.assertEqual(self.camera.set_exposure(maximum), maximum)
                self.assertEqual(self.camera._to_pvcam_exp(), 2**32 - 1)
                for value in (0, -1, 2**32 * ticks, (2**32 + 1) * ticks):
                    with self.assertRaises(CameraError):
                        self.camera.set_exposure(value)
                    self.assertEqual(self.handle.exp_time, 2**32 - 1)
                self.camera.close()

    def test_missing_limits_do_not_shorten_a_known_long_exposure(self):
        self.handle.exp_res = 2
        self.handle.exp_time = 15
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 15_000_000)
        self.assertGreaterEqual(self.camera.get_exposure_limits()[1], 15_000_000)
        self.assertEqual(self.camera._to_pvcam_exp(), 15)
        self.handle.get_param = lambda key, attr: 1 if attr == 1 else 12
        self.assertEqual(self.camera.get_exposure(), 12_000_000)

    def test_missing_maximum_keeps_minimum_for_the_first_frame(self):
        def only_minimum(key, attr):
            if attr == 1:
                return 4
            raise RuntimeError('maximum unavailable')

        self.handle.exp_time = 0
        self.handle.get_param = only_minimum
        self.camera.open()
        self.assertEqual(self.camera.get_exposure_limits()[0], 4000)
        self.assertEqual(self.camera.get_status().exposure_us, 4000)
        self.assertEqual(self.camera._to_pvcam_exp(), 4)

    def test_missing_minimum_keeps_maximum_after_readout_change(self):
        def only_maximum(key, attr):
            if attr == 2:
                return 8
            raise RuntimeError('minimum unavailable')

        self.handle.exp_time = 12
        self.camera.open()
        self.handle.get_param = only_maximum
        self.assertEqual(self.camera.get_exposure_limits(), (1000, 8000))
        self.assertEqual(self.camera.get_exposure(), 8000)
        self.assertEqual(self.camera._to_pvcam_exp(), 8)

    def test_invalid_limit_cannot_create_a_fractional_or_fictitious_exposure(self):
        self.camera.open()
        for low, high in ((4.5, 8), (1, 7.5), (-1, 8), (4, 0), (8, 4), (1, float('inf'))):
            with self.subTest(low=low, high=high):
                self.handle.get_param = lambda key, attr: low if attr == 1 else high
                with self.assertRaisesRegex(CameraError, 'exposure limit'):
                    self.camera.get_exposure_limits()
                self.assertIsNone(self.camera.get_exposure())
                self.assertEqual(self.camera._to_pvcam_exp(), 5)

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

    def test_pvcam_binning_comes_from_the_current_roi(self):
        self.camera.open()
        region = self.handle.rois[0]
        region.sbin, region.pbin, region.shape = 2, 2, (1024, 1024)
        config = read_camera_configuration(self.camera)
        self.assertEqual(config.status.binning, (2, 2))
        self.assertEqual(config.sampling_factor, 2)
        region.sbin, region.shape = 4, (512, 1024)
        self.assertIsNone(read_camera_configuration(self.camera).sampling_factor)

    def test_square_binning_uses_pvcam_pairs_and_resets_a_crop_to_the_new_grid(self):
        self.camera.open()
        self.handle.binnings = [(1, 1), (2, 2), (4, 1), (1, 4)]
        self.assertEqual(read_camera_configuration(self.camera).binning_factors, (1, 2))
        with self.assertRaisesRegex(CameraError, 'Unsupported'):
            self.camera.set_binning(4)

        def region(x, y, w, h, bx, by):
            self.handle.rois = [SimpleNamespace(s1=x, p1=y, shape=(w // bx, h // by), sbin=bx, pbin=by)]

        def change(handle, pair):
            roi = handle.rois[0]
            region(roi.s1, roi.p1, roi.shape[0] * roi.sbin, roi.shape[1] * roi.pbin, *pair)

        self.handle.reset_rois = lambda: region(0, 0, 2048, 2048, 1, 1)
        self.handle.set_roi = lambda *bounds: region(*bounds, *self.camera.get_binning())
        region(64, 48, 128, 64, 1, 1)
        with patch.object(PhotometricsHandle, 'binning', property(fset=change), create=True):
            self.camera.set_binning(2)
            config = read_camera_configuration(self.camera)
            self.assertEqual(config.status.binning, (2, 2))
            self.assertEqual(config.roi, (0, 0, 1024, 1024))
            self.assertEqual(self.camera.set_roi(8, 4, 16, 12), (8, 4, 16, 12))
            self.assertEqual(self.handle.rois[0].s1, 16)
            self.handle.binnings = None
            self.assertEqual(self.camera.get_supported_binning(), (1, 2, 4))
            self.camera.set_binning(1)
            self.assertEqual(read_camera_configuration(self.camera).roi, (0, 0, 2048, 2048))

    def test_binned_roi_origin_size_and_sensor_extent_share_the_output_grid(self):
        self.camera.open()
        self.handle.sensor_size = (2050, 1024)
        region = self.handle.rois[0]
        region.sbin, region.pbin, region.shape = 2, 4, (100, 80)
        region.s1, region.p1 = 42, 72
        config = read_camera_configuration(self.camera)
        self.assertEqual(config.roi, (21, 18, 100, 80))
        self.assertEqual(config.sensor_size, (1025, 256))

        def reset():
            region.s1, region.p1, region.shape = 0, 0, (1025, 256)

        def crop(x, y, width, height):
            region.s1, region.p1, region.shape = x, y, (width // 2, height // 4)

        self.handle.reset_rois = Mock(side_effect=reset)
        self.handle.set_roi = Mock(side_effect=crop)
        with self.assertRaises(CameraError):
            self.camera.set_roi(0, 0, 64, 257)
        self.handle.reset_rois.assert_not_called()
        self.assertEqual(self.camera.set_roi(11, 14, 155, 97), (11, 14, 155, 97))
        self.handle.set_roi.assert_called_once_with(22, 56, 310, 388)
        self.assertEqual(self.camera.reset_roi(), (0, 0, 1025, 256))

    def test_partial_binning_offset_cannot_be_rounded_into_a_different_roi(self):
        self.camera.open()
        region = self.handle.rois[0]
        region.sbin, region.pbin, region.shape = 2, 2, (32, 24)
        region.s1, region.p1 = 3, 8
        with self.assertRaises(CameraError):
            read_camera_configuration(self.camera)

    def test_lost_resolution_cannot_reinterpret_microseconds_as_milliseconds(self):
        self.handle.exp_res = 1
        self.handle.exp_time = 5
        self.camera.open()
        self.assertEqual(self.camera.get_exposure(), 5)
        del self.handle.exp_res
        self.assertIsNone(self.camera.get_exposure())
        with self.assertRaisesRegex(CameraError, 'resolution'):
            self.camera.set_exposure(6000)
        self.assertEqual(self.handle.exp_time, 5)
        self.assertEqual(self.camera._get_auto_exposure_step_us(), 1)
        self.handle.exp_res = 1
        self.assertEqual(self.camera.get_status().exposure_us, 5)
        self.camera.close()
        del self.handle.exp_res
        self.camera.open()
        self.assertEqual(self.camera.get_status().exposure_us, 5000)

    def test_missing_optional_readout_labels_do_not_reduce_the_adc_range(self):
        self.camera.open()
        self.handle.pix_time = None
        self.assertEqual(self.camera.get_status().bit_depth, 16)
        readout = self.camera.get_readout_config()
        self.assertEqual((readout['port'], readout['speed_index'], readout['gain_index']), (0, 1, 1))
        self.handle.bit_depth_host = 0
        with self.assertRaises(CameraError):
            self.camera._get_auto_exposure_max_value()

    def test_disagreeing_live_gain_or_bit_depth_is_not_a_valid_snapshot(self):
        self.camera.open()
        readout = self.camera.get_readout_config()
        for change in ({'gain_index': 2}, {'bit_depth': 12}):
            with self.subTest(change=change):
                with patch.object(self.camera, 'get_readout_config', return_value={**readout, **change}):
                    with self.assertRaisesRegex(CameraError, 'Inconsistent'):
                        read_camera_configuration(self.camera)
        with patch.object(self.camera, 'get_gain_info', return_value={'value': 2}):
            with self.assertRaisesRegex(CameraError, 'Inconsistent'):
                read_camera_configuration(self.camera)

    def test_nominal_sensor_depth_in_menu_does_not_override_host_depth(self):
        self.camera.open()
        mode = dict(port=0, speed_index=1, gain_index=1, bit_depth=12)
        with patch.object(self.camera, 'get_supported_readout_configs', return_value=[mode]):
            config = read_camera_configuration(self.camera)
        self.assertEqual(config.bit_depth, 16)
        self.assertEqual(config.readout_configs[0]['bit_depth'], 12)

    def test_invalid_gain_and_bit_depth_are_not_truncated_to_valid_integers(self):
        self.camera.open()
        for value in (1.5, True):
            with self.subTest(value=value):
                self.handle.gain = value
                with self.assertRaises(CameraError):
                    self.camera.get_gain()
                self.handle.gain = 1
                self.handle.bit_depth_host = value
                with self.assertRaises(CameraError):
                    read_camera_configuration(self.camera)

    def test_gain_fallback_never_excludes_the_active_index(self):
        self.camera.open()
        self.handle.gain = 6
        info = self.camera.get_gain_info()
        self.assertEqual(info['value'], 6)
        self.assertGreaterEqual(info['max'], 6)
        with patch.object(pvcam._const, 'PARAM_GAIN_INDEX', 6, create=True):
            for lower, upper, expected in ((2, None, (2, 6)), (None, 9, (1, 9)),
                                           (1.5, float('inf'), (1, 6))):
                with self.subTest(lower=lower, upper=upper):
                    self.handle.get_param = lambda key, attr: lower if attr == 1 else upper
                    info = self.camera.get_gain_info()
                    self.assertEqual((info['min'], info['max']), expected)

    def test_incomplete_readout_table_cannot_invent_port_or_speed_zero(self):
        self.camera.open()
        self.handle.port_speed_gain_table = None
        self.assertEqual(self.camera.get_supported_readout_configs(), [])
        gain = {'gain_index': 1, 'bit_depth': 16}
        speed = {'speed_index': 2, 'pixel_time': None, 'Normal': gain, 'Unknown': {}}
        self.handle.port_speed_gain_table = {
            'No ID': {'Fast': speed},
            'USB': {'port_value': 1, 'Missing speed': {'Normal': gain}, 'Fast': speed},
        }
        modes = self.camera.get_supported_readout_configs()
        self.assertEqual(len(modes), 1)
        self.assertEqual((modes[0]['port'], modes[0]['speed_index'], modes[0]['gain_index']), (1, 2, 1))
        self.assertIsNone(modes[0]['pixel_time_ns'])

    def test_missing_speed_label_preserves_valid_gain_and_pixel_timing(self):
        self.camera.open()
        with patch.object(PhotometricsHandle, 'speed_name', PropertyMock(side_effect=AttributeError)):
            config = self.camera.get_readout_config()
        self.assertEqual(config['pixel_time_ns'], 10)
        self.assertEqual(config['gain_name'], self.handle.gain_name)

    def test_trigger_uses_an_advertised_external_mode_and_verifies_internal_mode(self):
        self.camera.open()
        for internal, external in ((0, 1), (1792, 2304)):
            with self.subTest(internal=internal, external=external):
                self.handle.exp_modes = {'Internal': internal, 'External': external}
                self.handle.exp_mode = internal
                for source in ('External', external):
                    self.camera.set_trigger_mode(True, source)
                    self.assertEqual(self.handle.exp_mode, external)
                    self.assertEqual(self.camera.get_status().trigger_mode, 'On')
                    self.assertEqual(self.camera.get_status().trigger_source, 'External')
                    self.camera.set_trigger_mode(False)
                    self.assertEqual(self.handle.exp_mode, internal)
                    self.assertEqual(self.camera.get_status().trigger_mode, 'Off')

    def test_invalid_trigger_source_never_switches_to_free_run(self):
        self.camera.open()
        self.handle.exp_modes = {'Internal': 0, 'External': 1}
        self.handle.exp_mode = 1
        for source in (None, 'Unknown', 0, True, 'Internal', 2304):
            with self.subTest(source=source):
                with self.assertRaises(CameraError):
                    self.camera.set_trigger_mode(True, source)
                self.assertEqual(self.handle.exp_mode, 1)
        with patch.object(PhotometricsHandle, 'exp_mode',
                          property(lambda _: 0, lambda _, value: None), create=True):
            with self.assertRaisesRegex(CameraError, 'mismatch'):
                self.camera.set_trigger_mode(True, 1)

    def test_settings_cannot_mutate_an_unconfirmed_sequence(self):
        self.camera.open()
        self.camera._stop_error = 'still acquiring'
        try:
            for setter, value in (
                (self.camera.set_exposure, 11000),
                (self.camera.set_gain, 2),
                (self.camera.set_readout_config, 1),
                (self.camera.set_trigger_mode, False),
                (self.camera._grab_single_frame, 100),
            ):
                with self.subTest(setting=setter.__name__):
                    with self.assertRaises(CameraStopError):
                        setter(value)
            self.assertEqual(self.handle.exp_time, 5)
            self.assertEqual(self.handle.gain, 1)
            self.assertEqual(self.handle.readout_port, 0)
        finally:
            self.camera._stop_error = None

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

    def test_compressed_host_pixels_are_rejected_before_any_sequence(self):
        self.camera.open()
        self.handle.bit_depth_host = 12
        self.handle.start_seq = Mock()
        self.handle.finish = Mock()
        self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
        self.handle.check_param = Mock(return_value=True)
        self.handle.get_param = Mock(return_value=12)
        with patch.multiple(pvcam._const, create=True, PARAM_IMAGE_COMPRESSION_HOST=13,
                            PL_IMAGE_COMPRESSION_NONE=0):
            with self.assertRaisesRegex(CameraError, 'compression'):
                self.camera._grab_single_frame(1000)
            with patch.object(pvcam.threading.Thread, 'start'):
                with self.assertRaisesRegex(CameraError, 'compression'):
                    self.camera.start_streaming()
        self.handle.start_seq.assert_not_called()
        self.handle.finish.assert_not_called()
        self.handle.poll_frame.assert_not_called()
        self.assertIsNone(self.camera.stop_error)

    def test_old_driver_and_host_decompressed_frames_are_accepted(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock()
        self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
        self.handle.check_param = Mock(return_value=False)
        self.handle.get_param = Mock(side_effect=lambda key: {13: 0, 14: 12}[key])
        with patch.multiple(pvcam._const, create=True, PARAM_IMAGE_COMPRESSION_HOST=13,
                            PARAM_IMAGE_COMPRESSION=14, PL_IMAGE_COMPRESSION_NONE=0):
            self.camera._grab_single_frame(1000)
            self.handle.get_param.assert_not_called()
            self.handle.check_param.return_value = True
            self.camera._grab_single_frame(1000)
            self.handle.get_param.assert_called_once_with(13)
            self.handle.get_param.side_effect = RuntimeError('read failed')
            with self.assertRaisesRegex(CameraError, 'read failed'):
                self.camera._grab_single_frame(1000)
        self.assertEqual(self.handle.start_seq.call_count, 2)
        self.assertEqual(self.handle.finish.call_count, 2)

    def test_host_container_must_match_the_pyvcam_pixel_width(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock()
        self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
        self.handle.check_param = Mock(return_value=True)
        with patch.multiple(pvcam._const, create=True, PARAM_IMAGE_FORMAT_HOST=12,
                            PL_IMAGE_FORMAT_MONO8=2, PL_IMAGE_FORMAT_MONO16=0,
                            PL_IMAGE_FORMAT_MONO32=9, PL_IMAGE_FORMAT_RGB24=6):
            for depth, layout in ((8, 2), (12, 0), (16, 0), (32, 9)):
                self.handle.bit_depth_host = depth
                self.handle.get_param = Mock(return_value=layout)
                self.camera._grab_single_frame(1000)
            for depth, layout in ((8, 0), (12, 2), (8, 6), (12, None), (12, False)):
                with self.subTest(depth=depth, layout=layout):
                    self.handle.bit_depth_host = depth
                    self.handle.get_param = Mock(return_value=layout)
                    with self.assertRaises(CameraError):
                        self.camera._grab_single_frame(1000)
        self.assertEqual(self.handle.start_seq.call_count, 4)

    def test_header_only_and_invalid_rois_are_rejected_before_copying_pixels(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock(side_effect=lambda: setattr(self.camera, '_exit', True))
        pixels = Mock(spec=np.ndarray, ndim=2, size=4)
        self.handle.poll_frame = Mock()
        with patch.multiple(pvcam._const, create=True, PL_MD_ROI_FLAG_INVALID=1,
                            PL_MD_ROI_FLAG_HEADER_ONLY=2):
            for flags in (1, 2, 3, 6):
                with self.subTest(flags=flags):
                    self.handle.poll_frame.return_value = ({
                        'meta_data': {'roi_headers': [{'flags': flags}]},
                        'pixel_data': pixels}, 0, 1)
                    with self.assertRaisesRegex(CameraError, 'ROI flags'):
                        self.camera._grab_single_frame(1000)
            self.camera._exit = False
            self.camera._grab_loop(1)
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIn('ROI flags', self.camera.get_acquisition_health().last_error)
        pixels.astype.assert_not_called()
        self.assertFalse(self.handle.poll_frame.call_args.kwargs['copyData'])

    def test_valid_roi_is_copied_before_sequence_finish_reuses_the_buffer(self):
        self.camera.open()
        pixels = np.full((2, 2), 123, np.uint16)
        frame = {'pixel_data': pixels, 'meta_data': {
            'frame_header': {'version': 1}, 'roi_headers': [{'flags': 0, 'roiDataSize': 0}]}}
        self.handle.start_seq = Mock()
        self.handle.finish = Mock(side_effect=lambda: pixels.fill(0))
        self.handle.poll_frame = Mock(return_value=(frame, 0, 1))
        with patch.multiple(pvcam._const, create=True, PL_MD_ROI_FLAG_INVALID=1,
                            PL_MD_ROI_FLAG_HEADER_ONLY=2):
            result = self.camera._grab_single_frame(1000)
        self.assertTrue((pixels == 0).all())
        self.assertTrue((result == 123).all())
        self.assertEqual(result.dtype, np.float32)

    def test_multiple_regions_never_silently_publish_or_measure_only_the_first(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        first = np.full((2, 2), 59000, np.uint16)
        second = np.full((2, 2), 65535, np.uint16)
        self.handle.poll_frame = Mock(return_value=({'pixel_data': [first, second]}, 0, 1))
        self.handle.finish = Mock(side_effect=lambda: setattr(self.camera, '_exit', True))
        self.camera._grab_loop(1)
        self.assertIsNone(self.camera.get_frame_snapshot())
        self.assertIn('ROI', self.camera.get_acquisition_health().last_error)
        result = self.camera.auto_exposure()
        self.assertEqual(result.status, AutoExposureStatus.CAPTURE_FAILED)
        self.assertEqual(self.handle.finish.call_count, 3)

    def test_initial_start_failure_aborts_without_accessing_an_unallocated_buffer(self):
        self.camera.open()
        self.handle.handle = 41
        self.handle.start_seq = Mock(side_effect=MemoryError('no buffer'))
        self.handle.finish = Mock(side_effect=AssertionError('no acquisition buffer'))
        self.handle.poll_frame = Mock()
        with patch.object(pvcam, 'pvc') as native:
            with self.assertRaisesRegex(CameraError, 'no buffer'):
                self.camera.start_streaming()
            native.abort.assert_called_once_with(41)
            self.assertFalse(self.camera.is_streaming)
            self.assertIsNone(self.camera.stop_error)
            self.assertIsNone(self.camera._thread)
            with self.assertRaisesRegex(CameraError, 'no buffer'):
                self.camera._grab_single_frame(2000)
            self.assertEqual(native.abort.call_count, 2)
        self.handle.finish.assert_not_called()
        self.handle.poll_frame.assert_not_called()

    def test_failed_abort_keeps_handle_and_retries_the_same_cleanup(self):
        self.camera.open()
        self.handle.handle = 29
        self.handle.start_seq = Mock(side_effect=RuntimeError('setup failed'))
        self.handle.finish = Mock()
        with patch.object(pvcam, 'pvc') as native:
            native.abort.side_effect = [RuntimeError('still active'), RuntimeError('busy'), None]
            with self.assertRaisesRegex(CameraStopError, 'still active'):
                self.camera._grab_single_frame(2000)
            with self.assertRaises(CameraStopError):
                self.camera.start_streaming()
            with self.assertRaisesRegex(CameraStopError, 'busy'):
                self.camera.close()
            self.assertTrue(self.handle.is_open)
            self.camera.stop_streaming()
            self.assertIsNone(self.camera.stop_error)
            self.assertEqual(native.abort.call_count, 3)
            self.handle.start_seq.assert_called_once()
            self.handle.finish.assert_not_called()
            self.handle.start_seq.side_effect = None
            self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
            self.camera._grab_single_frame(2000)
            self.handle.finish.assert_called_once()

    def test_next_batch_start_failure_uses_abort_instead_of_finishing_twice(self):
        self.camera.open()
        self.handle.handle = 21

        def start(**kwargs):
            if self.handle.start_seq.call_count > 1:
                self.camera._exit = True
                raise RuntimeError('next setup failed')

        self.handle.start_seq = Mock(side_effect=start)
        self.handle.poll_frame = Mock(return_value=({'pixel_data': np.ones((2, 2))}, 0, 1))
        self.handle.finish = Mock()
        with patch.object(pvcam, 'pvc') as native:
            self.camera._grab_loop(1)
            native.abort.assert_called_once_with(21)
        self.assertEqual(self.handle.start_seq.call_count, 2)
        self.handle.finish.assert_called_once()
        self.assertIn('next setup failed', self.camera.get_acquisition_health().last_error)

    def test_stop_before_first_worker_instruction_finishes_without_polling(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.poll_frame = Mock()
        self.handle.finish = Mock()
        with patch.object(pvcam.threading.Thread, 'start'):
            self.camera.start_streaming()
            with self.assertRaises(CameraError):
                self.camera._grab_single_frame(100)
            self.camera._exit = True
            self.camera._grab_loop(1)
            self.camera.stop_streaming()
        self.handle.start_seq.assert_called_once()
        self.handle.finish.assert_called_once()
        self.handle.poll_frame.assert_not_called()

    def test_failed_worker_launch_finishes_successfully_started_sequence(self):
        self.camera.open()
        self.handle.start_seq = Mock()
        self.handle.finish = Mock()
        with patch.object(pvcam.threading.Thread, 'start', side_effect=RuntimeError('no thread')):
            with self.assertRaisesRegex(RuntimeError, 'no thread'):
                self.camera.start_streaming()
        self.handle.start_seq.assert_called_once()
        self.handle.finish.assert_called_once()
        self.assertFalse(self.camera.is_streaming)
        self.assertIsNone(self.camera._thread)

    def test_stop_during_long_exposure_finishes_the_current_sequence_once(self):
        self.handle.exp_time = 5000
        self.camera.open()
        entered = Event()

        def wait_for_exposure(timeout_ms, oldestFrame, copyData):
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

    def test_auto_exposure_cancel_during_a_long_poll_finishes_once_without_retry(self):
        self.handle.exp_time = 5000
        self.camera.open()
        cancel = Event()

        def poll(timeout_ms, oldestFrame, copyData):
            cancel.set()
            raise RuntimeError('Frame timeout.')

        self.handle.start_seq = Mock()
        self.handle.poll_frame = Mock(side_effect=poll)
        self.handle.finish = Mock()
        result = self.camera.auto_exposure(cancel=cancel)
        self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
        self.assertEqual(result.exposure_us, 5_000_000)
        self.handle.start_seq.assert_called_once()
        self.handle.poll_frame.assert_called_once_with(timeout_ms=250, oldestFrame=True, copyData=False)
        self.handle.finish.assert_called_once()
        self.assertIsNone(self.camera.stop_error)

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

        def poll(timeout_ms, oldestFrame, copyData):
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
