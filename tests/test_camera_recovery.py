import asyncio
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler import _camera_base
from beam_profiler._camera_base import (
    AcquisitionHealth,
    AutoExposureResult,
    AutoExposureStatus,
    BaseCamera,
    CameraStatus,
    DeviceInfo,
    enumerate_all_devices,
    enumerate_all_devices_with_errors,
)
from live_profiler_web import (
    RECONNECT_ATTEMPT_DELAYS,
    acquisition_fault_reason,
    camera_background_snapshot_compatible,
    camera_reference_snapshot_compatible,
    camera_snapshot_compatible,
    camera_state_restore_warning,
    camera_stale_timeout,
    find_device_by_stable_id,
    unique_device_stable_id,
    auto_exposure_notification,
    build_app,
)


def make_device(index=0, serial='SERIAL-1', mac='N/A', backend='fake'):
    return DeviceInfo(
        index=index,
        transport=0,
        transport_name='USB3',
        model='Test Camera',
        serial=serial,
        user_id='',
        ip='N/A',
        subnet_mask='N/A',
        gateway='N/A',
        mac=mac,
        firmware_version='',
        device_version='',
        manufacturer='Test',
        backend=backend,
    )


class AliveThread:
    def __init__(self, alive=True):
        self.alive = alive

    def is_alive(self):
        return self.alive


class TestAutoExposurePresentation(unittest.TestCase):
    def result(self, status):
        return AutoExposureResult(
            status=status,
            exposure_us=1234.0,
            peak_value=230.0,
            max_value=255.0,
            iterations=3,
        )

    def test_only_converged_result_is_positive(self):
        _message, notification_type = auto_exposure_notification(
            self.result(AutoExposureStatus.CONVERGED)
        )
        self.assertEqual(notification_type, 'positive')

    def test_nonconverged_results_use_warning_or_error(self):
        warning_statuses = (
            AutoExposureStatus.NO_SIGNAL,
            AutoExposureStatus.TOO_BRIGHT_AT_MINIMUM,
            AutoExposureStatus.TOO_DIM_AT_MAXIMUM,
            AutoExposureStatus.ITERATION_LIMIT,
        )
        for status in warning_statuses:
            with self.subTest(status=status):
                _message, notification_type = auto_exposure_notification(
                    self.result(status)
                )
                self.assertEqual(notification_type, 'warning')

        for status in (
            AutoExposureStatus.CAPTURE_FAILED,
            AutoExposureStatus.EXPOSURE_WRITE_FAILED,
        ):
            with self.subTest(status=status):
                _message, notification_type = auto_exposure_notification(
                    self.result(status)
                )
                self.assertEqual(notification_type, 'negative')


class TestDeviceIdentity(unittest.TestCase):
    def test_serial_is_preferred_and_index_is_ignored(self):
        first = make_device(index=0)
        moved = make_device(index=7)
        self.assertEqual(first.stable_id, moved.stable_id)
        self.assertIs(find_device_by_stable_id([moved], first.stable_id), moved)

    def test_mac_is_used_when_serial_is_missing(self):
        device = make_device(serial='', mac='AA-BB-CC-DD-EE-FF')
        self.assertEqual(device.stable_id, 'fake:mac:aa:bb:cc:dd:ee:ff')

    def test_missing_or_duplicate_identity_is_not_auto_selected(self):
        unidentified = make_device(serial='', mac='N/A')
        self.assertIsNone(unidentified.stable_id)
        self.assertIsNone(unique_device_stable_id([unidentified], unidentified))
        duplicate_a = make_device(index=0)
        duplicate_b = make_device(index=1)
        self.assertIsNone(find_device_by_stable_id(
            [duplicate_a, duplicate_b], duplicate_a.stable_id))
        self.assertIsNone(unique_device_stable_id(
            [duplicate_a, duplicate_b], duplicate_a))

    def test_unique_identity_is_safe_for_per_camera_state(self):
        device = make_device()
        self.assertEqual(
            unique_device_stable_id([device], device),
            device.stable_id,
        )


class TestDetailedEnumeration(unittest.TestCase):
    def test_backend_errors_are_reported_without_breaking_legacy_api(self):
        class GoodBackend:
            @staticmethod
            def is_sdk_available():
                return True

            @staticmethod
            def enumerate_devices():
                return [make_device(backend='')]

        class BadBackend:
            @staticmethod
            def is_sdk_available():
                return True

            @staticmethod
            def enumerate_devices():
                raise RuntimeError('enumeration failed')

        registry = {'good': GoodBackend, 'bad': BadBackend}
        with patch.dict(_camera_base._BACKEND_REGISTRY, registry, clear=True):
            devices, errors = enumerate_all_devices_with_errors()
            self.assertEqual([device.backend for device in devices], ['good'])
            self.assertEqual(errors, {'bad': 'enumeration failed'})
            self.assertEqual(len(enumerate_all_devices()), 1)


class TestAcquisitionHealth(unittest.TestCase):
    def setUp(self):
        self.camera = BaseCamera()
        self.camera._opened = True
        self.camera._streaming = True
        self.camera._thread = AliveThread()
        self.camera._mark_stream_started()

    def test_frame_publish_clears_transient_errors(self):
        self.camera._record_acquisition_error('temporary')
        self.camera._publish_frame(
            np.ones((2, 3), dtype=np.float32), {'frame_num': 1})
        health = self.camera.get_acquisition_health()
        self.assertIsNotNone(health.last_frame_time)
        self.assertIsNone(health.last_error)
        self.assertEqual(health.consecutive_errors, 0)
        self.assertEqual(self.camera.frame_count, 1)

    def test_three_consecutive_errors_trigger_fault(self):
        for _ in range(3):
            self.camera._record_acquisition_error('USB disconnected')
        health = self.camera.get_acquisition_health()
        self.assertEqual(
            acquisition_fault_reason(health, 10_000, now=health.last_error_time),
            'USB disconnected',
        )

    def test_stopped_thread_triggers_fault(self):
        self.camera._thread.alive = False
        health = self.camera.get_acquisition_health()
        self.assertEqual(
            acquisition_fault_reason(health, 10_000),
            'acquisition thread stopped',
        )

    def test_stale_threshold_scales_with_exposure(self):
        self.assertEqual(camera_stale_timeout(10_000), 5.0)
        self.assertEqual(camera_stale_timeout(5_000_000), 12.0)
        health = AcquisitionHealth(
            is_open=True,
            is_streaming=True,
            thread_alive=True,
            stream_started_time=100.0,
            last_frame_time=101.0,
            last_error=None,
            last_error_time=None,
            consecutive_errors=0,
        )
        self.assertIsNone(acquisition_fault_reason(health, 10_000, now=105.9))
        self.assertIn('no new frame',
                      acquisition_fault_reason(health, 10_000, now=106.1))


class TestRecoveryPolicy(unittest.TestCase):
    def test_retry_schedule_is_bounded(self):
        self.assertEqual(
            RECONNECT_ATTEMPT_DELAYS, (0.0, 5.0, 15.0, 30.0, 60.0))

    def test_image_dependent_state_requires_matching_configuration(self):
        status = CameraStatus(
            offset_x=10, offset_y=20, width=100, height=80,
            pixel_format='Mono16', bit_depth=16,
        )
        snapshot = {
            'roi': (10, 20, 100, 80),
            'pixel_format': 'Mono16',
            'bit_depth': 16,
            'dark_frame': np.zeros((80, 100), dtype=np.float32),
        }
        self.assertTrue(camera_snapshot_compatible(snapshot, status))
        snapshot['roi'] = (0, 0, 100, 80)
        self.assertFalse(camera_snapshot_compatible(snapshot, status))

    def test_reference_and_background_compatibility_are_independent(self):
        status = CameraStatus(
            offset_x=10, offset_y=20, width=100, height=80,
            pixel_format='Mono16', bit_depth=16,
        )
        snapshot = {
            'roi': (10, 20, 100, 80),
            'pixel_format': 'Mono16',
            'bit_depth': 16,
            'dark_frame': np.zeros((80, 100), dtype=np.float32),
        }
        self.assertTrue(
            camera_reference_snapshot_compatible(snapshot, status))
        self.assertTrue(
            camera_background_snapshot_compatible(snapshot, status))

        different_format = CameraStatus(
            offset_x=10, offset_y=20, width=100, height=80,
            pixel_format='Mono8', bit_depth=8,
        )
        self.assertTrue(
            camera_reference_snapshot_compatible(snapshot, different_format))
        self.assertFalse(
            camera_background_snapshot_compatible(snapshot, different_format))

        different_roi = CameraStatus(
            offset_x=0, offset_y=0, width=100, height=80,
            pixel_format='Mono16', bit_depth=16,
        )
        self.assertFalse(
            camera_reference_snapshot_compatible(snapshot, different_roi))
        self.assertFalse(
            camera_background_snapshot_compatible(snapshot, different_roi))

    def test_cached_camera_warning_describes_restore_and_clearing(self):
        warning = camera_state_restore_warning(
            ['background'], ['alignment reference'])
        self.assertIn("Restored this camera's background", warning)
        self.assertIn('assumes the optical setup', warning)
        self.assertIn(
            "Cleared this camera's incompatible alignment reference",
            warning,
        )
        self.assertEqual(camera_state_restore_warning([], []), '')


class TestGuiReconnect(unittest.TestCase):
    def test_reordered_open_cannot_restore_settings_to_another_camera(self):
        devices = [make_device(i, serial) for i, serial in enumerate(('A', 'B'))]
        calls = Mock()

        class ReorderedBackend(BaseCamera):
            @staticmethod
            def is_sdk_available():
                return True

            @staticmethod
            def enumerate_devices():
                return devices

            def open(self, device_index=0):
                self.serial = ('B', 'A')[device_index]
                self._opened = True
                calls.open(self.serial)

            def get_status(self):
                return CameraStatus(backend='fake', device_serial=self.serial)

            def stop_streaming(self):
                self._streaming = False

            def close(self):
                self._opened = False
                calls.close(self.serial)

            set_exposure = calls.set_exposure
            set_gain = calls.set_gain
            set_roi = calls.set_roi
            reset_roi = calls.reset_roi
            start_streaming = calls.start_streaming

        state = dict(mgr=None, demo=False, camera_index=0, _devices=devices,
                     _current_device_id=devices[0].stable_id,
                     _current_device_info=devices[0], _roi=(0, 0, 64, 48))
        build_app(shared=state)
        self.addCleanup(state['_camera_session'].analysis.stop)

        async def exercise():
            old = ReorderedBackend()
            old.serial = 'A'
            old._opened = True
            state.update(mgr=old, connection_state='connected')
            state['_check_camera_health']()
            await state['_recovery_task']
            self.assertEqual(state['connection_state'], 'disconnected')
            self.assertIsNone(state['mgr'])
            self.assertEqual(state['_current_device_id'], devices[0].stable_id)
            calls.open.assert_called_once_with('B')
            calls.close.assert_called_with('B')
            await state['_reconnect'](devices[0])
            self.assertEqual(state['connection_state'], 'disconnected')
            self.assertIsNone(state['mgr'])
            self.assertEqual(calls.open.call_count, 2)
            calls.set_exposure.assert_not_called()
            calls.set_gain.assert_not_called()
            calls.set_roi.assert_not_called()
            calls.reset_roi.assert_not_called()
            calls.start_streaming.assert_not_called()

        with patch.dict(_camera_base._BACKEND_REGISTRY, {'fake': ReorderedBackend}, clear=True), \
                patch('live_profiler_web.RECONNECT_ATTEMPT_DELAYS', (0.0,)), \
                patch('live_profiler_web._camera_log'):
            asyncio.run(exercise())

    def test_auto_exposure_and_reconnect_operations_are_coordinated(self):
        device = make_device(backend='fake-ui')

        class FakeCamera(BaseCamera):
            original_available = True
            auto_exposure_started = threading.Event()
            auto_exposure_release = threading.Event()

            @staticmethod
            def is_sdk_available():
                return True

            @staticmethod
            def enumerate_devices():
                serial = ('SERIAL-1' if FakeCamera.original_available
                          else 'OTHER-CAMERA')
                return [make_device(serial=serial, backend='')]

            def __init__(self):
                super().__init__()
                self.roi = (0, 0, 64, 48)
                self.exposure = 10_000.0
                self.gain = 0.0

            def open(self, device_index=0, exposure_us=None, gain=None):
                self._opened = True

            def close(self):
                self.stop_streaming()
                self._opened = False

            def start_streaming(self):
                self._streaming = True
                self._mark_stream_started()
                self._thread = AliveThread()

            def stop_streaming(self):
                self._streaming = False
                self._thread = None

            def reset_roi(self):
                self.roi = (0, 0, 64, 48)
                return self.roi

            def set_roi(self, x, y, width, height):
                self.roi = (x, y, width, height)
                return self.roi

            def get_roi(self):
                x, y, width, height = self.roi
                return {'offset_x': x, 'offset_y': y,
                        'width': width, 'height': height}

            def get_sensor_size(self):
                return 64, 48

            def set_exposure(self, value):
                self.exposure = value
                return self.exposure

            def get_exposure(self):
                return self.exposure

            def set_gain(self, value):
                self.gain = value

            def get_gain(self):
                return self.gain

            def get_exposure_limits(self):
                return 10.0, 500_000.0

            def get_gain_info(self):
                return {'value': self.gain, 'min': 0, 'max': 30,
                        'step': 0.1, 'label': 'Gain', 'unit': 'dB'}

            def auto_exposure(self, target_pct=0.9):
                was_streaming = self._streaming
                if was_streaming:
                    self.stop_streaming()
                FakeCamera.auto_exposure_started.set()
                try:
                    if not FakeCamera.auto_exposure_release.wait(timeout=5.0):
                        raise TimeoutError('test did not release auto exposure')
                    self.exposure = 12_345.0
                    return AutoExposureResult(
                        status=AutoExposureStatus.CONVERGED,
                        exposure_us=self.exposure,
                        peak_value=230.0,
                        max_value=255.0,
                        iterations=2,
                    )
                finally:
                    if was_streaming:
                        self.start_streaming()

            def get_status(self):
                x, y, width, height = self.roi
                return CameraStatus(
                    device_model='Test Camera', device_serial='SERIAL-1',
                    sensor_width=64, sensor_height=48,
                    width=width, height=height, offset_x=x, offset_y=y,
                    exposure_us=self.exposure, gain_db=self.gain,
                    pixel_format='Mono8', bit_depth=8, transport='USB3',
                    backend='fake-ui', is_connected=self._opened,
                    is_streaming=self._streaming,
                )

            def get_supported_pixel_formats(self):
                return [{'value': 0, 'symbolic': 'Mono8'}]

            def set_pixel_format(self, _value):
                return True

            def get_supported_readout_configs(self):
                return []

            def get_readout_config(self):
                return {}

        shared = {
            'mgr': None,
            'demo': False,
            'camera_index': 0,
            '_devices': [device],
            '_current_device_id': device.stable_id,
            '_current_device_info': device,
            'connection_state': 'disconnected',
            'status_text': 'Disconnected',
            '_panel_measured': False,
            '_cleanup_done': False,
        }
        with patch.dict(_camera_base._BACKEND_REGISTRY,
                        {'fake-ui': FakeCamera}, clear=True):
            build_app(demo=False, shared=shared)
            async def exercise_reconnects():
                await shared['_reconnect']()
                self.assertEqual(shared['connection_state'], 'connected')
                self.assertIsInstance(shared['mgr'], FakeCamera)
                first_manager = shared['mgr']
                shared['dark_frame'] = np.zeros(
                    (48, 64),
                    dtype=np.float32,
                )

                auto_exposure_task = asyncio.create_task(
                    shared['_auto_expose']())
                for _ in range(100):
                    if FakeCamera.auto_exposure_started.is_set():
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(FakeCamera.auto_exposure_started.is_set())
                self.assertFalse(first_manager.is_streaming)
                self.assertTrue(shared['_camera_operation_lock'].locked())
                self.assertFalse(shared['_camera_controls_enabled'])
                shared['_check_camera_health']()
                recovery_task = shared.get('_recovery_task')
                self.assertTrue(
                    recovery_task is None or recovery_task.done())
                self.assertIs(shared['mgr'], first_manager)
                FakeCamera.auto_exposure_release.set()
                await auto_exposure_task
                self.assertIs(shared['mgr'], first_manager)
                self.assertTrue(first_manager.is_streaming)
                self.assertEqual(shared['exposure_us'], 12_345.0)
                self.assertTrue(shared['_camera_controls_enabled'])
                self.assertEqual(
                    shared['_background_stale_reasons'],
                    ['exposure change'],
                )

                background = np.zeros((48, 64), dtype=np.float32)
                reference = {'_manual': False, 'centroid_x': 10,
                             'centroid_y': 12}
                shared['dark_frame'] = background
                shared['_snap'] = reference
                for _ in range(3):
                    first_manager._record_acquisition_error('device disconnected')
                shared['_check_camera_health']()
                await shared['_recovery_task']
                self.assertIsNot(shared['mgr'], first_manager)
                self.assertIs(shared['dark_frame'], background)
                self.assertEqual(
                    shared['_background_stale_reasons'],
                    ['exposure change'],
                )
                self.assertEqual(shared['_snap'], reference)

                FakeCamera.original_available = False
                recovered_manager = shared['mgr']
                for _ in range(3):
                    recovered_manager._record_acquisition_error(
                        'device disconnected again')
                with patch('live_profiler_web.RECONNECT_ATTEMPT_DELAYS',
                           (0.0, 0.0, 0.0, 0.0, 0.0)):
                    shared['_check_camera_health']()
                    await shared['_recovery_task']
                self.assertEqual(shared['connection_state'], 'disconnected')
                self.assertIsNone(shared['mgr'])
                self.assertEqual(shared['_current_device_id'], device.stable_id)

            with patch('live_profiler_web._camera_log') as camera_log:
                asyncio.run(exercise_reconnects())
            messages = [call.args[0] for call in camera_log.call_args_list]
            self.assertTrue(any('fault detected' in msg for msg in messages))
            self.assertTrue(any('attempt 5/5' in msg for msg in messages))
            self.assertEqual(shared['_current_device_id'], device.stable_id)
            shared['_running'] = False
            if shared['mgr'] is not None:
                shared['mgr'].close()

    def test_manual_switch_restores_each_camera_own_cached_state(self):
        devices = [
            make_device(index=0, serial='SERIAL-A', backend='fake-switch'),
            make_device(index=1, serial='SERIAL-B', backend='fake-switch'),
            make_device(index=2, serial='SERIAL-C', backend='fake-switch'),
        ]

        class FakeSwitchCamera(BaseCamera):
            failed_indices = set()
            rejected_pixel_format_indices = set()
            instances = []

            @staticmethod
            def is_sdk_available():
                return True

            @staticmethod
            def enumerate_devices():
                return [
                    make_device(
                        index=device.index,
                        serial=device.serial,
                        backend='',
                    )
                    for device in devices
                ]

            def __init__(self):
                super().__init__()
                self.device_index = None
                self.roi = (0, 0, 64, 48)
                self.exposure = 20_000.0
                self.gain = 2.0
                self.restore_calls = []
                FakeSwitchCamera.instances.append(self)

            def open(self, device_index=0, exposure_us=None, gain=None):
                if device_index in FakeSwitchCamera.failed_indices:
                    raise RuntimeError(f'camera {device_index} unavailable')
                self.device_index = device_index
                self.exposure = 20_000.0 + device_index
                self.gain = 2.0 + device_index
                self._opened = True

            def close(self):
                self.stop_streaming()
                self._opened = False

            def start_streaming(self):
                self._streaming = True
                self._mark_stream_started()
                self._thread = AliveThread()

            def stop_streaming(self):
                self._streaming = False
                self._thread = None

            def reset_roi(self):
                self.restore_calls.append('reset_roi')
                self.roi = (0, 0, 64, 48)
                return self.roi

            def set_roi(self, x, y, width, height):
                self.restore_calls.append('set_roi')
                self.roi = (x, y, width, height)
                return self.roi

            def get_roi(self):
                x, y, width, height = self.roi
                return {
                    'offset_x': x, 'offset_y': y,
                    'width': width, 'height': height,
                }

            def get_sensor_size(self):
                return 64, 48

            def set_exposure(self, value):
                self.restore_calls.append('set_exposure')
                self.exposure = value

            def get_exposure(self):
                return self.exposure

            def set_gain(self, value):
                self.restore_calls.append('set_gain')
                self.gain = value

            def get_gain(self):
                return self.gain

            def get_exposure_limits(self):
                return 10.0, 500_000.0

            def get_gain_info(self):
                return {
                    'value': self.gain, 'min': 0, 'max': 30,
                    'step': 0.1, 'label': 'Gain', 'unit': 'dB',
                }

            def get_status(self):
                x, y, width, height = self.roi
                mono16 = self.device_index == 2
                return CameraStatus(
                    device_model=f'Test Camera {self.device_index}',
                    device_serial=f'SERIAL-{chr(ord("A") + self.device_index)}',
                    sensor_width=64, sensor_height=48,
                    width=width, height=height, offset_x=x, offset_y=y,
                    exposure_us=self.exposure, gain_db=self.gain,
                    pixel_format='Mono16' if mono16 else 'Mono8',
                    bit_depth=16 if mono16 else 8,
                    transport='USB3', backend='fake-switch',
                    is_connected=self._opened, is_streaming=self._streaming,
                )

            def get_supported_pixel_formats(self):
                symbolic = 'Mono16' if self.device_index == 2 else 'Mono8'
                return [{'value': 0, 'symbolic': symbolic}]

            def set_pixel_format(self, _value):
                self.restore_calls.append('set_pixel_format')
                if (self.device_index in
                        FakeSwitchCamera.rejected_pixel_format_indices):
                    raise RuntimeError('pixel format restore rejected')
                return True

            def get_supported_readout_configs(self):
                return []

            def get_readout_config(self):
                return {'port': 0, 'speed_index': 0, 'gain_index': 0}

            def set_readout_config(self, **_kwargs):
                self.restore_calls.append('set_readout_config')

        shared = {
            'mgr': None,
            'demo': False,
            'camera_index': 0,
            '_devices': devices,
            '_current_device_id': devices[0].stable_id,
            '_current_device_info': devices[0],
            'connection_state': 'disconnected',
            'status_text': 'Disconnected',
            '_panel_measured': False,
            '_cleanup_done': False,
        }
        with patch.dict(
                _camera_base._BACKEND_REGISTRY,
                {'fake-switch': FakeSwitchCamera}, clear=True):
            build_app(demo=False, shared=shared)

            async def exercise_switches():
                await shared['_reconnect']()
                self.assertEqual(
                    shared['_current_device_id'], devices[0].stable_id)

                background_a = np.zeros((48, 64), dtype=np.float32)
                reference_a = {
                    '_manual': False,
                    'centroid_x': 10,
                    'centroid_y': 12,
                }
                shared['dark_frame'] = background_a
                shared['_snap'] = reference_a

                FakeSwitchCamera.failed_indices.add(1)
                await shared['_reconnect'](devices[1])
                self.assertEqual(shared['connection_state'], 'disconnected')
                self.assertEqual(
                    shared['_current_device_id'], devices[0].stable_id)
                self.assertIs(shared['dark_frame'], background_a)
                self.assertEqual(shared['_snap'], reference_a)

                FakeSwitchCamera.failed_indices.clear()
                await shared['_reconnect'](devices[1])
                first_b_manager = shared['mgr']
                self.assertEqual(
                    shared['_current_device_id'], devices[1].stable_id)
                self.assertIsNone(shared['dark_frame'])
                self.assertIsNone(shared['_snap'])
                self.assertFalse(shared['_background_restored_from_cache'])
                snapshots = shared['_camera_snapshots_by_stable_id']
                self.assertIs(
                    snapshots[devices[0].stable_id]['dark_frame'],
                    background_a,
                )
                self.assertIn('reset_roi', first_b_manager.restore_calls)
                self.assertNotIn('set_roi', first_b_manager.restore_calls)
                self.assertNotIn('set_pixel_format',
                                 first_b_manager.restore_calls)
                self.assertNotIn('set_readout_config',
                                 first_b_manager.restore_calls)
                self.assertNotIn('set_exposure',
                                 first_b_manager.restore_calls)
                self.assertNotIn('set_gain', first_b_manager.restore_calls)

                background_b = np.ones((48, 64), dtype=np.float32)
                reference_b = {
                    '_manual': False,
                    'centroid_x': 20,
                    'centroid_y': 22,
                }
                shared['dark_frame'] = background_b
                shared['_snap'] = reference_b

                await shared['_reconnect'](devices[0])
                restored_a_manager = shared['mgr']
                self.assertEqual(
                    shared['_current_device_id'], devices[0].stable_id)
                self.assertIs(shared['dark_frame'], background_a)
                self.assertEqual(shared['_snap'], reference_a)
                self.assertTrue(shared['_background_restored_from_cache'])
                for operation in (
                        'set_roi', 'set_pixel_format',
                        'set_readout_config', 'set_exposure', 'set_gain'):
                    self.assertIn(
                        operation, restored_a_manager.restore_calls)

                await shared['_reconnect'](devices[1])
                restored_b_manager = shared['mgr']
                self.assertEqual(
                    shared['_current_device_id'], devices[1].stable_id)
                self.assertIs(shared['dark_frame'], background_b)
                self.assertEqual(shared['_snap'], reference_b)
                self.assertTrue(shared['_background_restored_from_cache'])
                for operation in (
                        'set_roi', 'set_pixel_format',
                        'set_readout_config', 'set_exposure', 'set_gain'):
                    self.assertIn(
                        operation, restored_b_manager.restore_calls)

                await shared['_reconnect'](devices[2])
                self.assertEqual(
                    shared['_current_device_id'], devices[2].stable_id)
                self.assertIsNone(shared['dark_frame'])
                self.assertIsNone(shared['_snap'])
                self.assertFalse(shared['_background_restored_from_cache'])
                snapshots = shared['_camera_snapshots_by_stable_id']
                self.assertIs(
                    snapshots[devices[0].stable_id]['dark_frame'],
                    background_a,
                )
                self.assertIs(
                    snapshots[devices[1].stable_id]['dark_frame'],
                    background_b,
                )

                background_c = np.full((48, 64), 2.0, dtype=np.float32)
                reference_c = {
                    '_manual': False,
                    'centroid_x': 30,
                    'centroid_y': 32,
                }
                shared['dark_frame'] = background_c
                shared['_snap'] = reference_c
                await shared['_reconnect'](devices[1])
                FakeSwitchCamera.rejected_pixel_format_indices.add(2)
                await shared['_reconnect'](devices[2])
                self.assertIsNone(shared['dark_frame'])
                self.assertEqual(shared['_snap'], reference_c)
                self.assertFalse(shared['_background_restored_from_cache'])
                cached_c = shared['_camera_snapshots_by_stable_id'][
                    devices[2].stable_id
                ]
                self.assertIsNone(cached_c['dark_frame'])
                self.assertEqual(cached_c['snap'], reference_c)

            with patch('live_profiler_web._camera_log') as camera_log:
                asyncio.run(exercise_switches())
            messages = [call.args[0] for call in camera_log.call_args_list]
            self.assertTrue(any(
                'target=fake-switch:serial:SERIAL-A' in message and
                'restored=background, alignment reference' in message
                for message in messages
            ))
            self.assertTrue(any(
                'target=fake-switch:serial:SERIAL-B' in message and
                'restored=background, alignment reference' in message
                for message in messages
            ))
            self.assertTrue(any(
                'target=fake-switch:serial:SERIAL-C' in message and
                'restored=alignment reference' in message and
                'cleared=background' in message
                for message in messages
            ))
            shared['_running'] = False
            if shared['mgr'] is not None:
                shared['mgr'].close()


if __name__ == '__main__':
    unittest.main()
