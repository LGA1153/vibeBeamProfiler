import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from beam_profiler import _camera_base
from beam_profiler._camera_base import (
    AcquisitionHealth,
    AutoExposureResult,
    AutoExposureStatus,
    BaseCamera,
    CameraError,
    DeviceInfo,
    enumerate_all_devices,
    enumerate_all_devices_with_errors,
)
from beam_profiler.camera_recovery import (
    RECONNECT_ATTEMPT_DELAYS, acquisition_fault_reason, camera_stale_timeout,
)
from beam_profiler.application_state import Reference
from beam_profiler.preferences import matching_devices
from beam_profiler.presentation import auto_exposure_notification
from tests.test_camera_commands import SessionTest
from tests.fake_camera import device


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
            AutoExposureStatus.RESOLUTION_LIMIT,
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
        self.assertEqual(matching_devices([moved], first.stable_id), [moved])

    def test_mac_is_used_when_serial_is_missing(self):
        device = make_device(serial='', mac='AA-BB-CC-DD-EE-FF')
        self.assertEqual(device.stable_id, 'fake:mac:aa:bb:cc:dd:ee:ff')
        self.assertEqual(device.stable_id, make_device(serial='', mac='aabbccddeeff').stable_id)

    def test_match_only_the_saved_identity_field_on_the_same_backend(self):
        before = make_device(serial='', mac='A0-B1-C2-D3-E4-F5')
        current = make_device(serial='A', mac='a0:b1:c2:d3:e4:f5')
        other = make_device(serial='B', mac=before.mac)
        different = make_device(serial='A', mac=current.mac, backend='other')
        before.verify_identity(current.backend, current.serial, current.mac)
        self.assertEqual(matching_devices([different, current], before.stable_id), [current])
        self.assertFalse(matching_devices([other, different], current.stable_id))
        with self.assertRaises(CameraError):
            current.verify_identity(other.backend, other.serial, other.mac)

    def test_placeholder_and_malformed_addresses_are_not_identities(self):
        for mac in ('00:00:00:00:00:00', 'ff:ff:ff:ff:ff:ff', 'invalid', 'aa:bb', '12:34:56:78:90:xy'):
            with self.subTest(mac=mac):
                self.assertIsNone(make_device(serial='Unknown', mac=mac).stable_id)

    def test_missing_or_duplicate_identity_is_not_auto_selected(self):
        unidentified = make_device(serial='', mac='N/A')
        self.assertIsNone(unidentified.stable_id)
        self.assertFalse(matching_devices([unidentified], None))
        duplicate_a = make_device(index=0)
        duplicate_b = make_device(index=1)
        self.assertEqual(len(matching_devices(
            [duplicate_a, duplicate_b], duplicate_a.stable_id)), 2)

    def test_unique_identity_is_safe_for_per_camera_state(self):
        device = make_device()
        self.assertEqual(
            matching_devices([device], device.stable_id), [device],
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
        self.camera._record_acquisition_error('FreeImageBuffer failed')
        self.assertIn('FreeImageBuffer failed',
                      acquisition_fault_reason(self.camera.get_acquisition_health(), 10_000))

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


    def test_standby_has_no_stream_fault(self):
        camera = BaseCamera()
        camera._opened = True
        self.assertIsNone(acquisition_fault_reason(camera.get_acquisition_health(), 10000,
                                                  expected_active=False))


class TestHeadlessRecovery(SessionTest):
    async def test_mac_recovery_after_serial_appears_preserves_state_and_later_stop(self):
        before = device('', mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [before]
        await self.cameras.refresh()
        s = await self.cameras.connect(before, start=True)
        await self.controls.set_exposure(s, 7200)
        await self.capture(s, 7)
        s.image.reference = Reference(3, 2)
        self.bus.devices = [device('B'), device('A', 1, mac='a0:b1:c2:d3:e4:f5')]
        self.cameras.recovery.delays = (0,)
        await self.recover(s)
        self.assertIs(self.cameras.active, s)
        self.assertEqual(s.identity, self.bus.devices[1].stable_id)
        self.assertEqual(s.config.status.exposure_us, 7200)
        self.assertEqual(s.image.reference, Reference(3, 2))
        self.assertIsNotNone(s.dark_frame)
        self.assertEqual(s.dark_frame.mean(), 7)
        self.assertNotIn(('B', 'open'), self.bus.events)
        await self.cameras.stop(s)
        self.assertFalse(self.cameras.preferences.last_camera.active)
        await self.cameras.disconnect(s)
        self.assertIsNone(self.cameras.preferences.last_camera)

    async def test_new_frame_before_recovery_gets_lock_preserves_healthy_stream(self):
        session = await self.cameras.connect(self.a, start=True)
        camera = session.manager
        events = self.bus.events.copy()
        async with self.cameras.operation_lock:
            for _ in range(3):
                camera._record_acquisition_error('Transient timeout')
            self.cameras.recovery.check()
            await asyncio.sleep(0)
            self.assertIsNotNone(session.recovery)
            camera.publish(23)
        await self.cameras.recovery.finish()
        self.assertIsNone(session.recovery)
        self.assertIs(self.cameras.active, session)
        self.assertIs(session.manager, camera)
        self.assertEqual(self.bus.events, events)
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().result.peak_fluence, 23)

    async def recover(self, source):
        source.manager.worker_alive = False
        self.cameras.recovery.check()
        task = source.recovery
        self.assertIsNotNone(task)
        self.cameras.recovery.check()
        self.assertIs(source.recovery, task)
        async with asyncio.timeout(3):
            await task
        self.assertIsNone(source.recovery)

    async def test_manual_retry_retains_failure_detail_and_never_picks_another_camera(self):
        s = await self.cameras.connect(self.a, start=True)
        self.bus.devices = [device('B')]
        with self.assertRaisesRegex(CameraError, 'identity unavailable'):
            await self.cameras.reconnect(s)
        self.assertEqual(s.phase, 'Disconnected')
        self.assertIn('identity unavailable', s.error)
        self.assertIsNone(s.manager)
        self.assertNotIn(('B', 'open'), self.bus.events)
        self.bus.devices = [self.a]
        await self.cameras.reconnect(s)
        self.assertEqual(s.phase, 'Standby')
        self.assertFalse(s.error)

    async def test_retry_exhaustion_then_reconnect_manual(self):
        s = await self.cameras.connect(self.a, start=True)
        self.cameras.recovery.delays = (0.,) * 5
        self.bus.devices.clear()
        with patch('beam_profiler.camera_recovery.camera_log') as log:
            await self.recover(s)
        self.assertEqual(self.bus.scans, 6)
        self.assertIn('5/5', str(log.call_args_list))
        self.assertIn('exhausted', s.error)
        self.assertEqual(s.phase, 'Disconnected')
        self.assertIsNone(s.manager)
        self.bus.devices = [self.a, self.b]
        await self.cameras.reconnect(s)
        self.assertEqual(s.phase, 'Standby')
        await self.cameras.start(s)
        self.assertIs(self.cameras.active, s)

    async def test_duplicate_identity_stops_at_first_scan_without_open(self):
        s = await self.cameras.connect(self.a, start=True)
        self.bus.devices = [self.a, device('A', 1)]
        await self.recover(s)
        self.assertIn('Ambiguous', s.error)
        self.assertEqual(self.bus.scans, 2)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)
        self.assertFalse(self.bus.opened)

    async def test_no_original_identity_never_reopens_even_if_model_matches(self):
        self.bus.devices = [device('')]
        await self.cameras.refresh()
        s = await self.cameras.connect(self.bus.devices[0], start=True)
        self.bus.devices = [self.a]
        await self.recover(s)
        self.assertFalse(self.bus.opened)
        self.assertIn('stable', s.error)
        self.assertNotIn(('A', 'open'), self.bus.events)

    async def test_reordered_handle_cannot_restore_settings_to_another_camera(self):
        s = await self.cameras.connect(self.a, start=True)
        self.cameras.recovery.delays = (0.,) * 2
        original = self.driver.open

        def reorder(camera, device_index=0, **kwargs):
            self.bus.devices = [device('B'), device('A', 1)]
            original(camera, 0)

        self.bus.events.clear()
        with patch.object(self.driver, 'open', reorder):
            await self.recover(s)
        self.assertIsNone(s.manager)
        self.assertEqual([event for serial, event in self.bus.events if serial == 'B'],
                         ['open', 'read', 'close'])
        self.assertIn('identity', s.error)
        self.assertIsNone(self.cameras.active)

    async def test_recovery_restores_parameters_and_image_state_without_new_startup_choice(self):
        a = await self.cameras.connect(self.a, start=True)
        await self.controls.set_exposure(a, 12345)
        await self.controls.set_gain(a, 3)
        await self.controls.set_roi(a, 20, 15, 16, 12)
        await self.capture(a, 6)
        a.image.reference = Reference(4, 8)
        await self.cameras.connect(self.b)
        pref = self.cameras.preferences
        original = a.manager
        await self.recover(a)
        self.assertIsNot(a.manager, original)
        self.assertEqual(a.config.roi, (12, 9, 16, 12))
        self.assertEqual(a.config.status.exposure_us, 12345)
        self.assertEqual(a.config.status.gain_value, 3)
        self.assertEqual(a.image.reference, Reference(4, 8))
        self.assertEqual(a.dark_frame.mean(), 6)
        self.assertEqual(self.cameras.preferences, pref)

    async def test_failed_restore_clears_only_incompatible_image_state(self):
        a = await self.cameras.connect(self.a, start=True)
        await self.capture(a)
        a.image.reference = Reference(3, 7)
        self.bus.failures.add(('A', 'format'))
        await self.recover(a)
        self.assertIsNone(a.image.background)
        self.assertTrue(any('Cleared incompatible background' in t for t, _ in self.cameras.notifications))
        self.assertIsNotNone(a.image.reference)
        self.bus.failures = {('A', 'roi')}
        await self.recover(a)
        self.assertIsNone(a.image.reference)

    async def test_release_failure_preserves_exact_handle_and_stops_attempts(self):
        a = await self.cameras.connect(self.a, start=True)
        handle = a.manager
        self.bus.failures.add(('A', 'close'))
        await self.recover(a)
        self.assertEqual(a.phase, 'Release failed')
        self.assertIs(a.manager, handle)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)
        self.assertEqual(self.bus.scans, 1)
