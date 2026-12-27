"""End-to-end session operations without NiceGUI or real drivers."""

import asyncio
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import ANY, Mock

import numpy as np

from beam_profiler._camera_base import CameraError, CameraStopError
from beam_profiler.application_state import Reference
from beam_profiler.auto_exposure import AutoExposureStatus
from beam_profiler.camera_session import CameraSessionController
from beam_profiler.preferences import StartupPreferences
from tests.fake_camera import FakeBus, Gate


class SessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus = FakeBus('A', 'B')
        self.driver = self.bus.install(self)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cameras = CameraSessionController(self.folder)
        self.addAsyncCleanup(self.cleanup_cameras)
        self.controls = self.cameras.controls
        self.stream = self.cameras.measurements
        await self.cameras.refresh()
        self.a, self.b = self.cameras.devices

    async def cleanup_cameras(self):
        self.bus.failures.clear()
        for gate in self.bus.gates.values():
            gate.release.set()
        await self.cameras.disconnect_all()
        await self.cameras.recovery.finish()
        self.assertFalse(self.bus.opened)

    async def capture(self, session, value=1):
        x, y, w, h = session.config.roi
        session.manager.capture_dark_frame = Mock(return_value=np.full((h, w), value))
        self.assertTrue(await self.controls.capture_background(session))
        session.manager.capture_dark_frame.assert_called_once_with(10, cancel=ANY)


class TestSingleCamera(SessionTest):
    async def test_idle_standby_active_and_back_with_one_handle(self):
        self.assertIsNone(self.stream.analysis_job())
        s = await self.cameras.connect(self.a)
        self.assertFalse(s.desired_active)
        self.assertIsNone(self.stream.analysis_job())
        self.assertFalse(self.bus.streaming)
        await self.cameras.start(s)
        self.assertTrue(s.desired_active)
        self.assertFalse(self.stream.analysis.process_next())
        s.manager.publish()
        self.assertTrue(self.stream.analysis.process_next())
        previous = self.stream.latest_analysis().frame_snapshot
        await self.cameras.stop(s)
        self.assertIsNone(self.stream.latest_analysis())
        self.assertIsNone(s.manager.get_frame_snapshot())
        self.assertIsNone(s.manager.get_latest_frame_info())
        self.assertEqual(previous.frame[0, 0], 1)
        self.assertTrue(s.manager.is_open)
        self.cameras.recovery.check()
        self.assertFalse(self.cameras.recovery.tasks)
        await self.cameras.start(s)
        self.assertFalse(self.stream.analysis.process_next())
        self.assertIsNone(self.stream.latest_analysis())
        s.manager.publish(17)
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().result.peak_fluence, 17)
        await self.cameras.disconnect(s)
        await self.cameras.disconnect(s)
        self.assertIsNone(self.stream.analysis_job())
        self.assertFalse(self.bus.opened)
        actions = [name for _, name in self.bus.events if name != 'read']
        self.assertEqual(actions, ['open', 'start', 'stop', 'start', 'stop', 'close'])

    async def test_standby_can_be_configured_but_cannot_use_frame_commands(self):
        s = await self.cameras.connect(self.a)
        await self.controls.set_exposure(s, 4000)
        await self.controls.set_gain(s, 2)
        await self.controls.set_roi(s, 24, 16, 32, 16)
        self.assertEqual(s.config.status.exposure_us, 4000)
        self.assertEqual(s.config.status.gain_value, 2)
        self.assertEqual(s.config.roi, (8, 8, 32, 16))
        self.assertFalse(await self.controls.capture_background(s))
        with self.assertRaises(CameraError):
            await self.controls.auto_expose(s)
        self.assertNotIn(('A', 'start'), self.bus.events)

    async def test_disconnected_image_is_isolated_until_cache_is_adopted(self):
        s = await self.cameras.connect(self.a, start=True)
        await self.capture(s, 7)
        await self.cameras.disconnect(s)
        with self.assertRaisesRegex(CameraError, 'session has changed'):
            self.controls.clear_background(s)
        s.image.set_background(None)
        new = await self.cameras.connect(self.a)
        self.assertEqual(new.dark_frame[0, 0], 7)
        self.assertNotIn(new.identity, self.cameras._cache)
        self.controls.clear_background(new)
        await self.cameras.disconnect(new)
        self.assertIsNone((await self.cameras.connect(self.a)).dark_frame)

    async def test_rejected_writes_show_actual_values_and_preserve_reference(self):
        s = await self.cameras.connect(self.a, start=True)
        s.image.reference = Reference(10, 10)
        self.bus.failures.add(('A', 'gain'))
        with self.assertRaises(CameraError):
            await self.controls.set_gain(s, 2.5)
        self.assertEqual(s.config.status.gain_value, 0.0)
        self.assertEqual(s.image.reference, Reference(10, 10))
        self.assertTrue(s.manager.is_streaming)

    async def test_exposure_and_gain_start_with_only_new_frames(self):
        s = await self.cameras.connect(self.a, start=True)
        self.stream.configure(average=True)

        def publish(peak):
            pixels = np.zeros((48, 64), np.float32)
            pixels[18:24, 25:31] = peak
            s.manager._publish_frame(pixels, {})

        for write, value in ((self.controls.set_exposure, 10000), (self.controls.set_gain, 2)):
            with self.subTest(setting=write.__name__):
                publish(40)
                self.assertTrue(self.stream.analysis.process_next())
                # An unprocessed frame may already be waiting in the driver.
                publish(50)
                generation = s.manager.frame_progress[0]
                await write(s, value)
                self.assertGreater(s.manager.frame_progress[0], generation)
                self.assertFalse(self.stream.analysis.process_next())
                self.assertIsNone(self.stream.latest_analysis())
                publish(100)
                self.assertTrue(self.stream.analysis.process_next())
                avg = self.stream.latest_analysis().statistics
                self.assertEqual((avg.sample_count, avg.peak_fluence), (1, 100))

    async def test_stop_retry_after_failed_single_grab_verifies_changed_exposure(self):
        s = await self.cameras.connect(self.a, start=True)
        await self.capture(s)

        def failed_adjustment():
            s.manager.exposure = 14000
            s.manager._stop_error = 'single grab stop failed'
            raise CameraStopError(s.manager.stop_error)

        s.manager.auto_exposure = failed_adjustment
        with self.assertRaises(CameraStopError):
            await self.controls.auto_expose(s)
        self.assertEqual(s.phase, 'Stop failed')
        s.manager.stop_streaming = Mock(side_effect=lambda: setattr(s.manager, '_stop_error', None))
        await self.cameras.stop(s)
        self.assertEqual(s.phase, 'Standby')
        self.assertEqual(s.config.status.exposure_us, 14000)
        self.assertIn('exposure change', s.image.stale_reasons)
        self.assertIsNone(self.stream.analysis_job())

    async def test_no_automatic_rollback_write_before_single_grab_stop_is_confirmed(self):
        session = await self.cameras.connect(self.a, start=True)
        camera = session.manager
        camera._get_auto_exposure_max_value = lambda: 255

        def grab(**kwargs):
            if camera.exposure == 5000:
                return np.full((48, 64), 100, np.float32)
            camera._stop_error = 'Single grab could not stop'
            raise CameraStopError(camera.stop_error)

        camera._grab_single_frame = grab
        self.addCleanup(setattr, camera, '_stop_error', None)
        with self.assertRaises(CameraStopError):
            await self.controls.auto_expose(session)
        self.assertEqual(self.bus.events.count(('A', 'exposure')), 1)
        self.assertFalse(camera.is_streaming)
        self.assertTrue(session.stop_required)

    async def test_failed_auto_rollback_reports_actual_readback(self):
        session = await self.cameras.connect(self.a, start=True)
        camera = session.manager
        camera._get_auto_exposure_max_value = lambda: 255
        camera._grab_single_frame = Mock(return_value=np.full((48, 64), 100, np.float32))

        def write(exposure):
            if exposure == 5000:
                raise CameraError('Rollback rejected')
            camera.exposure = exposure
            raise CameraError('Readback failed after write')

        camera.set_exposure = write
        result = await self.controls.auto_expose(session)
        self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
        self.assertNotEqual(camera.exposure, 5000)
        self.assertEqual(result.exposure_us, session.config.status.exposure_us)
        self.assertEqual(result.exposure_us, camera.exposure)
        self.assertIn('Rollback rejected', result.detail)

    async def test_stop_retry_requires_readback_before_start(self):
        s = await self.cameras.connect(self.a, start=True)
        self.bus.failures.add(('A', 'stop'))
        with self.assertRaises(CameraStopError):
            await self.controls.set_exposure(s, 7000)
        self.assertNotIn(('A', 'exposure'), self.bus.events)
        self.bus.failures = {('A', 'read')}
        with self.assertRaisesRegex(CameraError, 'readback'):
            await self.cameras.stop(s)
        self.assertEqual(s.phase, 'Readback failed')
        with self.assertRaises(CameraError):
            await self.cameras.start(s)
        self.assertFalse(self.bus.streaming)

    async def test_readback_failure_keeps_a_releasable_non_analyzing_handle(self):
        s = await self.cameras.connect(self.a, start=True)
        self.bus.failures.add(('A', 'read'))
        with self.assertRaisesRegex(CameraError, 'readback'):
            await self.controls.set_exposure(s, 7500)
        self.assertTrue(s.manager.is_open)
        self.assertFalse(s.manager.is_streaming)
        self.assertIsNone(self.stream.analysis_job())
        self.assertEqual(s.phase, 'Readback failed')

    async def test_partial_roi_failure_reads_back_actual_geometry(self):
        s = await self.cameras.connect(self.a, start=True)
        s.image.reference = Reference(20, 20)

        def fail(*roi):
            s.manager.roi = (0, 0, 28, 14)
            s.manager.exposure = 4400
            raise CameraError('partial ROI')

        s.manager.set_roi = fail
        with self.assertRaisesRegex(CameraError, 'partial'):
            await self.controls.set_roi(s, 18, 10, 32, 16)
        self.assertEqual(s.config.roi, (0, 0, 28, 14))
        self.assertEqual(s.config.status.exposure_us, 4400)
        self.assertIsNone(s.image.reference)
        self.assertTrue(s.manager.is_streaming)

    async def test_roi_translation_cropping_and_config_load_are_independent(self):
        s = await self.cameras.connect(self.a, start=True)
        await self.capture(s)
        s.image.reference = Reference(24, 16)
        await self.controls.set_roi(s, 24, 16, 32, 16)
        self.assertEqual(s.image.reference, Reference(16, 8))
        self.assertEqual(s.dark_frame.shape, (16, 32))
        await self.controls.set_roi(s, 48, 40, 16, 8)
        self.assertIsNone(s.image.reference)
        await self.capture(s)
        await self.controls.reset_roi(s)
        self.assertIsNone(s.dark_frame)
        self.assertIsNotNone(s.image.background)

    async def test_auto_exposure_and_background_are_serialized(self):
        s = await self.cameras.connect(self.a, start=True)
        gate = Gate()
        calling_thread = threading.current_thread()

        def adjust():
            self.assertIsNot(threading.current_thread(), calling_thread)
            self.assertFalse(s.manager.is_streaming)
            gate.wait()
            s.manager.exposure = 4400
            return 4400

        s.manager.auto_exposure = adjust
        pending = asyncio.create_task(self.controls.auto_expose(s))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            self.assertIsNone(self.stream.analysis_job())
            self.cameras.recovery.check()
            self.assertFalse(self.cameras.recovery.tasks)
            background = asyncio.create_task(self.controls.capture_background(s))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        self.assertEqual(await pending, 4400)
        self.assertFalse(await background)
        self.assertEqual(s.config.status.exposure_us, 4400)
        self.assertTrue(s.manager.is_streaming)

    async def test_stop_during_temporary_pause_prevents_restart(self):
        session = await self.cameras.connect(self.a, start=True)
        gate = self.bus.gates['A', 'format'] = Gate()
        change = asyncio.create_task(self.controls.set_pixel_format(session, 'Mono12'))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            stop = asyncio.create_task(self.cameras.stop(session))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        await asyncio.gather(change, stop)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        self.assertEqual(session.config.status.pixel_format, 'Mono12')
        self.assertEqual(session.phase, 'Standby')
        self.assertFalse(session.desired_active)
        self.assertIsNone(self.stream.analysis_job())
        self.assertFalse(StartupPreferences.read(self.cameras.preferences_path).last_camera.active)

    async def test_capture_discarded_for_clear_setting_change_or_disconnect(self):
        s = await self.cameras.connect(self.a, start=True)
        for action in ('clear', 'settings', 'disconnect'):
            gate = Gate()
            def capture(count, *, cancel):
                gate.wait()
                return np.ones((48, 64))
            s.manager.capture_dark_frame = capture
            task = asyncio.create_task(self.controls.capture_background(s))
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
                if action == 'clear':
                    self.controls.clear_background(s)
                elif action == 'settings':
                    self.stream.configure(threshold=10)
                else:
                    closing = asyncio.create_task(self.cameras.disconnect(s))
                    await asyncio.sleep(0)
            finally:
                gate.release.set()
            self.assertFalse(await task)
            if action == 'disconnect':
                await closing
            self.assertIsNone(s.image.background)

    async def test_failed_stop_retains_manager_and_refuses_start_until_confirmed(self):
        s = await self.cameras.connect(self.a, start=True)
        original = s.manager
        self.bus.failures.add(('A', 'stop'))
        with self.assertRaises(CameraStopError):
            await self.cameras.disconnect(s)
        self.assertIs(s.manager, original)
        self.assertIsNone(self.stream.analysis_job())
        self.assertNotIn(('A', 'close'), self.bus.events)
        with self.assertRaises(CameraError):
            await self.cameras.start(s)
        self.bus.failures.clear()
        await self.cameras.stop(s)
        await self.cameras.start(s)
        self.assertIs(s.manager, original)

    async def test_clear_during_automatic_and_manual_recovery_is_final(self):
        s = await self.cameras.connect(self.a, start=True)
        for automatic in (False, True):
            await self.capture(s)
            s.image.reference = Reference(10, 10)
            gate = self.bus.gates['A', 'open'] = Gate()
            if automatic:
                s.manager.worker_alive = False
                self.cameras.recovery.check()
                operation = s.recovery
            else:
                operation = asyncio.create_task(self.cameras.reconnect(s))
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
                self.controls.clear_background(s)
                s.image.reference = None
            finally:
                gate.release.set()
            await operation
            self.assertIs(self.cameras.active, s)
            self.assertIsNone(s.image.background)
            self.assertIsNone(s.image.reference)
