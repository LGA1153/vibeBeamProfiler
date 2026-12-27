"""End-to-end session operations without NiceGUI or real drivers."""

import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import ANY, Mock, patch

import numpy as np

from beam_profiler._camera_base import CameraError, CameraStopError
from beam_profiler.application_state import Reference
from beam_profiler.auto_exposure import AutoExposureResult, AutoExposureStatus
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
                self.assertEqual(s.manager._expected_exposure_us, s.config.status.exposure_us)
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

        def failed_adjustment(*, cancel):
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

    async def test_final_auto_exposure_mismatch_discards_the_previous_peak(self):
        session = await self.cameras.connect(self.a, start=True)
        camera = session.manager
        original = session.config.status
        camera.get_exposure_limits = Mock(return_value=(1, 2_000_000_000))
        camera.get_gain_info = Mock(return_value={'value': 1})
        for backend, trial in (('fake', 5000), ('photometrics', 1_000_000_000)):
            with self.subTest(backend=backend):
                camera.get_status = Mock(return_value=replace(
                    original, backend=backend, gain_index=1, exposure_us=trial + 1))
                camera.auto_exposure = Mock(return_value=AutoExposureResult(
                    AutoExposureStatus.CONVERGED, trial, 215, 255, 1))
                result = await self.controls.auto_expose(session)
                self.assertEqual(result.status, AutoExposureStatus.EXPOSURE_WRITE_FAILED)
                self.assertEqual(result.exposure_us, trial + 1)
                self.assertIsNone(result.peak_value)
                self.assertIn(str(trial + 1), result.detail)

    async def test_reconnect_cannot_silently_ignore_a_pvcam_exposure_tick(self):
        status, write = self.driver.get_status, self.driver.set_exposure
        with (patch.object(self.driver, 'get_profiler_status', lambda cam: replace(
                status(cam), backend='photometrics', gain_index=1)),
              patch.object(self.driver, 'get_gain_info', return_value={'value': 1}),
              patch.object(self.driver, 'get_exposure_limits', return_value=(1, 2_000_000))):
            session = await self.cameras.connect(self.a, start=True)
            await self.controls.set_exposure(session, 1_000_000)
            await self.capture(session)
            self.cameras.notifications.clear()
            with patch.object(self.driver, 'set_exposure', lambda cam, value: write(cam, value + 1)):
                await self.cameras.reconnect(session)
            self.assertEqual(session.config.status.exposure_us, 1_000_001)
            self.assertTrue(any('1000001' in msg and '1000000' in msg
                                for msg, kind in self.cameras.notifications if kind == 'warning'))
            self.assertIsNone(session.dark_frame)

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

    async def test_stop_retry_finishes_initial_connection_and_remembers_standby(self):
        self.bus.devices[0] = replace(self.a, model='MV-CS200-10UM')
        self.bus.failures = {('A', 'start'), ('A', 'stop')}
        await self.cameras.startup(0)
        s, = self.cameras.sessions.values()
        self.assertEqual(s.phase, 'Stop failed')
        self.assertIsNone(s.config)
        self.assertIsNone(self.stream.analysis_job())
        self.bus.failures.clear()
        await self.cameras.stop(s)
        self.assertEqual(s.phase, 'Standby')
        self.assertEqual((s.image.pixel_size_um, s.image.display_unit), (2.4, 'um'))
        self.assertFalse(self.cameras.startup_error)
        self.assertEqual(self.cameras.preferences.last_camera.identity, s.identity)
        self.assertFalse(self.cameras.preferences.last_camera.active)
        await self.cameras.start(s)
        self.assertTrue(self.cameras.preferences.last_camera.active)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)

    async def test_failed_initial_start_cannot_forget_the_verified_readout_during_stop_retry(self):
        self.bus.failures = {('A', 'start'), ('A', 'stop')}
        readout = dict(port=1, speed_index=2, gain_index=3)
        with patch.object(self.driver, 'get_readout_config', lambda cam: readout.copy()):
            with self.assertRaises(CameraStopError):
                await self.cameras.connect(self.a, start=True)
            s, = self.cameras.sessions.values()
            self.assertEqual(s.phase, 'Stop failed')
            self.bus.failures.clear()
            readout.clear()
            with self.assertRaisesRegex(CameraError, 'Missing readout index: port'):
                await self.cameras.stop(s)
            self.assertEqual(s.phase, 'Readback failed')
            self.assertIsNone(s.config)
            self.assertIsNone(self.cameras.preferences.last_camera)
            with self.assertRaises(CameraError):
                await self.cameras.start(s)
            self.assertFalse(self.bus.streaming)
            self.assertIsNone(self.stream.analysis_job())
            readout.update(port=1, speed_index=2, gain_index=3)
            await self.cameras.reconnect(s)
            self.assertEqual(s.phase, 'Standby')
            self.assertEqual(s.config.readout, readout)
            self.assertIsNone(s.pending_connection)

    async def test_stop_retry_adopts_only_compatible_cache_and_preserves_newer_selection(self):
        old = await self.cameras.connect(self.a, start=True)
        old.image.set_pitch(3.45)
        old.image.set_unit('mm')
        old.image.reference = Reference(12, 7)
        await self.capture(old, 7)
        await self.cameras.disconnect(old)
        self.bus.failures = {('A', 'start'), ('A', 'stop')}
        with self.assertRaises(CameraStopError):
            await self.cameras.connect(self.a, start=True)
        s, = self.cameras.sessions.values()
        self.assertIn(s.identity, self.cameras._cache)
        other = await self.cameras.connect(self.b)
        self.bus.failures.clear()
        await self.cameras.stop(s)
        self.assertEqual(self.cameras.preferences.last_camera.identity, other.identity)
        self.assertEqual((s.image.pixel_size_um, s.image.display_unit), (3.45, 'mm'))
        self.assertEqual(s.image.reference, Reference(12, 7))
        self.assertTrue(s.image.restored)
        self.assertEqual(s.dark_frame.mean(), 7)
        self.assertNotIn(s.identity, self.cameras._cache)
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

    async def test_config_load_with_failed_validation_cannot_revalidate_an_old_background(self):
        self.controls.config_path.write_bytes(b'camera features')
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                s = await self.cameras.connect(self.a, start=True)
                await self.capture(s, 7)
                known = s.config
                camera = s.manager
                camera.supports_config_files = True

                def load(path):
                    # The SDK can apply black level and other untracked settings
                    # before either rejecting the file or breaking manual mode.
                    camera.get_profiler_status = Mock(side_effect=CameraError('Unsafe trigger mode'))
                    return accepted

                camera.load_config = load
                with self.assertRaisesRegex(CameraError, 'Unsafe trigger mode'):
                    await self.controls.load_config(s)
                self.assertIs(s.config, known)
                self.assertEqual(s.phase, 'Readback failed')
                self.assertIsNone(self.stream.analysis_job())
                self.assertFalse(self.bus.streaming)
                await self.cameras.reconnect(s)
                self.assertEqual(s.phase, 'Standby')
                self.assertEqual(s.dark_frame.mean(), 7)
                reasons = s.image.stale_reasons
                await self.cameras.start(s)
                await self.capture(s, 8)
                self.assertFalse(s.image.stale_reasons)
                await self.cameras.disconnect(s)
                self.assertIn('camera config load', reasons)

    async def test_conflicting_pvcam_depth_preserves_previous_config_and_stays_idle(self):
        s = await self.cameras.connect(self.a, start=True)
        known = s.config
        s.manager.get_status = Mock(return_value=replace(
            known.status, backend='photometrics', pixel_format='Mono16', bit_depth=16, gain_index=1))
        s.manager.get_gain_info = Mock(return_value={'value': 1, 'min': 1, 'max': 4, 'step': 1})
        s.manager.get_readout_config = Mock(return_value=dict(
            port=0, speed_index=1, gain_index=1, bit_depth=12))
        with self.assertRaisesRegex(CameraError, 'Inconsistent PVCAM bit depth'):
            await self.controls.set_exposure(s, 5100)
        self.assertIs(s.config, known)
        self.assertEqual(s.phase, 'Readback failed')
        self.assertFalse(s.stop_required or s.desired_active or s.busy)
        self.assertFalse(self.bus.streaming)
        self.assertIsNone(self.stream.analysis_job())
        await self.cameras.reconnect(s)
        await self.cameras.start(s)
        self.assertTrue(s.manager.is_streaming)

    async def test_incomplete_readout_blocks_resume_until_reconnected(self):
        s = await self.cameras.connect(self.a, start=True)
        known = s.config
        s.manager.get_readout_config = Mock(return_value={'gain_index': 1})
        with self.assertRaisesRegex(CameraError, 'readback.*port'):
            await self.controls.set_readout(s, {'port': 0, 'speed_index': 2, 'gain_index': 1})
        self.assertIs(s.config, known)
        self.assertEqual(s.phase, 'Readback failed')
        self.assertFalse(s.stop_required or s.desired_active or s.busy)
        self.assertFalse(self.bus.streaming)
        self.assertIsNone(self.stream.analysis_job())
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        with self.assertRaises(CameraError):
            await self.cameras.start(s)
        await self.cameras.reconnect(s)
        self.assertEqual(s.phase, 'Standby')
        await self.cameras.start(s)
        self.assertTrue(s.manager.is_streaming)

    async def test_readout_that_disappears_after_a_different_write_stops_acquisition(self):
        s = await self.cameras.connect(self.a, start=True)
        await self.controls.set_readout(s, {'port': 1, 'speed_index': 0, 'gain_index': 1})
        previous = s.config
        s.manager.get_readout_config = Mock(return_value={})
        with self.assertRaisesRegex(CameraError, 'readback'):
            await self.controls.set_gain(s, 1)
        self.assertIs(s.config, previous)
        self.assertEqual(s.phase, 'Readback failed')
        self.assertFalse(self.bus.streaming)

    async def test_partial_readout_write_still_requires_all_requested_indices(self):
        s = await self.cameras.connect(self.a, start=True)
        previous = s.config

        def partial_write(**requested):
            s.manager.readout = {'port': requested['port']}
            raise CameraError('speed write failed')

        s.manager.set_readout_config = partial_write
        with self.assertRaisesRegex(CameraError, 'readback.*speed_index'):
            await self.controls.set_readout(s, {'port': 1, 'speed_index': 2, 'gain_index': 1})
        self.assertIs(s.config, previous)
        self.assertEqual(s.phase, 'Readback failed')
        self.assertFalse(self.bus.streaming)
        self.assertIsNone(self.stream.analysis_job())

    async def test_rejected_readout_with_complete_readback_can_resume_actual_settings(self):
        s = await self.cameras.connect(self.a, start=True)
        actual = {'port': 1, 'speed_index': 0, 'gain_index': 1}

        def partial_write(**requested):
            s.manager.readout = actual.copy()
            raise CameraError('speed write failed')

        s.manager.set_readout_config = partial_write
        with self.assertRaisesRegex(CameraError, 'speed write failed'):
            await self.controls.set_readout(s, {'port': 1, 'speed_index': 2, 'gain_index': 1})
        self.assertEqual(s.config.readout, actual)
        self.assertEqual(s.phase, 'Active')
        self.assertTrue(s.manager.is_streaming)
        self.assertIs(self.stream.analysis_job()[0], s.manager)

    async def test_missing_readout_labels_do_not_block_valid_indices(self):
        s = await self.cameras.connect(self.a, start=True)
        selected = {'port': 0, 'speed_index': 0, 'gain_index': 1}
        await self.controls.set_readout(s, {**selected, 'port_name': 'Fast port'})
        self.assertEqual(s.config.readout, selected)
        self.assertIs(self.cameras.active, s)
        self.assertTrue(s.manager.is_streaming)

    async def test_invalid_readout_indices_never_reach_a_running_stream(self):
        for invalid in ({'port': -1}, {'gain_index': 0}, {'speed_index': float('nan')},
                        {'speed_index': 1.5}, {'port': False}, {'gain_index': True}):
            with self.subTest(invalid=invalid):
                s = await self.cameras.connect(self.a, start=True)
                previous = s.config
                s.manager.get_readout_config = Mock(return_value=invalid)
                with self.assertRaisesRegex(CameraError, 'readback'):
                    await self.controls.set_gain(s, 1)
                self.assertIs(s.config, previous)
                self.assertEqual(s.phase, 'Readback failed')
                self.assertFalse(self.bus.streaming)
                await self.cameras.disconnect(s)

    async def test_invalid_status_cannot_replace_the_last_good_configuration(self):
        for changes in ({'exposure_us': -1}, {'exposure_us': float('nan')},
                        {'gain_db': float('inf')}, {'width': -1}, {'offset_y': -1},
                        {'width': float('nan')}, {'offset_x': 1}, {'height': 49},
                        {'bit_depth': 0}, {'bit_depth': float('nan')}, {'bit_depth': True},
                        {'width': True}, {'sensor_width': float('nan')},
                        {'reverse': (True,)}, {'reverse': ('False', False)},
                        {'offset_x': np.uint8(224), 'width': np.uint8(64)}):
            with self.subTest(changes=changes):
                s = await self.cameras.connect(self.a, start=True)
                known = s.config
                s.manager.get_status = Mock(return_value=replace(known.status, **changes))
                with self.assertRaisesRegex(CameraError, 'readback'):
                    await self.controls.set_exposure(s, 7100)
                self.assertIs(s.config, known)
                self.assertFalse(s.busy or s.stop_required or s.desired_active)
                self.assertEqual(s.phase, 'Readback failed')
                self.assertFalse(self.bus.streaming)
                self.assertIsNone(self.stream.analysis_job())
                await self.cameras.disconnect(s)

    async def test_later_setting_does_not_change_the_result_of_a_delayed_command(self):
        session = await self.cameras.connect(self.a, start=True)
        gate = self.bus.gates['A', 'exposure'] = Gate()
        waiting, finish = asyncio.Event(), asyncio.Event()
        resume = self.cameras._finish_pause

        async def delayed_resume(source):
            waiting.set()
            await finish.wait()
            await resume(source)

        self.cameras._finish_pause = delayed_resume
        first = asyncio.create_task(self.controls.set_exposure(session, 7100))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            stop = asyncio.create_task(self.cameras.stop(session))
            await asyncio.sleep(0)
            gate.release.set()
            await asyncio.wait_for(waiting.wait(), 2)
            await stop
            self.assertEqual(await self.controls.set_exposure(session, 5200), 5200)
        finally:
            gate.release.set()
            finish.set()
        self.assertEqual(await first, 7100)
        self.assertEqual(session.config.status.exposure_us, 5200)
        self.assertFalse(self.bus.streaming)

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

        def adjust(*, cancel):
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

    async def test_stop_during_first_trial_skips_retries_and_the_next_exposure(self):
        session = await self.cameras.connect(self.a, start=True)
        manager = session.manager
        manager._get_auto_exposure_max_value = lambda: 255
        gate = Gate()

        def capture(**kwargs):
            gate.wait()
            raise TimeoutError('Trial timed out')

        manager._grab_single_frame = Mock(side_effect=capture)
        adjustment = asyncio.create_task(self.controls.auto_expose(session))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            stop = asyncio.create_task(self.cameras.stop(session))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        result, _ = await asyncio.gather(adjustment, stop)
        self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
        self.assertEqual(result.exposure_us, 5000)
        manager._grab_single_frame.assert_called_once()
        self.assertNotIn(('A', 'exposure'), self.bus.events)
        self.assertEqual(session.phase, 'Standby')
        self.assertIsNone(self.stream.analysis_job())
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_switch_during_second_trial_restores_the_original_before_starting_other_camera(self):
        session = await self.cameras.connect(self.a, start=True)
        other = await self.cameras.connect(self.b)
        manager = session.manager
        manager._get_auto_exposure_max_value = lambda: 255
        gate = Gate()

        def capture(**kwargs):
            if manager.exposure != 5000:
                gate.wait()
            return np.full((48, 64), 100, np.float32)

        manager._grab_single_frame = Mock(side_effect=capture)
        adjustment = asyncio.create_task(self.controls.auto_expose(session))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            self.assertNotEqual(manager.exposure, 5000)
            switch = asyncio.create_task(self.cameras.start(other))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        result, _ = await asyncio.gather(adjustment, switch)
        self.assertEqual(result.status, AutoExposureStatus.CANCELLED)
        self.assertEqual(manager._grab_single_frame.call_count, 2)
        self.assertEqual(session.config.status.exposure_us, 5000)
        self.assertEqual(manager.exposure, 5000)
        self.assertEqual(self.bus.events[-3:], [('A', 'exposure'), ('A', 'read'), ('B', 'start')])
        self.assertEqual(self.bus.peak_streams, 1)
        self.assertIs(self.cameras.active, other)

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
