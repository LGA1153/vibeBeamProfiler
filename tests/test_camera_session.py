import asyncio
from dataclasses import replace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from beam_profiler._camera_base import BaseCamera, CameraError, FrameSnapshot
from beam_profiler.analysis_service import frame_conversion_warning
from beam_profiler.application_state import BackgroundSnapshot, ImageState, Reference
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_operations import run_io
from beam_profiler.presentation import Units
from tests.fake_camera import Gate, device
from tests.test_camera_commands import SessionTest


class TestBackgroundGeometry(unittest.TestCase):
    def test_equal_size_movement_cannot_use_old_roi_background(self):
        pixels = np.full((16, 16), 10, dtype=np.float32)
        saved = BackgroundSnapshot(pixels, 'A', (0, 0, 16, 16), 'Mono8', 5000, 0, {}, 10)
        self.assertIsNone(saved.for_roi('A', (32, 32, 16, 16)))
        np.testing.assert_array_equal(saved.for_roi('A', (0, 0, 16, 16)), pixels)

    def test_covering_background_crops_by_sensor_coordinates(self):
        pixels = np.arange(48 * 64).reshape(48, 64)
        saved = BackgroundSnapshot(pixels, 'A', (0, 0, 64, 48), 'Mono8', 5000, 0, {}, 0)
        cropped = saved.for_roi('A', (10, 8, 16, 12))
        np.testing.assert_array_equal(cropped, pixels[8:20, 10:26])
        self.assertTrue(np.shares_memory(cropped, pixels))
        self.assertIsNone(saved.for_roi('B', (10, 8, 16, 12)))

    def test_background_timeout_does_not_average_cached_frame(self):
        camera = BaseCamera()
        camera.get_exposure = Mock(return_value=1000)
        camera.get_frame_snapshot = Mock(return_value=None)
        self.assertIsNone(camera.capture_dark_frame(2))
        self.assertEqual(camera.get_frame_snapshot.call_count, 1)

    def test_background_averages_distinct_tokens(self):
        camera = BaseCamera()
        camera.get_exposure = Mock(return_value=1000)
        camera.get_frame_snapshot = Mock(side_effect=[
            FrameSnapshot(np.full((2, 2), value), {}, 0, value, 0)
            for value in (1, 3)
        ])
        np.testing.assert_array_equal(camera.capture_dark_frame(2), np.full((2, 2), 2))
        self.assertEqual(camera.get_frame_snapshot.call_args_list[1].args[0], (0, 1))


class TestSessionOperations(SessionTest):
    async def test_reversed_roi_keeps_sdk_settings_but_crops_in_output_coordinates(self):
        status = self.driver.get_status
        pixels = np.arange(48 * 64).reshape(48, 64)
        for reverse, x, y in (((False, False), 4, 6), ((True, False), 36, 6),
                              ((False, True), 4, 26), ((True, True), 36, 26)):
            with self.subTest(reverse=reverse), patch.object(
                    self.driver, 'get_status', lambda cam: replace(status(cam), reverse=reverse)):
                session = await self.cameras.connect(self.a, start=True)
                session.manager.capture_dark_frame = Mock(return_value=pixels)
                self.assertTrue(await self.controls.capture_background(session))
                original = Reference(x + 3.25, y + 4.5, manual=False)
                session.image.reference = original
                requested = await self.controls.set_roi(session, 16, 14, 24, 16)
                self.assertEqual(requested, (4, 6, 24, 16))
                self.assertEqual(session.manager.roi, requested)
                np.testing.assert_array_equal(session.dark_frame, pixels[y:y+16, x:x+24])
                self.assertEqual(session.image.reference, Reference(3.25, 4.5, manual=False))
                self.assertEqual(session.config.output_roi, (x, y, 24, 16))
                await self.controls.reset_roi(session)
                self.assertEqual(session.image.reference, original)
                np.testing.assert_array_equal(session.dark_frame, pixels)
                await self.cameras.disconnect(session)

    async def test_reversed_subregion_background_survives_switch_and_cache_restore(self):
        status = self.driver.get_status
        with patch.object(self.driver, 'get_status', lambda cam: replace(
                status(cam), reverse=(True, True) if cam.device == self.a else (False, False))):
            session = await self.cameras.connect(self.a, start=True)
            await self.controls.set_roi(session, 24, 18, 40, 32)
            pixels = np.arange(40 * 32).reshape(32, 40)
            session.manager.capture_dark_frame = Mock(return_value=pixels)
            self.assertTrue(await self.controls.capture_background(session))
            session.image.reference = Reference(24, 22)
            await self.controls.set_roi(session, 16, 10, 16, 12)
            # Parent output origin (20, 14), child origin (40, 32).
            expected = pixels[18:30, 20:36]
            other = await self.cameras.connect(self.b)
            await self.cameras.start(other)
            self.assertIsNone(other.dark_frame)
            await self.cameras.start(session)
            await self.cameras.reconnect(session)
            await self.cameras.disconnect(session)
            restored = await self.cameras.connect(self.a)
            self.assertTrue(restored.image.restored)
            self.assertEqual(restored.config.roi, (8, 4, 16, 12))
            np.testing.assert_array_equal(restored.dark_frame, expected)
            self.assertEqual(restored.image.reference, Reference(4, 4))
            await self.controls.reset_roi(restored)
            self.assertIsNone(restored.dark_frame)
            self.assertEqual(restored.image.reference, Reference(44, 36))

    async def test_reversed_axis_requires_a_verified_full_image_extent(self):
        session = await self.cameras.connect(self.a, start=True)
        status = session.manager.get_status
        session.manager.get_status = lambda: replace(status(), reverse=(True, False), sensor_height=0)
        await self.controls.set_gain(session, 1)
        self.assertEqual(session.phase, 'Active')
        confirmed = session.config
        session.manager.get_status = lambda: replace(status(), reverse=(True, False), sensor_width=0)
        with self.assertRaisesRegex(CameraError, 'reversed'):
            await self.controls.set_gain(session, 2)
        self.assertIs(session.config, confirmed)
        self.assertEqual(session.phase, 'Readback failed')
        self.assertFalse(self.bus.streaming)

    async def test_full_extent_change_invalidates_a_reversed_image_origin(self):
        status = self.driver.get_status
        full_width = 64
        with patch.object(self.driver, 'get_status', lambda cam: replace(
                status(cam), reverse=(True, False), sensor_width=full_width)):
            session = await self.cameras.connect(self.a, start=True)
            await self.controls.set_roi(session, 18, 14, 32, 16)
            await self.capture(session)
            session.image.reference = Reference(4, 4)
            original = session.config.roi
            full_width = 72
            await self.controls.set_exposure(session, 5000)
            self.assertEqual(session.config.roi, original)
            self.assertEqual(session.config.output_roi, (38, 6, 32, 16))
            self.assertIsNone(session.image.background)
            self.assertIsNone(session.image.reference)

    async def test_background_wait_uses_the_stream_timing_without_live_sdk_reads(self):
        session = await self.cameras.connect(self.a)
        session.config.status.frame_rate = 0.5
        camera = session.manager
        await self.cameras.start(session)
        camera.get_exposure = Mock(return_value=None)
        camera.get_frame_snapshot = Mock(return_value=None)
        self.assertFalse(await self.controls.capture_background(session))
        self.assertEqual(camera.get_frame_snapshot.call_args.kwargs['timeout'], 5.0)
        camera.get_exposure.assert_not_called()

    async def test_invalid_background_never_replaces_previous_capture(self):
        session = await self.cameras.connect(self.a, start=True)
        await self.capture(session)
        previous = session.image.background
        version = session.image.background_version
        for pixels, reason in ((np.zeros((24, 32)), 'ROI'),
                               (np.full((48, 64), np.nan), 'non-finite'),
                               (np.full((48, 64), np.inf), 'non-finite')):
            with self.subTest(reason=reason):
                session.manager.capture_dark_frame = Mock(return_value=pixels)
                with self.assertRaisesRegex(ValueError, reason):
                    await self.controls.capture_background(session)
                self.assertIs(session.image.background, previous)
                self.assertEqual(session.image.background_version, version)
                self.assertIsNotNone(session.dark_frame)
                self.assertIsNotNone(self.stream.analysis_job())
                self.assertFalse(session.busy)

    async def test_old_size_after_roi_change_cannot_reach_analysis_or_health(self):
        session = await self.cameras.connect(self.a, start=True)
        camera = session.manager
        camera.publish(40)
        self.assertTrue(self.stream.analysis.process_next())
        await self.controls.set_roi(session, 32, 24, 32, 16)
        before = camera.frame_progress
        camera._publish_frame(np.full((48, 64), 77, np.float32), {})
        self.assertEqual(camera.frame_progress, before)
        self.assertIsNone(camera.get_frame_snapshot(timeout=0))
        self.assertFalse(self.stream.analysis.process_next())
        self.assertIsNone(self.stream.latest_analysis())
        health = camera.get_acquisition_health()
        self.assertEqual(health.consecutive_errors, 1)
        self.assertIn('ROI', health.last_error)
        self.assertIsNone(health.last_frame_time)

        camera.publish(50)
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().result.frame.shape, (16, 32))
        self.assertEqual(camera.get_acquisition_health().consecutive_errors, 0)
        await self.controls.reset_roi(session)
        camera.publish(60)
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().result.frame.shape, (48, 64))

    async def test_stop_interrupts_background_wait_without_discarding_previous_dark(self):
        session = await self.cameras.connect(self.a, start=True)
        session.manager.exposure = 800_000
        with patch.object(session.manager, 'capture_dark_frame', return_value=np.ones((48, 64))):
            self.assertTrue(await self.controls.capture_background(session))
        previous = session.image.background
        pending = asyncio.create_task(self.controls.capture_background(session))
        await asyncio.sleep(0)
        self.assertTrue(session.busy)
        await asyncio.wait_for(self.cameras.stop(session), 2)
        self.assertFalse(await pending)
        self.assertIs(session.image.background, previous)
        self.assertFalse(session.busy)
        self.assertIsNone(self.cameras.active)

    async def test_cancelled_native_operation_keeps_lock_until_complete(self):
        gate = Gate()

        def native():
            gate.wait()
            return 42

        async def operation():
            async with self.cameras.operation_lock:
                return await run_io(native)

        task = asyncio.create_task(operation())
        self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
        task.cancel()
        await asyncio.sleep(0)
        self.assertTrue(self.cameras.operation_lock.locked())
        gate.release.set()
        self.assertEqual(await task, 42)
        self.assertFalse(self.cameras.operation_lock.locked())

    async def test_stale_reasons_compare_captured_conditions_and_clear(self):
        session = await self.cameras.connect(self.a, start=True)
        await self.capture(session)
        await self.controls.set_exposure(session, session.config.status.exposure_us)
        self.assertFalse(session.image.stale_reasons)
        await self.controls.set_exposure(session, 6000)
        await self.controls.set_gain(session, 1)
        await self.controls.set_pixel_format(session, 'Mono12')
        await self.controls.set_readout(session, {'speed_index': 2})
        self.assertEqual(session.image.stale_reasons,
                         ('exposure change', 'gain change', 'pixel format change', 'readout change'))
        self.assertTrue(session.dark_frame is not None)
        self.controls.clear_background(session)
        self.assertIsNone(session.image.background)
        self.assertFalse(session.image.stale_reasons)

    async def test_missing_readout_labels_do_not_mark_an_unchanged_background_stale(self):
        session = await self.cameras.connect(self.a, start=True)
        session.manager.readout.update(port=0, speed_index=1, gain_index=1,
                                       port_name='Normal', speed_name='Fast', pixel_time_ns=20)
        await self.controls.set_exposure(session, 5000)
        await self.capture(session)
        session.manager.readout = dict(port=0, speed_index=1, gain_index=1)
        await self.controls.set_exposure(session, 5000)
        self.assertFalse(session.image.stale_reasons)
        await self.controls.set_readout(session, {'port': 0, 'speed_index': 2, 'gain_index': 1})
        self.assertEqual(session.image.stale_reasons, ('readout change',))

    async def test_manual_pitch_is_cached_by_stable_identity(self):
        first = await self.cameras.connect(self.a)
        first.image.set_pitch(3.45)
        await self.cameras.disconnect(first)
        other = await self.cameras.connect(self.b)
        self.assertIsNone(other.image.pixel_size_um)
        restored = await self.cameras.connect(self.a)
        self.assertEqual(restored.image.pixel_size_um, 3.45)

    async def test_reopen_after_horizontal_flip_drops_background_and_alignment_only(self):
        old = await self.cameras.connect(self.a, start=True)
        old.image.set_pitch(3.45)
        old.image.reference = Reference(12, 7)
        await self.capture(old, 7)
        await self.cameras.disconnect(old)
        status = self.driver.get_status
        with patch.object(self.driver, 'get_status', lambda cam: replace(status(cam), reverse=(True, False))):
            current = await self.cameras.connect(self.a)
        self.assertEqual(current.config.roi, old.config.roi)
        self.assertIsNone(current.image.reference)
        self.assertIsNone(current.dark_frame)
        self.assertEqual(current.image.pixel_size_um, 3.45)
        self.assertTrue(any('orientation' in text for text, level in self.cameras.notifications
                            if level == 'warning'))

    async def test_cached_manual_pitch_survives_compatible_reopen_without_multiplying_twice(self):
        status = self.driver.get_status
        changes = dict(binning=(2, 2))
        with patch.object(self.driver, 'get_status', lambda cam: replace(status(cam), **changes)):
            first = await self.cameras.connect(self.a, start=True)
            first.image.set_pitch(3.45)
            first.image.set_unit('um')
            await self.capture(first, 7)
            first.image.reference = Reference(12, 7)
            await self.cameras.disconnect(first)
            second = await self.cameras.connect(self.a, start=True)
            self.assertEqual(second.image.reference, Reference(12, 7))
            self.assertEqual(second.dark_frame.mean(), 7)
            self.assertAlmostEqual(Units.for_camera(second.image, second.config).convert(50), 345)
            await self.cameras.reconnect(second)
            self.assertAlmostEqual(Units.for_camera(second.image, second.config).convert(50), 345)
            # Equal overall spacing with a different readout can have a different dark signal.
            changes = dict(decimation=(2, 2))
            await self.cameras.reconnect(second)
            self.assertIsNone(second.image.reference)
            self.assertIsNone(second.dark_frame)
            self.assertEqual(second.image.pixel_size_um, 3.45)
            self.assertAlmostEqual(Units.for_camera(second.image, second.config).convert(50), 345)
            changes = {}
            await self.cameras.reconnect(second)
            self.assertAlmostEqual(Units.for_camera(second.image, second.config).convert(50), 172.5)

    async def test_cached_mac_only_image_state_follows_a_newly_visible_serial(self):
        await self._check_mac_cache(serial_on_refresh=True)

    async def test_cached_mac_only_image_state_follows_serial_first_seen_on_open(self):
        await self._check_mac_cache(serial_on_refresh=False)

    async def _check_mac_cache(self, *, serial_on_refresh):
        before = device('', mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [before]
        await self.cameras.refresh()
        previous = await self.cameras.connect(before, start=True)
        previous.image.set_pitch(4.5)
        await self.controls.set_exposure(previous, 7700)
        await self.capture(previous, 23)
        await self.cameras.disconnect(previous)
        current = device('A', mac='a0:b1:c2:d3:e4:f5')
        self.bus.devices = [current]
        if serial_on_refresh:
            await self.cameras.refresh()
        restored = await self.cameras.connect(self.cameras.devices[0])
        self.assertEqual(restored.identity, current.stable_id)
        self.assertEqual(restored.config.status.exposure_us, 7700)
        self.assertEqual(restored.image.pixel_size_um, 4.5)
        self.assertEqual(restored.dark_frame.mean(), 23)
        self.assertNotIn(before.stable_id, self.cameras._cache)

    async def test_ambiguous_mac_cannot_authorize_cached_settings_for_a_serial(self):
        before = device('', mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [before]
        await self.cameras.refresh()
        previous = await self.cameras.connect(before)
        previous.image.set_pitch(4.5)
        await self.cameras.disconnect(previous)
        self.bus.devices = [device('A', mac=before.mac), device('B', 1, mac=before.mac)]
        await self.cameras.refresh()
        current = await self.cameras.connect(self.bus.devices[0])
        self.assertIsNone(current.image.pixel_size_um)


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

    def test_binned_roi_uses_the_current_mvs_pixel_grid_even_from_a_small_crop(self):
        camera = self.make_camera()
        del camera.get_sensor_size
        limits = dict(SensorWidth=5472, SensorHeight=3648, WidthMax=2736, HeightMax=1824)
        camera.get_int_param = limits.get
        with self.assertRaisesRegex(CameraError, 'bounds'):
            camera.set_roi(0, 0, 2740, 1824)
        camera.set_int_param.assert_not_called()
        camera.get_roi.return_value = dict(offset_x=0, offset_y=0, width=2736, height=1824)
        self.assertEqual(camera.reset_roi(), (0, 0, 2736, 1824))
        self.assertIn(call('Width', 2736), camera.set_int_param.call_args_list)
        self.assertIn(call('Height', 1824), camera.set_int_param.call_args_list)
        del limits['WidthMax'], limits['HeightMax']
        self.assertEqual(camera.get_sensor_size(), (5472, 3648))

    def test_partial_write_rejection_does_not_claim_success(self):
        camera = self.make_camera()
        camera.set_int_param.side_effect = [True, True, False]
        with self.assertRaisesRegex(CameraError, 'actual ROI'):
            camera.set_roi(4, 2, 128, 64)

    def test_aligned_request_returns_hardware_readback(self):
        camera = self.make_camera()
        self.assertEqual(camera.set_roi(5, 3, 131, 65), (4, 2, 128, 64))
        self.assertTrue(camera._roi_aligned)

    def test_wrong_offset_or_size_is_not_hardware_step_alignment(self):
        for changed in (dict(offset_x=0), dict(offset_y=6), dict(width=64), dict(height=60)):
            with self.subTest(changed=changed):
                camera = self.make_camera()
                camera.get_roi.return_value.update(changed)
                with self.assertRaisesRegex(CameraError, 'ROI readback mismatch'):
                    camera.set_roi(5, 3, 131, 65)

    def test_roi_steps_start_at_each_node_minimum(self):
        camera = self.make_camera()
        camera.get_int_param_range.side_effect = {
            'OffsetX': dict(min=2, inc=4), 'OffsetY': dict(min=1, inc=2),
            'Width': dict(min=14, inc=8), 'Height': dict(min=5, inc=2),
        }.get
        camera.get_roi.return_value = dict(offset_x=6, offset_y=3, width=30, height=13)
        self.assertEqual(camera.set_roi(7, 4, 35, 14), (6, 3, 30, 13))
        self.assertEqual(camera.set_int_param.call_args_list, [
            call('OffsetX', 2), call('OffsetY', 1), call('Width', 30),
            call('Height', 13), call('OffsetX', 6), call('OffsetY', 3),
        ])

    def test_reset_requires_sensor_dimensions_and_full_frame_readback(self):
        camera = self.make_camera()
        camera.get_sensor_size.return_value = (0, 480)
        with self.assertRaises(CameraError):
            camera.reset_roi()
        camera.set_int_param.assert_not_called()
        camera.get_sensor_size.return_value = (640, 480)
        with self.assertRaises(CameraError):
            camera.reset_roi()
        camera.get_roi.return_value = dict(offset_x=0, offset_y=0, width=640, height=480)
        self.assertEqual(camera.reset_roi(), (0, 0, 640, 480))


class TestCalibrationAndColor(unittest.TestCase):
    def test_unknown_pitch_disallows_physical_units(self):
        image = ImageState.for_model('Unknown')
        self.assertIsNone(image.pixel_size_um)
        with self.assertRaises(ValueError):
            image.set_unit('um')
        for invalid in (-1, 0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                image.set_pitch(invalid)
        image.set_pitch(3.45)
        image.set_unit('um')
        self.assertEqual(image.display_unit, 'um')
        image.set_pitch(None)
        self.assertEqual(image.display_unit, 'px')

    def test_only_converted_color_frames_warn(self):
        self.assertEqual(frame_conversion_warning({}), '')
        self.assertEqual(frame_conversion_warning({'color_converted_to_mono': False}), '')
        warning = frame_conversion_warning({'color_converted_to_mono': True})
        self.assertIn('sampling and spectral response', warning)
