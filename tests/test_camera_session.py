import asyncio
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler._camera_base import BaseCamera, CameraError, FrameSnapshot
from beam_profiler.analysis_service import frame_conversion_warning
from beam_profiler.application_state import BackgroundSnapshot, ImageState
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_operations import run_io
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

    async def test_manual_pitch_is_cached_by_stable_identity(self):
        first = await self.cameras.connect(self.a)
        first.image.set_pitch(3.45)
        await self.cameras.disconnect(first)
        other = await self.cameras.connect(self.b)
        self.assertIsNone(other.image.pixel_size_um)
        restored = await self.cameras.connect(self.a)
        self.assertEqual(restored.image.pixel_size_um, 3.45)

    async def test_cached_mac_only_image_state_follows_a_newly_visible_serial(self):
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
        await self.cameras.refresh()
        restored = await self.cameras.connect(current)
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

    def test_partial_write_rejection_does_not_claim_success(self):
        camera = self.make_camera()
        camera.set_int_param.side_effect = [True, True, False]
        with self.assertRaisesRegex(CameraError, 'actual ROI'):
            camera.set_roi(4, 2, 128, 64)

    def test_aligned_request_returns_hardware_readback(self):
        camera = self.make_camera()
        self.assertEqual(camera.set_roi(5, 3, 131, 65), (4, 2, 128, 64))
        self.assertTrue(camera._roi_aligned)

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
