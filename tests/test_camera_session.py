import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler._camera_base import BaseCamera, CameraError, CameraStopError, CameraStatus, FrameSnapshot
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_session import get_camera_session, read_camera_configuration
from beam_profiler.analysis_service import frame_conversion_warning


class SessionCamera(BaseCamera):
    def __init__(self):
        super().__init__()
        self._opened = True
        self.roi = (0, 0, 64, 48)
        self.exposure = 5000.0
        self.pixel_format = 'Mono8'
        self.load_result = True

    def get_status(self):
        x, y, width, height = self.roi
        return CameraStatus(device_model='Unknown', device_serial='A',
                            width=width, height=height, offset_x=x, offset_y=y,
                            sensor_width=64, sensor_height=48, exposure_us=self.exposure,
                            pixel_format=self.pixel_format, bit_depth=8, backend='fake')

    def get_roi(self):
        x, y, width, height = self.roi
        return dict(offset_x=x, offset_y=y, width=width, height=height)

    def get_exposure(self):
        return self.exposure

    def get_supported_pixel_formats(self):
        return [{'symbolic': self.pixel_format, 'value': 0}]

    def get_readout_config(self):
        return {}

    def get_supported_readout_configs(self):
        return []

    def get_gain_info(self):
        return dict(value=0, min=0, max=10, step=0.1)

    def start_streaming(self):
        self._streaming = True
        self._mark_stream_started()

    def stop_streaming(self):
        self._streaming = False

    def close(self):
        self.stop_streaming()
        self._opened = False

    def load_config(self, path):
        self.roi = (8, 4, 32, 24)
        self.exposure = 12000.0
        return self.load_result


def make_session(camera=None):
    camera = camera or SessionCamera()
    device = SimpleNamespace(index=0, stable_id='fake:serial:A', backend='fake')
    state = dict(mgr=camera, demo=False, connection_state='connected',
                 _current_device_id=device.stable_id, _current_device_info=device,
                 _roi=camera.roi, _pixel_format='Mono8', _bit_depth=8,
                 dark_frame=None, exposure_us=5000.0, gain_db=0.0, _readout_config={})
    return camera, get_camera_session(state), device


class TestBackgroundGeometry(unittest.TestCase):
    def test_equal_size_movement_cannot_use_old_roi_background(self):
        camera, session, _ = make_session()
        session.state['_roi'] = (0, 0, 16, 16)
        dark = np.full((16, 16), 10, dtype=np.float32)
        session.state['dark_frame'] = dark
        session.state['_background_snapshot'] = session.make_background_snapshot(dark)
        session.state['_roi'] = (32, 32, 16, 16)
        self.assertIsNone(session.background_for_analysis())
        self.assertTrue(session.state['_background_geometry_error'])
        session.state['_roi'] = (0, 0, 16, 16)
        np.testing.assert_array_equal(session.background_for_analysis(), dark)

    def test_covering_background_crops_by_sensor_coordinates(self):
        camera, session, _ = make_session()
        dark = np.arange(48 * 64).reshape(48, 64)
        session.state['dark_frame'] = dark
        session.state['_background_snapshot'] = session.make_background_snapshot(dark)
        session.state['_roi'] = (10, 8, 16, 12)
        np.testing.assert_array_equal(session.background_for_analysis(), dark[8:20, 10:26])
        session.state['_current_device_id'] = 'another-camera'
        self.assertIsNone(session.background_for_analysis())

    def test_restored_background_compares_captured_conditions(self):
        camera, session, _ = make_session()
        dark = np.ones((48, 64), dtype=np.float32)
        session.state['dark_frame'] = dark
        session.state['_background_snapshot'] = session.make_background_snapshot(dark)
        # The preceding device used a different exposure; the restored capture did not.
        session.state['exposure_us'] = 12000
        session.apply_readback(read_camera_configuration(camera))
        self.assertEqual(session.state.get('_background_stale_reasons', []), [])
        camera.exposure = 6000
        session.apply_readback(read_camera_configuration(camera))
        self.assertIn('exposure change', session.state['_background_stale_reasons'])

    def test_background_timeout_does_not_average_cached_frame(self):
        camera = SessionCamera()
        camera.get_frame_snapshot = Mock(return_value=None)
        self.assertIsNone(camera.capture_dark_frame(2))
        self.assertEqual(camera.get_frame_snapshot.call_count, 1)

    def test_background_averages_distinct_tokens(self):
        camera = SessionCamera()
        camera.get_frame_snapshot = Mock(side_effect=[
            FrameSnapshot(np.full((2, 2), value), {}, 0, value, 0)
            for value in (1, 3)
        ])
        np.testing.assert_array_equal(camera.capture_dark_frame(2), np.full((2, 2), 2))
        self.assertEqual(camera.get_frame_snapshot.call_args_list[1].args[0], (0, 1))


class TestSessionOperations(unittest.IsolatedAsyncioTestCase):
    async def test_late_capture_cannot_overwrite_clear_switch_or_settings(self):
        for action in ('clear', 'replace', 'settings'):
            with self.subTest(action=action):
                camera, session, _ = make_session()
                entered, release = threading.Event(), threading.Event()

                def capture(count):
                    entered.set()
                    if not release.wait(2):
                        raise TimeoutError('Test did not release capture')
                    return np.ones((48, 64), dtype=np.float32)

                camera.capture_dark_frame = capture
                task = asyncio.create_task(session.capture_background())
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                self.assertTrue(session.operation_lock.locked())
                if action == 'clear':
                    session.clear_background()
                elif action == 'replace':
                    session.state['mgr'] = SessionCamera()
                else:
                    session.state['threshold'] = 1
                release.set()
                self.assertFalse(await task)
                self.assertIsNone(session.state['dark_frame'])

    async def test_cancelled_native_operation_keeps_lock_until_complete(self):
        camera, session, _ = make_session()
        entered, release = threading.Event(), threading.Event()

        def native():
            entered.set()
            if not release.wait(2):
                raise TimeoutError('Test did not release native call')
            return 42

        async def operation():
            async with session.operation_lock:
                return await session.run_io(native)

        task = asyncio.create_task(operation())
        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
        task.cancel()
        await asyncio.sleep(0)
        self.assertTrue(session.operation_lock.locked())
        release.set()
        self.assertEqual(await task, 42)
        self.assertFalse(session.operation_lock.locked())

    async def test_stop_failure_retains_manager_until_confirmed_close(self):
        camera, session, _ = make_session()
        camera.stop_streaming = Mock(side_effect=CameraStopError('still running'))
        camera.close = Mock()
        with self.assertRaises(CameraStopError):
            session.close_camera(camera)
        self.assertIs(session.retained_manager, camera)
        self.assertIsNone(session.analysis_job())
        camera.close.assert_not_called()
        camera.stop_streaming = Mock()
        session.close_camera(None)
        camera.close.assert_called_once()
        self.assertIsNone(session.retained_manager)

    async def test_page_disposal_during_background_capture(self):
        from live_profiler_web import build_app
        from nicegui.client import Client
        from nicegui.page import page
        camera, session, _ = make_session()
        entered, release = threading.Event(), threading.Event()
        def capture(count):
            entered.set()
            if not release.wait(2):
                raise TimeoutError('Capture not released')
            return np.ones((48, 64), dtype=np.float32)
        camera.capture_dark_frame = capture
        client = Client(page('/background-test'), request=None)
        with client:
            build_app(shared=session.state)
        try:
            task = asyncio.create_task(session.state['_capture_background']())
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            client.delete()
            release.set()
            await task
            self.assertIsNotNone(session.state['dark_frame'])
        finally:
            release.set()
            session.analysis.stop()

    async def test_partial_operation_failure_reads_back_actual_settings(self):
        camera, session, _ = make_session()
        session.state['_snap'] = {'centroid_x': 3, 'centroid_y': 4}
        with self.assertRaisesRegex(RuntimeError, 'rejected'):
            async with session.operation_lock:
                camera.roi = (8, 4, 32, 24)
                camera.exposure = 12000
                raise RuntimeError('write rejected after partial application')
        self.assertEqual(session.state['_roi'], camera.roi)
        self.assertEqual(session.state['exposure_us'], 12000)
        self.assertIsNone(session.state['_snap'])
        self.assertIsNone(session.latest_analysis())

    async def test_connected_page_refresh_preserves_published_average(self):
        from live_profiler_web import build_app
        from nicegui.client import Client
        from nicegui.page import page
        camera, session, device = make_session()
        device.model, device.serial, device.transport_name = 'Unknown', 'A', 'USB3'
        device.user_id = ''
        session.apply_connection(device, read_camera_configuration(camera), None, {})
        session.state.update(average_enabled=True, _devices=[device])
        camera._publish_frame(np.ones((48, 64)), {'frame_num': 1})
        self.assertTrue(session.analysis.process_next())
        published = session.latest_analysis()
        generation = session.measurement_generation
        clients = []
        try:
            for _ in range(3):
                client = Client(page('/refresh-test'), request=None)
                clients.append(client)
                with client:
                    build_app(shared=session.state)
                self.assertIs(session.latest_analysis(), published)
                self.assertEqual(session.measurement_generation, generation)
                self.assertEqual(session.statistics.snapshot().sample_count, 1)
        finally:
            session.analysis.stop()
            for client in clients:
                client.delete()

    async def test_gui_config_load_updates_state_even_when_sdk_reports_failure(self):
        import live_profiler_web as web
        from nicegui.client import Client
        from nicegui.page import page
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                camera, session, device = make_session()
                camera.load_result = accepted
                state = session.state
                state.update(camera_index=0, _devices=[device])
                # Label formatting uses the same fields as a real DeviceInfo.
                device.model, device.serial, device.transport_name = 'Unknown', 'A', 'USB3'
                device.user_id = ''
                with tempfile.TemporaryDirectory() as directory:
                    (Path(directory) / 'camera_config.cfg').touch()
                    with patch.object(web, 'RUNTIME_DIR', Path(directory)), \
                            patch.object(web, 'PROJECT_ROOT', Path(directory)):
                        client = Client(page('/session-test'), request=None)
                        with client:
                            web.build_app(shared=state)
                        state['_snap'] = {'centroid_x': 3, 'centroid_y': 4}
                        try:
                            await state['_load_config']()
                            self.assertEqual(state['_roi'], (8, 4, 32, 24))
                            self.assertEqual(state['exposure_us'], 12000)
                            self.assertIsNone(state['_snap'])
                            notices = [message for _, message, _ in session.notifications]
                            if accepted:
                                self.assertTrue(any('Config loaded' in message for message in notices))
                            else:
                                self.assertTrue(any('Config load failed' in message for message in notices))
                        finally:
                            session.analysis.stop()
                            client.delete()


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


class TestCalibrationAndColor(unittest.TestCase):
    def test_unknown_pitch_disallows_physical_units(self):
        camera, session, device = make_session()
        session.apply_connection(device, read_camera_configuration(camera), None, {})
        self.assertIsNone(session.state['pixel_size_um'])
        with self.assertRaises(ValueError):
            session.set_display_unit('um')
        for invalid in (-1, 0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                session.set_pixel_pitch(invalid)
        session.set_pixel_pitch(3.45)
        session.set_display_unit('um')
        self.assertEqual(session.state['display_unit'], 'um')

    def test_manual_pitch_is_cached_by_stable_identity(self):
        camera, session, device = make_session()
        session.set_pixel_pitch(3.45)
        other = SimpleNamespace(index=1, stable_id='fake:serial:B', backend='fake')
        session.apply_connection(other, read_camera_configuration(camera), None, {})
        self.assertIsNone(session.state['pixel_size_um'])
        session.apply_connection(device, read_camera_configuration(camera), None, {})
        self.assertEqual(session.state['pixel_size_um'], 3.45)

    def test_only_converted_color_frames_warn(self):
        self.assertEqual(frame_conversion_warning({}), '')
        self.assertEqual(frame_conversion_warning({'color_converted_to_mono': False}), '')
        warning = frame_conversion_warning({'color_converted_to_mono': True})
        self.assertIn('sampling and spectral response', warning)


if __name__ == '__main__':
    unittest.main()
