from unittest.mock import Mock

from beam_profiler._camera_base import CameraError
from beam_profiler.application_state import Reference
from tests.test_camera_commands import SessionTest


class TestRuntimeCameraConfig(SessionTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a)
        self.camera = self.session.manager

    async def test_save_creates_runtime_directory_and_uses_expected_path(self):
        self.cameras.runtime_dir = self.folder / 'runtime'
        self.camera.save_config = Mock(return_value=True)
        path = await self.controls.save_config(self.session)
        self.assertEqual(path, self.folder / 'runtime' / 'camera_config.cfg')
        self.assertTrue(path.parent.is_dir())
        self.camera.save_config.assert_called_once_with(str(path))
        self.assertNotIn(('A', 'start'), self.bus.events)

    async def test_save_false_result_is_reported_and_stream_is_resumed(self):
        await self.cameras.start(self.session)
        self.camera.save_config = Mock(return_value=False)
        with self.assertRaisesRegex(CameraError, 'rejected'):
            await self.controls.save_config(self.session)
        self.assertTrue(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'stop')), 1)
        self.assertEqual(self.bus.events.count(('A', 'start')), 2)

    async def test_save_pauses_and_restores_streaming(self):
        await self.cameras.start(self.session)
        self.camera.save_config = lambda path: not self.camera.is_streaming
        await self.controls.save_config(self.session)
        self.assertTrue(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'stop')), 1)

    async def test_load_requires_existing_runtime_file_before_pause(self):
        await self.cameras.start(self.session)
        with self.assertRaisesRegex(FileNotFoundError, 'not found'):
            await self.controls.load_config(self.session)
        self.assertNotIn(('A', 'stop'), self.bus.events)

    async def test_load_uses_existing_runtime_file(self):
        self.camera.load_config = Mock(return_value=True)
        expected = self.folder / 'camera_config.cfg'
        expected.touch()
        self.assertEqual(await self.controls.load_config(self.session), expected)
        self.camera.load_config.assert_called_once_with(str(expected))
        self.assertFalse(self.camera.is_streaming)

    async def test_success_and_partial_failure_use_actual_readback(self):
        self.controls.config_path.touch()
        await self.cameras.start(self.session)
        await self.capture(self.session)
        for accepted, offset in ((False, 8), (True, 16)):
            self.session.image.reference = Reference(18, 12)

            def load(path):
                self.assertFalse(self.camera.is_streaming)
                self.camera.roi = (offset, 4, 32, 24)
                self.camera.exposure = offset * 100
                return accepted

            self.camera.load_config = load
            if accepted:
                await self.controls.load_config(self.session)
            else:
                with self.assertRaisesRegex(CameraError, 'rejected'):
                    await self.controls.load_config(self.session)
            self.assertEqual(self.session.config.roi, (offset, 4, 32, 24))
            self.assertEqual(self.session.config.status.exposure_us, offset * 100)
            self.assertIsNone(self.session.image.reference)
            self.assertIn('camera config load', self.session.image.stale_reasons)
            self.assertTrue(self.camera.is_streaming)

    async def test_load_cannot_reactivate_after_stop(self):
        self.controls.config_path.touch()
        self.camera.load_config = Mock(return_value=True)
        await self.cameras.start(self.session)
        await self.cameras.stop(self.session)
        await self.controls.load_config(self.session)
        self.assertFalse(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
