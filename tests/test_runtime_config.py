from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from beam_profiler._camera_base import CameraError
from beam_profiler.application_state import Reference
from tests.test_camera_commands import SessionTest


class TestRuntimeCameraConfig(SessionTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a)
        self.camera = self.session.manager
        self.camera.supports_config_files = True

    async def test_save_creates_runtime_directory_and_uses_expected_path(self):
        self.cameras.runtime_dir = self.folder / 'runtime'
        self.camera.save_config = Mock(side_effect=self.write_features)
        path = await self.controls.save_config(self.session)
        self.assertEqual(path, self.folder / 'runtime' / 'camera_config.cfg')
        self.assertEqual(path.read_bytes(), b'camera features')
        self.camera.save_config.assert_called_once()
        staging = Path(self.camera.save_config.call_args.args[0])
        self.assertEqual(staging.parent, path.parent)
        self.assertEqual(staging.suffix, '.cfg')
        self.assertFalse(staging.exists())
        self.assertNotIn(('A', 'start'), self.bus.events)

    def write_features(self, path):
        self.assertFalse(self.camera.is_streaming)
        Path(path).write_bytes(b'camera features')
        return True

    async def test_failed_save_cannot_damage_previous_file(self):
        await self.cameras.start(self.session)
        path = self.controls.config_path
        path.write_bytes(b'previous features')
        before = set(path.parent.iterdir())
        for failure in ('rejected', 'exception', 'empty'):
            def save(filename):
                if failure == 'empty':
                    return True
                Path(filename).write_bytes(b'partial')
                if failure == 'exception':
                    raise OSError('disk full')
                return False

            with self.subTest(failure=failure):
                self.camera.save_config = save
                with self.assertRaises((CameraError, OSError)):
                    await self.controls.save_config(self.session)
                self.assertEqual(path.read_bytes(), b'previous features')
                self.assertEqual(set(path.parent.iterdir()), before)
                self.assertTrue(self.camera.is_streaming)

    async def test_replace_failure_keeps_previous_snapshot_and_removes_staging_file(self):
        path = self.controls.config_path
        path.write_bytes(b'previous features')
        before = set(path.parent.iterdir())
        self.camera.save_config = self.write_features
        with patch.object(Path, 'replace', side_effect=PermissionError('in use')):
            with self.assertRaises(PermissionError):
                await self.controls.save_config(self.session)
        self.assertEqual(path.read_bytes(), b'previous features')
        self.assertEqual(set(path.parent.iterdir()), before)

    async def test_unsupported_config_files_never_interrupt_a_live_source(self):
        self.camera.supports_config_files = False
        self.camera.save_config = self.camera.load_config = Mock(return_value=False)
        self.controls.config_path.touch()
        await self.cameras.start(self.session)
        await self.capture(self.session)
        token = self.stream.token
        events = self.bus.events.copy()
        for operation in (self.controls.save_config, self.controls.load_config):
            with self.assertRaisesRegex(CameraError, 'does not support'):
                await operation(self.session)
        self.assertEqual(self.bus.events, events)
        self.assertEqual(self.stream.token, token)
        self.assertFalse(self.session.image.stale_reasons)
        self.camera.save_config.assert_not_called()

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
        self.camera.save_config = self.write_features
        self.controls.config_path.write_bytes(b'previous features')
        await self.controls.save_config(self.session)
        self.assertEqual(self.controls.config_path.read_bytes(), b'camera features')
        self.assertTrue(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'stop')), 1)

    async def test_load_requires_existing_runtime_file_before_pause(self):
        await self.cameras.start(self.session)
        with self.assertRaisesRegex(FileNotFoundError, 'not found'):
            await self.controls.load_config(self.session)
        self.assertNotIn(('A', 'stop'), self.bus.events)

    async def test_empty_config_is_rejected_before_pause(self):
        self.controls.config_path.touch()
        self.camera.load_config = Mock(return_value=True)
        await self.cameras.start(self.session)
        with self.assertRaisesRegex(CameraError, 'empty'):
            await self.controls.load_config(self.session)
        self.camera.load_config.assert_not_called()
        self.assertNotIn(('A', 'stop'), self.bus.events)

    async def test_load_uses_existing_runtime_file(self):
        self.camera.load_config = Mock(return_value=True)
        expected = self.folder / 'camera_config.cfg'
        expected.write_bytes(b'camera features')
        self.assertEqual(await self.controls.load_config(self.session), expected)
        self.camera.load_config.assert_called_once_with(str(expected))
        self.assertFalse(self.camera.is_streaming)

    async def test_success_and_partial_failure_use_actual_readback(self):
        self.controls.config_path.write_bytes(b'camera features')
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
        self.controls.config_path.write_bytes(b'camera features')
        self.camera.load_config = Mock(return_value=True)
        await self.cameras.start(self.session)
        await self.cameras.stop(self.session)
        await self.controls.load_config(self.session)
        self.assertFalse(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_same_roi_cannot_reuse_background_or_reference_after_sensor_remapping(self):
        self.controls.config_path.write_bytes(b'camera features')
        await self.cameras.start(self.session)
        original = self.camera.get_status
        current = {}
        self.camera.get_status = lambda: replace(original(), **current)
        for key, value, success in (('reverse', (True, False), True),
                                    ('reverse', (True, True), False),
                                    ('binning', (2, 1), True),
                                    ('decimation', (1, 2), False)):
            with self.subTest(key=key, value=value):
                await self.capture(self.session, 7)
                self.session.image.reference = Reference(12, 7)

                def load(path):
                    current[key] = value
                    return success

                self.camera.load_config = load
                if success:
                    await self.controls.load_config(self.session)
                else:
                    with self.assertRaisesRegex(CameraError, 'rejected'):
                        await self.controls.load_config(self.session)
                self.assertEqual(self.session.config.roi, (0, 0, 64, 48))
                self.assertTrue(self.camera.is_streaming)
                self.assertIsNone(self.session.image.background)
                self.assertIsNone(self.session.image.reference)
                self.assertFalse(self.session.image.stale_reasons)
                self.camera.publish(18)
                self.assertTrue(self.stream.analysis.process_next())
                self.assertEqual(self.stream.latest_analysis().result.peak_fluence, 18)

    async def test_unchanged_orientation_preserves_compatible_data_on_load(self):
        self.controls.config_path.write_bytes(b'camera features')
        await self.cameras.start(self.session)
        await self.capture(self.session, 7)
        self.session.image.reference = Reference(12, 7)
        self.camera.load_config = Mock(return_value=True)
        await self.controls.load_config(self.session)
        self.assertEqual(self.session.dark_frame.mean(), 7)
        self.assertEqual(self.session.image.reference, Reference(12, 7))
        self.assertIn('camera config load', self.session.image.stale_reasons)
