import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import live_profiler_web
from live_profiler_web import _load_camera_config, _save_camera_config


class FakeConfigCamera:
    def __init__(self, *, save_result=True, load_result=True,
                 streaming=False):
        self.save_result = save_result
        self.load_result = load_result
        self.is_streaming = streaming
        self.saved_path = None
        self.loaded_path = None
        self.stop_count = 0
        self.start_count = 0

    def stop_streaming(self):
        self.stop_count += 1
        self.is_streaming = False

    def start_streaming(self):
        self.start_count += 1
        self.is_streaming = True

    def save_config(self, path):
        self.saved_path = path
        return self.save_result

    def load_config(self, path):
        self.loaded_path = path
        return self.load_result


class TestRuntimeCameraConfig(unittest.TestCase):
    def test_save_creates_runtime_directory_and_uses_expected_path(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            camera = FakeConfigCamera()
            path = _save_camera_config(camera)

            self.assertEqual(
                path, Path(temp_dir) / 'runtime' / 'camera_config.cfg')
            self.assertTrue(path.parent.is_dir())
            self.assertEqual(camera.saved_path, str(path))

    def test_save_false_result_is_reported_as_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            camera = FakeConfigCamera(save_result=False, streaming=True)
            with self.assertRaisesRegex(RuntimeError, 'rejected'):
                _save_camera_config(camera)
            self.assertTrue(camera.is_streaming)
            self.assertEqual(camera.stop_count, 1)
            self.assertEqual(camera.start_count, 1)

    def test_save_pauses_and_restores_streaming(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            camera = FakeConfigCamera(streaming=True)

            _save_camera_config(camera)

            self.assertTrue(camera.is_streaming)
            self.assertEqual(camera.stop_count, 1)
            self.assertEqual(camera.start_count, 1)

    def test_load_requires_existing_runtime_file(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            camera = FakeConfigCamera()
            with self.assertRaisesRegex(FileNotFoundError, 'not found'):
                _load_camera_config(camera)
            self.assertIsNone(camera.loaded_path)

    def test_load_uses_existing_runtime_file(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            runtime_dir = Path(temp_dir) / 'runtime'
            runtime_dir.mkdir()
            expected = runtime_dir / 'camera_config.cfg'
            expected.touch()
            camera = FakeConfigCamera()

            path = _load_camera_config(camera)

            self.assertEqual(path, expected)
            self.assertEqual(camera.loaded_path, str(expected))

    def test_load_false_result_is_reported_as_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            runtime_dir = Path(temp_dir) / 'runtime'
            runtime_dir.mkdir()
            (runtime_dir / 'camera_config.cfg').touch()
            camera = FakeConfigCamera(load_result=False, streaming=True)
            with self.assertRaisesRegex(RuntimeError, 'rejected'):
                _load_camera_config(camera)
            self.assertTrue(camera.is_streaming)
            self.assertEqual(camera.stop_count, 1)
            self.assertEqual(camera.start_count, 1)

    def test_load_pauses_and_restores_streaming(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(live_profiler_web, 'RUNTIME_DIR',
                             Path(temp_dir) / 'runtime'):
            runtime_dir = Path(temp_dir) / 'runtime'
            runtime_dir.mkdir()
            (runtime_dir / 'camera_config.cfg').touch()
            camera = FakeConfigCamera(streaming=True)

            _load_camera_config(camera)

            self.assertTrue(camera.is_streaming)
            self.assertEqual(camera.stop_count, 1)
            self.assertEqual(camera.start_count, 1)


if __name__ == '__main__':
    unittest.main()
