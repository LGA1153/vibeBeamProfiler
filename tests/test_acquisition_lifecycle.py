import threading
import unittest
from unittest.mock import Mock

import numpy as np

from beam_profiler._camera_base import BaseCamera, CameraError, CameraStopError
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_photometrics import PhotometricsCamera


class TestFrameSnapshots(unittest.TestCase):
    def test_read_only_snapshot_shares_only_the_published_frame(self):
        camera = BaseCamera()
        pixels = np.ones((4, 6), dtype=np.float32)
        camera._publish_frame(pixels, {'frame_num': 1})
        shared = camera.get_frame_snapshot(copy=False)
        self.assertTrue(np.shares_memory(shared.frame, pixels))
        with self.assertRaises(ValueError):
            shared.frame[0, 0] = 2
        copied = camera.get_frame_snapshot()
        copied.frame[0, 0] = 3
        self.assertFalse(np.shares_memory(copied.frame, pixels))
        camera._publish_frame(np.zeros_like(pixels), {'frame_num': 2})
        self.assertTrue(np.all(shared.frame == 1))
        self.assertEqual(shared.metadata['frame_num'], 1)

    def test_snapshot_keeps_pixels_and_metadata_from_same_publication(self):
        camera = BaseCamera()
        camera._mark_stream_started()
        camera._publish_frame(np.ones((2, 3)), {'frame_num': 1})
        first = camera.get_frame_snapshot()
        camera._publish_frame(np.full((2, 3), 2), {'frame_num': 2})
        second = camera.get_frame_snapshot(first.token)
        self.assertEqual(first.metadata['frame_num'], 1)
        self.assertTrue(np.all(first.frame == 1))
        self.assertEqual(second.metadata['frame_num'], 2)
        self.assertTrue(np.all(second.frame == 2))
        self.assertNotEqual(first.token, second.token)

    def test_duplicate_poll_does_not_copy_image(self):
        camera = BaseCamera()
        pixels = Mock()
        pixels.copy.return_value = np.ones((2, 2))
        camera._publish_frame(pixels, {'frame_num': 1})
        snapshot = camera.get_frame_snapshot()
        pixels.copy.reset_mock()
        self.assertIsNone(camera.get_frame_snapshot(snapshot.token))
        pixels.copy.assert_not_called()

    def test_restart_and_repeated_sdk_frame_numbers_have_distinct_tokens(self):
        camera = BaseCamera()
        tokens = []
        for _ in range(2):
            camera._mark_stream_started()
            for _ in range(2):
                camera._publish_frame(np.zeros((2, 2)), {'frame_num': 0})
                tokens.append(camera.get_frame_snapshot().token)
        self.assertEqual(len(set(tokens)), 4)

    def test_wait_returns_next_publication_and_timeout_returns_none(self):
        camera = BaseCamera()
        camera._publish_frame(np.zeros((2, 2)), {'frame_num': 1})
        first = camera.get_frame_snapshot()
        ready = threading.Event()
        results = []

        def read():
            ready.set()
            results.append(camera.get_frame_snapshot(first.token, timeout=1))

        thread = threading.Thread(target=read)
        thread.start()
        self.assertTrue(ready.wait(1))
        camera._publish_frame(np.ones((2, 2)), {'frame_num': 2})
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results[0].metadata['frame_num'], 2)
        self.assertIsNone(camera.get_frame_snapshot(results[0].token, timeout=0.01))


class TestConfirmedStop(unittest.TestCase):
    def test_failed_handle_release_keeps_ownership_until_retry(self):
        for failure in ('MV_CC_CloseDevice', 'MV_CC_DestroyHandle', 'close'):
            with self.subTest(failure=failure):
                backend = PhotometricsCamera if failure == 'close' else HikvisionCamera
                camera = backend.__new__(backend)
                BaseCamera.__init__(camera)
                camera._opened = True
                handle = camera._cam = Mock()
                handle.MV_CC_CloseDevice.return_value = 0
                handle.MV_CC_DestroyHandle.return_value = 0
                if failure == 'close':
                    handle.close.side_effect = [RuntimeError('busy'), None]
                else:
                    getattr(handle, failure).side_effect = [1, 0]
                with self.assertRaises(CameraError):
                    camera.close()
                self.assertIs(camera._cam, handle)
                camera.close()
                self.assertIsNone(camera._cam)
                if failure == 'MV_CC_DestroyHandle':
                    handle.MV_CC_CloseDevice.assert_called_once()

    def test_mvs_stop_failure_does_not_become_success_on_thread_exit(self):
        camera = HikvisionCamera.__new__(HikvisionCamera)
        BaseCamera.__init__(camera)
        camera._opened = camera._streaming = True
        camera._cam = Mock()
        camera._cam.MV_CC_StopGrabbing.side_effect = [7, RuntimeError('busy'), 0]
        camera._cam.MV_CC_CloseDevice.return_value = 0
        camera._cam.MV_CC_DestroyHandle.return_value = 0
        with self.assertRaisesRegex(CameraStopError, 'StopGrabbing'):
            camera.stop_streaming()
        self.assertIsNone(camera._thread)
        self.assertTrue(camera.stop_error)
        with self.assertRaises(CameraStopError):
            camera.start_streaming()
        with self.assertRaisesRegex(CameraStopError, 'busy'):
            camera.close()
        camera._cam.MV_CC_CloseDevice.assert_not_called()
        camera.stop_streaming()
        self.assertIsNone(camera.stop_error)
        camera.close()

    def test_pvcam_finish_failure_requires_a_confirmed_retry(self):
        camera = PhotometricsCamera.__new__(PhotometricsCamera)
        BaseCamera.__init__(camera)
        camera._opened = camera._streaming = True
        camera._cam = Mock()
        camera._exposure_us = 1000.0
        camera._cam.poll_frame.side_effect = RuntimeError('poll failed')
        camera._cam.finish.side_effect = [RuntimeError('still acquiring'), None]
        camera._grab_loop()
        camera._cam.start_seq.assert_called_once()
        with self.assertRaisesRegex(CameraStopError, 'still acquiring'):
            camera.stop_streaming()
        with self.assertRaises(CameraStopError):
            camera.start_streaming()
        camera._cam.close.assert_not_called()
        camera.stop_streaming()
        self.assertEqual(camera._cam.finish.call_count, 2)
        camera.close()

    def test_blocked_worker_remains_owned_and_prevents_restart_and_close(self):
        for backend in (HikvisionCamera, PhotometricsCamera):
            with self.subTest(backend=backend.__name__):
                camera = backend.__new__(backend)
                BaseCamera.__init__(camera)
                camera._opened = camera._streaming = True
                camera._cam = Mock()
                camera._cam.MV_CC_StopGrabbing.return_value = 0
                worker = Mock()
                worker.is_alive.return_value = True
                camera._thread = worker
                try:
                    with self.assertRaises(CameraError):
                        camera.stop_streaming()
                    self.assertIs(camera._thread, worker)
                    self.assertTrue(camera.is_streaming)
                    with self.assertRaises(CameraError):
                        camera.start_streaming()
                    with self.assertRaises(CameraError):
                        camera.close()
                    camera._cam.MV_CC_CloseDevice.assert_not_called()
                    camera._cam.close.assert_not_called()
                    worker.is_alive.return_value = False
                    camera.stop_streaming()
                    self.assertIsNone(camera._thread)
                    self.assertFalse(camera.is_streaming)
                    if backend == HikvisionCamera:
                        camera._cam.MV_CC_StopGrabbing.assert_called_once()
                finally:
                    camera._thread = None
                    camera._opened = camera._streaming = False
                    camera._cam = None


if __name__ == '__main__':
    unittest.main()
