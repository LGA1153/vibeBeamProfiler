import threading
import unittest
from unittest.mock import Mock

import numpy as np

from beam_profiler._camera_base import BaseCamera, CameraError, CameraStatus, CameraStopError
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.camera_photometrics import PhotometricsCamera
from tests.fake_camera import FakeBus


class TestAutomaticExposureRestart(unittest.TestCase):
    def setUp(self):
        self.camera = camera = FakeBus('A').install(self)()
        camera.open()
        self.addCleanup(camera.close)
        self.addCleanup(camera.stop_streaming)
        camera.expect_frame_format(64, 48, 17, exposure_us=camera.exposure)
        camera.start_streaming()
        camera._get_auto_exposure_max_value = Mock(return_value=255)
        camera._grab_single_frame = Mock(side_effect=[
            np.full((48, 64), value, dtype=np.float32) for value in (115, 230)])

    def test_restart_uses_new_exposure_when_frame_validation_is_enabled(self):
        result = self.camera.auto_exposure()
        self.assertTrue(result.converged)
        self.assertTrue(self.camera.is_streaming)
        self.assertGreater(self.camera.exposure, 9000)
        self.assertEqual(self.camera._expected_exposure_us, self.camera.exposure)
        self.assertEqual(self.camera._expected_pixel_type, 17)

    def test_unverified_exposure_does_not_restart_a_validated_stream(self):
        self.camera.get_exposure = Mock(side_effect=[5000, None])
        with self.assertRaisesRegex(CameraError, 'exposure'):
            self.camera.auto_exposure()
        self.assertFalse(self.camera.is_streaming)

    def test_auto_exposure_while_stopped_updates_a_prepared_stream(self):
        self.camera.stop_streaming()
        result = self.camera.auto_exposure()
        self.assertTrue(result.converged)
        self.assertFalse(self.camera.is_streaming)
        self.assertEqual(self.camera._expected_exposure_us, self.camera.exposure)


class TestCameraSummary(unittest.TestCase):
    def test_cooling_and_gain_do_not_depend_on_positive_numbers(self):
        mvs = CameraStatus(backend='hikvision', is_connected=True, gain_db=0.0)
        self.assertIn('Gain:       0.00\n', mvs.summary())
        mvs.gain_unit = 'dB'
        self.assertIn('0.00 dB', mvs.summary())
        self.assertNotIn('Temp:', mvs.summary())
        for temp in (-70.5, 0.0, 18.5):
            status = CameraStatus(backend='photometrics', is_connected=True,
                                  gain_index=3, temperature_c=temp)
            summary = status.summary()
            self.assertIn(f'{temp:.1f} C', summary)
            self.assertIn('Gain index: 3', summary)
            self.assertNotIn(' dB', summary)


class TestFrameSnapshots(unittest.TestCase):
    def test_timed_read_never_repeats_an_old_frame_after_timeout(self):
        for cls in (BaseCamera, HikvisionCamera, PhotometricsCamera):
            with self.subTest(backend=cls.__name__):
                camera = cls.__new__(cls)
                BaseCamera.__init__(camera)
                camera._publish_frame(np.ones((2, 3)), {'frame_num': 1})
                original = camera.get_latest_frame(timeout=.01)
                original[:] = -1
                self.assertIsNone(camera.get_latest_frame(timeout=.01))
                self.assertIsNone(camera.get_latest_frame(timeout=0))
                np.testing.assert_array_equal(camera.get_latest_frame(), np.ones((2, 3)))
                camera._publish_frame(np.full((2, 3), 2), {'frame_num': 1})
                self.assertTrue(np.all(camera.get_latest_frame(timeout=0) == 2))
                self.assertIsNone(camera.get_latest_frame(timeout=0))

    def test_new_handle_forgets_frame_metadata_and_old_format_constraints(self):
        camera = BaseCamera()
        camera.expect_frame_format(3, 2, 17, exposure_us=5, frame_rate=1)
        camera._mark_stream_started()
        camera._publish_frame(np.ones((2, 3)), {'frame_num': 1})
        old = camera.get_frame_snapshot(copy=False)
        camera._reset_frame_source()
        self.assertIsNone(camera.get_latest_frame())
        self.assertIsNone(camera.get_latest_frame_info())
        self.assertIsNone(camera.frame_progress[-1])
        self.assertEqual(camera.frame_count, 0)
        self.assertEqual(camera._expected_pixel_type, 0)
        self.assertIsNone(camera._expected_exposure_us)
        self.assertIsNone(camera._expected_frame_rate)
        camera._mark_stream_started()
        camera._publish_frame(np.full((4, 3), 2), {'frame_num': 1})
        self.assertEqual(camera.get_frame_snapshot(old.token).frame.shape, (4, 3))
        self.assertTrue(np.all(old.frame == 1))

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
