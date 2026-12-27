"""USB video selection, row layout, lifecycle and disabled controls."""

from contextlib import nullcontext
import ctypes
from dataclasses import replace
from datetime import datetime
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler._camera_base import CameraError, CameraStopError
from beam_profiler.camera_session import same_device
from beam_profiler.camera_usb import UsbCamera, _gray_frame
from beam_profiler.preferences import StartupPreferences
from beam_profiler.quick_save import SaveOptions
from tests.fake_camera import device
from tests.web_fixture import WebTest


class TestUsbFrames(unittest.TestCase):
    def test_padding_orientation_and_bgr_to_gray(self):
        data = bytes([255, 0, 0, 0, 0, 255, 99, 99, 0, 255, 0, 23, 23, 23, 99, 99])
        frame = _gray_frame(data, (2, 2, 8, True, 30))
        np.testing.assert_array_equal(frame, [[150, 23], [29, 76]])
        self.assertEqual(frame.dtype, np.float32)
        with self.assertRaises(CameraError):
            _gray_frame(data[:-1], (2, 2, 8, True, 30))

    def test_device_path_never_authorizes_startup_or_reconnect(self):
        a = device('', backend='usb', name='usb path 1')
        self.assertIsNone(StartupPreferences().opened(a, True).last_camera)
        self.assertTrue(same_device(a, replace(a, index=3)))
        self.assertFalse(same_device(a, replace(a, camera_name='usb path 2')))

    @unittest.skipUnless(sys.platform == 'win32', 'Windows DirectShow')
    def test_async_native_graph_waits_for_confirmed_state(self):
        from beam_profiler import _directshow as ds
        graph = ds.Graph()
        graph._control = object()
        states = iter([(ds._VFW_S_STATE_INTERMEDIATE, 2), (0, 2), (0, 2), (0, 0)])

        def native(control, slot, name, *args):
            if name == 'GetState':
                hr, state = next(states)
                ctypes.cast(args[1], ctypes.POINTER(ctypes.c_long))[0] = state
                return hr
            return 1 if name == 'Run' else 0

        with patch.object(ds, '_call', side_effect=native), patch.object(ds.time, 'sleep') as delay:
            graph.start()
            delay.assert_called_once()
            with self.assertRaises(CameraStopError):
                graph.stop()
            self.assertTrue(graph._running)
            graph.stop()
            self.assertFalse(graph._running)


@unittest.skipUnless(sys.platform == 'win32', 'Windows DirectShow')
class TestUsbBackend(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        from beam_profiler import _directshow as ds
        UsbCamera.init_sdk()
        self.addCleanup(UsbCamera.finalize_sdk)
        self.graph = Mock()
        self.graph.open.return_value = (2, 2, 8, False, 25.)
        self.factory = self.enterContext(patch.object(ds, 'Graph', return_value=self.graph))
        self.enterContext(patch.object(ds, 'devices', side_effect=lambda: nullcontext([
            ('usb-path', 'Webcam', object())])))
        self.cameras.drivers = {'usb': UsbCamera}
        await self.cameras.refresh()
        self.usb, = self.cameras.devices
        self.factory.assert_not_called()

    async def test_usb_stream_is_gray_and_has_no_fabricated_hardware_values(self):
        # A video device name alone cannot establish its output pixel pitch.
        self.usb.model = 'MV-CS200-10UM'
        await self.cameras.startup(0)
        session = self.cameras.active
        self.assertIsNotNone(session)
        self.assertIsNone(session.identity)
        self.assertIsNone(self.cameras.preferences.last_camera)
        receive = self.graph.open.call_args.args[1]
        data = ctypes.create_string_buffer(bytes([17] * 16))
        receive(ctypes.addressof(data), 16)
        self.assertTrue(self.stream.analysis.process_next(timeout=1))
        snap = self.stream.latest_analysis().frame_snapshot
        self.assertTrue(snap.metadata['color_converted_to_mono'])
        self.assertTrue(np.all(snap.frame == 17))
        browser = self.build_page()
        await self.tick(browser)
        view = browser.view
        self.assertIsNone(view.units.pitch)
        capture, = view.state.captures.values()
        info = capture.metadata(capture.publication.result, datetime.now(), SaveOptions())
        self.assertIsNone(info['camera']['exposure_us'])
        self.assertIsNone(info['camera']['gain_db'])
        for widget in (view.live.auto, view.live.exposure, view.settings.gain,
                       view.settings.binning, view.settings.set_roi, view.settings.format, view.bar.retry):
            self.assertFalse(widget.enabled)
        self.assertIsNone(view.live.exposure.value)
        self.assertIsNone(view.settings.gain.value)
        self.assertIsNone(view.settings.binning.value)
        self.assertTrue(view.live.capture.enabled)
        with self.assertRaisesRegex(CameraError, 'does not support'):
            await self.controls.set_gain(session, 5)
        self.graph.stop.assert_not_called()
        await self.cameras.stop(session)
        receive(ctypes.addressof(data), 16)
        self.assertIsNone(session.manager.get_frame_snapshot())
        await self.cameras.start(session)
        self.graph.open.assert_called_once()
        self.assertIsNone(session.manager.get_frame_snapshot())
        await self.cameras.disconnect(session)
        self.graph.close.assert_called_once()

    async def test_stop_and_release_failures_retain_graph_until_retry(self):
        cam = await self.cameras.connect(self.usb, start=True)
        self.graph.stop.side_effect = [CameraStopError('busy'), None]
        with self.assertRaises(CameraStopError):
            await self.cameras.stop(cam)
        self.assertTrue(cam.manager.stop_error)
        self.assertIs(cam.manager._graph, self.graph)
        await self.cameras.stop(cam)
        self.graph.close.side_effect = [CameraError('still in use'), None]
        with self.assertRaises(CameraStopError):
            await self.cameras.disconnect(cam)
        self.assertTrue(cam.manager.is_open)
        with self.assertRaises(CameraError):
            await self.cameras.connect(self.usb)
        await self.cameras.disconnect(cam)
        self.assertEqual(self.graph.close.call_count, 2)
