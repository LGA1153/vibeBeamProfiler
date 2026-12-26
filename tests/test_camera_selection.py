import asyncio
import threading
import unittest
from unittest.mock import patch

import numpy as np
from nicegui import ui
from nicegui.client import Client
from nicegui.page import page

import live_profiler_web as web
from beam_profiler import _camera_base
from beam_profiler._camera_base import BaseCamera, CameraStatus, DeviceInfo
from beam_profiler.camera_session import get_camera_session


class SelectionCamera(BaseCamera):
    @staticmethod
    def is_sdk_available():
        return True

    @staticmethod
    def enumerate_devices():
        return [
            DeviceInfo(index, 0, 'USB3', 'Test', serial, '', '', '', '', '', '', '', '', 'fake')
            for index, serial in enumerate(('A', 'B'))
        ]

    def open(self, device_index=0, exposure_us=None, gain=None):
        self.serial = self.enumerate_devices()[device_index].serial
        self._opened = True

    def close(self):
        self._opened = False

    def start_streaming(self):
        self._streaming = True

    def stop_streaming(self):
        self._streaming = False

    def get_status(self):
        return CameraStatus(device_model='Test', device_serial=self.serial, backend='fake',
                            sensor_width=64, sensor_height=48, width=64, height=48,
                            pixel_format='Mono8', bit_depth=8, exposure_us=1000, gain_db=0)

    def get_roi(self):
        return dict(offset_x=0, offset_y=0, width=64, height=48)

    def reset_roi(self):
        return 0, 0, 64, 48

    def set_roi(self, *roi):
        return roi

    def set_pixel_format(self, _format):
        return True

    def set_exposure(self, value):
        return value

    def set_gain(self, value):
        return value

    def get_supported_pixel_formats(self):
        return [dict(symbolic='Mono8', value=0)]


class TestCameraSelection(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(_camera_base._BACKEND_REGISTRY, {'fake': SelectionCamera},
                                     clear=True))
        self.enterContext(patch.object(web, '_camera_log'))
        self.devices = SelectionCamera.enumerate_devices()
        self.state = dict(mgr=None, demo=False, camera_index=0, _devices=self.devices,
                          _current_device_id=self.devices[0].stable_id,
                          _current_device_info=self.devices[0])
        self.session = get_camera_session(self.state)
        self.addCleanup(self.session.analysis.stop)

    def build_page(self):
        client = Client(page('/camera-selection'), request=None)
        self.addCleanup(client.delete)
        button = ui.button
        callbacks = {}

        def capture_button(text='', **kwargs):
            callbacks[text] = kwargs.get('on_click')
            return button(text, **kwargs)

        with client, patch.object(ui, 'button', capture_button):
            web.build_app(shared=self.state)
        selector = next(element for element in client.elements.values()
                        if isinstance(element, ui.select) and element.options
                        and web._device_label(self.devices[0]) in element.options)
        update = next(element.callback for element in client.elements.values()
                      if isinstance(element, ui.timer) and element.callback.__name__ == 'update_loop')
        return selector, callbacks, update

    async def test_buttons_use_clicked_page_and_other_pages_observe_switch(self):
        first, buttons, _ = self.build_page()
        second, _, update_second = self.build_page()
        first.value = web._device_label(self.devices[1])
        await buttons['Reconnect']()
        self.assertEqual(self.state['mgr'].serial, 'B')
        update_second()
        self.assertEqual(second.value, first.value)

    async def test_incomplete_readback_closes_manager_before_adoption(self):
        self.build_page()
        camera = SelectionCamera()
        status = CameraStatus(device_serial='B', width=0, height=48, pixel_format='Mono8')
        with patch.object(web, 'get_camera_class', return_value=lambda: camera), \
                patch.object(camera, 'get_status', return_value=status):
            await self.state['_reconnect'](self.devices[1])
        self.assertEqual(self.state['connection_state'], 'disconnected')
        self.assertIn('readback', self.state['connection_error'])
        self.assertIsNone(self.state['mgr'])
        self.assertFalse(camera.is_open)
        self.assertFalse(camera.is_streaming)

    async def test_failed_probe_release_blocks_active_rescan_until_closed(self):
        _, buttons, _ = self.build_page()
        probe = SelectionCamera()
        probe.open()
        error = _camera_base.CameraProbeCloseError(probe, RuntimeError('busy'))
        with patch.object(web, 'enumerate_all_devices_with_errors',
                          side_effect=[error, (self.devices, {})]) as scan:
            await buttons['Refresh']()
            self.assertIs(self.session.retained_manager, probe)
            self.assertEqual(self.state['_devices'], [])
            self.assertEqual(self.state['connection_state'], 'disconnected')
            await buttons['Refresh']()
            scan.assert_called_with(allow_camera_open=False)
        await self.state['_reconnect'](self.devices[1])
        self.assertFalse(probe.is_open)
        self.assertIsNone(self.session.retained_manager)
        self.assertEqual(self.state['mgr'].serial, 'B')

    async def test_refresh_preserves_each_pages_pending_selection(self):
        first, buttons, _ = self.build_page()
        second, _, update_second = self.build_page()
        first.value = web._device_label(self.devices[1])
        devices = SelectionCamera.enumerate_devices()
        devices[0].index, devices[1].index = 1, 0
        with patch.object(web, 'enumerate_all_devices_with_errors', return_value=(devices, {})):
            await buttons['Refresh']()
        self.assertEqual(first.value, web._device_label(devices[1]))
        update_second()
        self.assertEqual(second.value, web._device_label(devices[0]))

    async def _clear_during_open(self, buttons, target):
        opened, release = threading.Event(), threading.Event()
        original_open = SelectionCamera.open

        def delayed_open(camera, *args, **kwargs):
            original_open(camera, *args, **kwargs)
            opened.set()
            if not release.wait(4):
                raise TimeoutError('Camera open was not released')

        with patch.object(SelectionCamera, 'open', delayed_open), \
                patch.object(web, 'RECONNECT_ATTEMPT_DELAYS', (0.0,)):
            if target is None:
                self.state['_check_camera_health']()
                operation = self.state['_recovery_task']
            else:
                operation = asyncio.create_task(self.state['_reconnect'](target))
            try:
                self.assertTrue(await asyncio.to_thread(opened.wait, 3))
                buttons['Clr']()
                buttons['Clear']()
            finally:
                release.set()
            await operation
        self.assertEqual(self.state['connection_state'], 'connected')

    async def test_clear_during_manual_or_automatic_same_camera_reconnect(self):
        _, buttons, _ = self.build_page()
        await self.state['_reconnect'](self.devices[0])
        for target in (self.devices[0], None):
            with self.subTest(automatic=target is None):
                self.state['dark_frame'] = np.ones((48, 64))
                self.state['_snap'] = {'_manual': False, 'centroid_x': 10, 'centroid_y': 20}
                await self._clear_during_open(buttons, target)
                self.assertIsNone(self.state['dark_frame'])
                self.assertIsNone(self.state['_background_snapshot'])
                self.assertIsNone(self.state['_snap'])

    async def test_clear_during_switch_only_updates_outgoing_camera(self):
        _, buttons, _ = self.build_page()
        await self.state['_reconnect'](self.devices[1])
        background = self.state['dark_frame'] = np.full((48, 64), 2)
        reference = self.state['_snap'] = {'_manual': False, 'centroid_x': 2, 'centroid_y': 3}
        await self.state['_reconnect'](self.devices[0])
        self.state['dark_frame'] = np.ones((48, 64))
        self.state['_snap'] = {'_manual': False, 'centroid_x': 10, 'centroid_y': 20}
        await self._clear_during_open(buttons, self.devices[1])
        self.assertIs(self.state['dark_frame'], background)
        self.assertEqual(self.state['_snap'], reference)
        await self.state['_reconnect'](self.devices[0])
        self.assertIsNone(self.state['dark_frame'])
        self.assertIsNone(self.state['_snap'])

    async def test_superseded_auto_open_closes_before_manual_open(self):
        self.build_page()
        await self.state['_reconnect'](self.devices[0])
        # A simulated streaming manager without a live worker triggers recovery.
        opened, release = threading.Event(), threading.Event()
        order = []
        original_open = SelectionCamera.open
        run_io = self.session.run_io

        def delayed_open(camera, *args, **kwargs):
            original_open(camera, *args, **kwargs)
            order.append('open ' + camera.serial)
            if camera.serial == 'A':
                opened.set()
                if not release.wait(4):
                    raise TimeoutError('Opening A was not released')

        async def observe_io(callback, *args, **kwargs):
            if opened.is_set() and args and isinstance(args[0], SelectionCamera):
                held = self.session.operation_lock.locked()
                result = await run_io(callback, *args, **kwargs)
                if not args[0].is_open:
                    order.append('close A under lock' if held else 'unlocked close')
                return result
            return await run_io(callback, *args, **kwargs)

        with patch.object(SelectionCamera, 'open', delayed_open), \
                patch.object(self.session, 'run_io', observe_io), \
                patch.object(web, 'RECONNECT_ATTEMPT_DELAYS', (0.0,)):
            self.state['_check_camera_health']()
            recovery = self.state['_recovery_task']
            self.assertTrue(await asyncio.to_thread(opened.wait, 3))
            switch = asyncio.create_task(self.state['_reconnect'](self.devices[1]))
            await asyncio.sleep(0)  # Queue the manual operation behind the SDK open.
            release.set()
            await asyncio.gather(switch, recovery)
            self.assertEqual(order, ['open A', 'close A under lock', 'open B'])
            self.assertEqual(self.state['mgr'].serial, 'B')
