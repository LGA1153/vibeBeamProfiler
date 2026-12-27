"""Hardware sampling choices, verified changes and the merged Camera panel."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from beam_profiler._camera_base import BaseCamera, CameraError
from beam_profiler.application_state import Reference
from beam_profiler.camera_hikvision import HikvisionCamera
from beam_profiler.control import ControlLost
from tests.fake_camera import FakeCamera
from tests.test_camera_commands import SessionTest
from tests.web_fixture import WebTest


class BinningCamera(FakeCamera):
    controls = FakeCamera.controls | {'binning'}
    factors = (1, 1)

    def get_binning(self):
        return self.factors

    def get_supported_binning(self):
        return (1, 2, 4)

    def _write_binning(self, factors):
        assert not self.is_streaming
        self.bus.record(self, 'binning')
        self.factors = factors

    def get_sensor_size(self):
        return 64 // self.factors[0], 48 // self.factors[1]

    def reset_roi(self):
        return self.set_roi(0, 0, *self.get_sensor_size())

    def get_status(self):
        w, h = self.get_sensor_size()
        return replace(super().get_status(), sensor_width=w, sensor_height=h,
                       binning=self.factors, decimation=self.get_decimation())


class TestBinningSession(SessionTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.cameras.drivers = {'fake': type('Camera', (BinningCamera,), {'bus': self.bus})}
        self.s = await self.cameras.connect(self.a, start=True)

    async def test_active_change_replaces_the_grid_and_invalidates_old_images(self):
        s = self.s
        await self.controls.set_roi(s, 24, 18, 32, 24)
        await self.capture(s)
        s.image.reference = Reference(8, 7)
        s.manager.publish()
        self.assertTrue(self.stream.analysis.process_next())
        self.bus.events.clear()
        await self.controls.set_binning(s, 2)
        self.assertEqual([op for _, op in self.bus.events], ['stop', 'binning', 'roi', 'read', 'start'])
        self.assertEqual(s.config.roi, (0, 0, 32, 24))
        self.assertIsNone(s.image.reference)
        self.assertIsNone(s.image.background)
        self.assertIsNone(self.stream.latest_analysis())
        self.assertIsNone(s.manager.get_frame_snapshot())
        s.manager.publish()
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().frame_snapshot.frame.shape, (24, 32))

    async def test_invalid_or_unchanged_factor_does_not_stop_or_reset_a_crop(self):
        await self.controls.set_roi(self.s, 24, 18, 32, 24)
        self.bus.events.clear()
        for value in (True, 0, -1, 2., 3, '4', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                await self.controls.set_binning(self.s, value)
        await self.controls.set_binning(self.s, 1)
        self.assertFalse(self.bus.events)
        self.assertEqual(self.s.config.roi, (8, 6, 32, 24))

    async def test_standby_and_reconnect_use_new_grid_before_restoring_crop(self):
        s = self.s
        await self.cameras.stop(s)
        await self.controls.set_binning(s, 4)
        self.assertEqual(s.config.roi, (0, 0, 16, 12))
        self.assertFalse(self.bus.streaming)
        await self.controls.set_roi(s, 7, 6, 8, 6)
        self.bus.events.clear()
        await self.cameras.reconnect(s)
        self.assertLess(self.bus.events.index(('A', 'binning')), self.bus.events.index(('A', 'roi')))
        self.assertEqual((s.config.status.binning, s.config.roi), ((4, 4), (3, 3, 8, 6)))
        self.assertFalse(self.bus.streaming)
        await self.controls.reset_roi(s)
        self.assertEqual(s.config.roi, (0, 0, 16, 12))

    async def test_failed_reconnect_write_does_not_apply_crop_to_wrong_grid(self):
        await self.controls.set_binning(self.s, 2)
        await self.controls.set_roi(self.s, 7, 6, 8, 6)
        self.bus.failures.add(('A', 'binning'))
        self.bus.events.clear()
        await self.cameras.reconnect(self.s)
        self.assertNotIn(('A', 'roi'), self.bus.events)
        self.assertEqual(self.s.config.roi, (0, 0, 64, 48))
        self.assertTrue(any('binning' in message for message, _ in self.cameras.notifications))

    async def test_failed_second_axis_restores_first_axis_and_crop_before_resuming(self):
        s = self.s
        await self.controls.set_roi(s, 24, 18, 32, 24)
        write = s.manager._write_binning

        def partial(factors):
            if factors == (2, 2):
                s.manager.factors = (2, 1)
                s.manager.reset_roi()
                raise CameraError('Vertical rejected')
            write(factors)

        with patch.object(s.manager, '_write_binning', partial), self.assertRaisesRegex(CameraError, 'Vertical'):
            await self.controls.set_binning(s, 2)
        self.assertEqual(s.config.status.binning, (1, 1))
        self.assertEqual(s.config.roi, (8, 6, 32, 24))
        self.assertTrue(s.manager.is_streaming)

    async def test_readback_failure_keeps_stream_stopped(self):
        self.bus.failures.add(('A', 'read'))
        with self.assertRaisesRegex(CameraError, 'readback'):
            await self.controls.set_binning(self.s, 2)
        self.assertFalse(self.bus.streaming)
        self.assertIsNone(self.stream.active)
        self.assertFalse(self.s.ready)

    async def test_old_page_cannot_issue_a_binning_request(self):
        previous = self.cameras.control.enter('first')
        self.cameras.control.take_over('second')
        self.bus.events.clear()
        with self.assertRaises(ControlLost):
            await self.controls.set_binning(self.s, 2, lease=previous)
        self.assertFalse(self.bus.events)

    async def test_reconnect_with_decimation_changed_skips_binning_and_roi(self):
        await self.controls.set_binning(self.s, 2)
        self.bus.events.clear()
        with patch.object(type(self.s.manager), 'get_decimation', return_value=(2, 2)):
            await self.cameras.reconnect(self.s)
        self.assertNotIn(('A', 'binning'), self.bus.events)
        self.assertNotIn(('A', 'roi'), self.bus.events)
        self.assertEqual(self.s.config.binning_factors, ())
        self.assertTrue(any('Decimation changed' in message for message, _ in self.cameras.notifications))


class TestBinningPanel(WebTest):
    async def test_standby_readback_failure_reverts_to_last_confirmed_value(self):
        self.cameras.drivers = {'fake': type('Camera', (BinningCamera,), {'bus': self.bus})}
        s = await self.cameras.connect(self.a)
        view = self.build_page().view
        self.bus.failures.add(('A', 'read'))
        view.settings.binning.value = 2
        await view.on('binning')()
        self.assertEqual(s.phase, 'Readback failed')
        self.assertEqual(view.settings.binning.value, 1)
        self.assertFalse(view.settings.binning.enabled)

    async def test_panel_switches_and_follows_committed_roi_and_active_camera(self):
        self.cameras.drivers = {'fake': type('Camera', (BinningCamera,), {'bus': self.bus})}
        s = await self.cameras.connect(self.a, start=True)
        s.image.set_pitch(2.4)
        page = self.build_page()
        view, panel = page.view, page.view.settings
        self.assertTrue(panel.binning.enabled)
        self.assertEqual(panel.binning.options, {1: '1×1', 2: '2×2', 4: '4×4'})
        panel.binning.value = 2
        await view.on('binning')()
        self.assertEqual(s.config.status.binning, (2, 2))
        self.assertEqual(view.units.pitch, 4.8)
        self.assertEqual([f.value for f in panel.roi], [16, 12, 32, 24])
        self.bus.failures.add(('A', 'binning'))
        panel.binning.value = 4
        await view.on('binning')()
        self.assertEqual(panel.binning.value, 2)
        self.cameras.drivers = {'fake': self.driver}
        await self.cameras.connect(self.b, start=True)
        view.sync()
        self.assertFalse(panel.binning.enabled)
        self.assertEqual(panel.binning.value, 1)
        self.assertEqual([f.value for f in panel.roi], [32, 24, 64, 48])


class TestMvsBinning(unittest.TestCase):
    def setUp(self):
        cam = self.cam = HikvisionCamera.__new__(HikvisionCamera)
        BaseCamera.__init__(cam)
        cam._cam = SimpleNamespace()
        cam._opened = True
        self.addCleanup(setattr, cam, '_cam', None)
        self.addCleanup(setattr, cam, '_opened', False)
        self.codes = {7: 1, 9: 2, 11: 4}
        cam._get_enum_symbolic = lambda name, code: name + str(self.codes[code])
        cam.get_roi = Mock(return_value=dict(offset_x=0, offset_y=0, width=64, height=48))
        cam.reset_roi = Mock(return_value=(0, 0, 32, 24))
        cam.get_sensor_size = Mock(return_value=(32, 24))

    def test_mixed_enum_and_integer_options_use_real_codes_and_intersection(self):
        cam = self.cam
        node = dict(symbolic='BinningHorizontal1', value=7, supported=[7, 9, 11])
        cam.get_enum_param = {'BinningHorizontal': node}.get
        cam.get_int_param_range = lambda key: dict(min=1, max=3, inc=1)
        cam.get_int_param = Mock(return_value=1)
        self.assertEqual(cam.get_supported_binning(), (1, 2))

        def linked(name, code):
            node.update(symbolic=cam._get_enum_symbolic(name, code), value=code)
            cam.get_int_param.return_value = self.codes[code]
            return True

        cam.set_enum_param = Mock(side_effect=linked)
        cam.set_int_param = Mock()
        cam.set_binning(2)
        cam.set_enum_param.assert_called_once_with('BinningHorizontal', 9)
        cam.set_int_param.assert_not_called()
        cam.reset_roi.assert_called_once()
        self.assertEqual(cam.get_binning(), (2, 2))

    def test_read_only_and_missing_axes_disable_writes(self):
        def access(name, mode):
            mode.value = 3 if name == 'BinningVertical' else 4
            return 0

        self.cam._cam.MV_XML_GetNodeAccessMode = access
        self.cam.get_enum_param = Mock(return_value=None)
        self.cam.get_int_param = Mock(return_value=1)
        self.cam.get_int_param_range = Mock(return_value=dict(min=1, max=4, inc=1))
        self.assertEqual(self.cam.get_supported_binning(), ())
        with self.assertRaisesRegex(CameraError, 'Unsupported'):
            self.cam.set_binning(2)
        self.cam.reset_roi.assert_not_called()
