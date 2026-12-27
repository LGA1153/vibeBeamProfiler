"""Native sensor spacing, optional vendor metadata and manual overrides."""

from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from beam_profiler import camera_hikvision as mvs
from beam_profiler import camera_photometrics as pvcam
from beam_profiler._camera_base import CameraNotAvailable, CameraStatus
from beam_profiler.application_state import PixelPitch
from beam_profiler.camera_gentl import GenTLCamera
from beam_profiler.camera_operations import detect_pixel_pitch
from beam_profiler.camera_session import CameraSessionController
from beam_profiler.preferences import StartupPreferences
from beam_profiler.presentation import Units
from tests.fake_camera import device
from tests.test_camera_commands import SessionTest


class TestPitchMetadata(unittest.TestCase):
    def test_genicam_float_nodes_override_known_model_on_both_backends(self):
        with patch.object(mvs, '_MVS_AVAILABLE', True):
            hikvision = mvs.HikvisionCamera()
        for backend, manager, reader in (('hikvision', hikvision, 'get_float_param'),
                                         ('gentl', GenTLCamera(), '_read')):
            with self.subTest(backend=backend), patch.object(manager, reader) as read:
                read.side_effect = {'SensorPixelWidth': 3.45, 'SensorPixelHeight': 3.45,
                                    'PixelSize': 12, 'SensorWidth': 1280}.get
                status = CameraStatus(backend=backend, device_model='MV-CU013-A0UM')
                self.assertEqual(detect_pixel_pitch(manager, status), PixelPitch(3.45, 'GenICam'))
                self.assertEqual(read.call_args_list, [call('SensorPixelWidth'), call('SensorPixelHeight')])

    def test_pvcam_uses_center_spacing_in_nanometers_not_active_area(self):
        constants = SimpleNamespace(PARAM_PIX_SER_DIST=1, PARAM_PIX_PAR_DIST=2,
                                    PARAM_PIX_SER_SIZE=3, PARAM_PIX_PAR_SIZE=4)
        with patch.multiple(pvcam, _PVCAM_AVAILABLE=True, _const=constants):
            camera = pvcam.PhotometricsCamera()
            handle = camera._cam = Mock()
            handle.check_param.return_value = True
            handle.get_param.side_effect = {1: 6500, 2: 6500, 3: 6100, 4: 6100}.get
            status = CameraStatus(backend='photometrics', device_model='New model')
            self.assertEqual(detect_pixel_pitch(camera, status), PixelPitch(6.5, 'PVCAM'))
            self.assertEqual(handle.get_param.call_args_list, [call(1), call(2)])
            handle.check_param.side_effect = {1: True, 2: False}.get
            self.assertEqual(detect_pixel_pitch(camera, status), PixelPitch())
            handle.check_param.side_effect = RuntimeError('not available')
            status.device_model = 'Prime 95B'
            self.assertEqual(detect_pixel_pitch(camera, status), PixelPitch(11., 'Model'))
            camera._cam = None

    def test_bad_or_partial_metadata_falls_back_only_to_an_exact_known_model(self):
        manager = Mock()
        status = CameraStatus(backend='hikvision', device_model='MV-CU013-A0UM')
        for pair in (None, (None, 4.8), (0, 0), (-1, -1), (True, True), ('4.8', '4.8'),
                     (float('nan'), 4), (float('inf'), float('inf'))):
            with self.subTest(pair=pair):
                manager.get_pixel_pitch_um.return_value = pair
                self.assertEqual(detect_pixel_pitch(manager, status), PixelPitch(4.8, 'Model'))
                other = replace(status, device_model='MV-CU013-A0UM-Other')
                self.assertEqual(detect_pixel_pitch(manager, other), PixelPitch())
        manager.get_pixel_pitch_um.reset_mock()
        self.assertEqual(detect_pixel_pitch(manager, replace(status, backend='usb')), PixelPitch())
        manager.get_pixel_pitch_um.assert_not_called()


class TestPitchConnections(SessionTest):
    async def test_reopen_drops_stale_sdk_pitch_and_uses_verified_model_if_status_omits_it(self):
        get_status = self.driver.get_status

        def binned(camera):
            return replace(get_status(camera), binning=(2, 2), device_model='')

        with patch.object(self.driver, 'get_status', binned), patch.object(
                self.driver, 'get_pixel_pitch_um', side_effect=[(2.5, 2.5), None, None]):
            s = await self.cameras.connect(self.a)
            self.assertEqual(s.image.pixel_size_um, 2.5)
            self.assertEqual(Units.for_camera(s.image, s.config).convert(50), 250.)
            await self.cameras.disconnect(s)
            s = await self.cameras.connect(self.a)
            self.assertEqual((s.image.pixel_size_um, s.image.display_unit), (None, 'px'))
            self.b.model = 'MV-CU013-A0UM'
            other = await self.cameras.connect(self.b)
            self.assertEqual((other.image.pixel_size_um, other.image.pitch_source), (4.8, 'Model'))
            self.assertEqual(Units.for_camera(other.image, other.config).convert(50), 480.)

    async def test_read_once_per_connection_and_never_open_gentl_for_missing_nodes(self):
        alternate = replace(self.a, backend='gentl')
        self.a.model = 'MV-CU013-A0UM'
        self.a.fallback = alternate
        generic = Mock()
        generic.is_sdk_available.return_value = False
        self.cameras.drivers = {'fake': self.driver, 'gentl': generic}
        with patch.object(self.driver, 'get_pixel_pitch_um', side_effect=[
                CameraNotAvailable('missing optional nodes'), (2.25, 2.25), (2.25, 3.5)]) as read:
            session = await self.cameras.connect(self.a, start=True)
            self.assertEqual(session.image.pixel_size_um, 4.8)
            self.assertEqual(session.image.pitch_source, 'Model')
            await self.cameras.refresh()
            await self.controls.set_exposure(session, 9000)
            await self.cameras.stop(session)
            await self.cameras.start(session)
            read.assert_called_once()
            generic.assert_not_called()
            self.assertEqual(self.bus.events.count(('A', 'open')), 1)
            await self.cameras.reconnect(session)
            self.assertEqual(session.image.pixel_size_um, 2.25)
            self.assertEqual(session.image.pitch_source, 'GenICam')
            await self.cameras.reconnect(session)
            self.assertIsNone(session.image.pixel_size_um)
            self.assertEqual(Units.for_camera(session.image, session.config), Units())
            self.assertEqual(read.call_count, 3)

    async def test_manual_value_survives_restart_only_for_verified_identity_and_can_be_cleared(self):
        c = self.cameras
        with patch.object(self.driver, 'get_pixel_pitch_um', return_value=(3., 3.)) as read:
            session = await c.connect(self.a, start=True)
            await c.set_pixel_pitch(session, 3.123456)
            session.image.set_unit('mm')
            read.return_value = (2.2, 2.2)
            await c.reconnect(session)
            self.assertEqual((session.image.pixel_size_um, session.image.display_unit), (3.123456, 'mm'))
            await c.release_all()
            restarted = CameraSessionController(self.folder)
            self.addAsyncCleanup(restarted.disconnect_all)
            await restarted.startup(None)
            a = restarted.active
            self.assertEqual((a.image.pixel_size_um, a.image.pitch_source), (3.123456, 'Manual'))
            other = await restarted.connect(restarted.devices[1])
            self.assertEqual((other.image.pixel_size_um, other.image.pitch_source), (2.2, 'GenICam'))
            await restarted.set_pixel_pitch(a, None)
            self.assertEqual((a.image.pixel_size_um, a.image.pitch_source), (2.2, 'GenICam'))
            prefs = StartupPreferences.read(c.preferences_path)
            self.assertEqual(prefs.last_camera.identity, other.identity)
            self.assertFalse(prefs.manual_pitch_um)

    async def test_mac_override_survives_verified_serial_becoming_available(self):
        d = device('', mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [replace(d, serial='A')]
        StartupPreferences().with_pitch(d.mac_id, 4.5).write(self.cameras.preferences_path)
        await self.cameras.startup(0)
        session = self.cameras.active
        self.assertEqual(session.image.pixel_size_um, 4.5)
        prefs = StartupPreferences.read(self.cameras.preferences_path)
        self.assertEqual(prefs.manual_pitch_um, {session.identity: 4.5})
        await self.cameras.set_pixel_pitch(session, None)
        self.assertFalse(StartupPreferences.read(self.cameras.preferences_path).manual_pitch_um)

    async def test_anonymous_and_demo_edits_do_not_persist(self):
        self.bus.devices = [device('')]
        await self.cameras.refresh()
        s = await self.cameras.connect(self.cameras.devices[0])
        await self.cameras.set_pixel_pitch(s, 2.4)
        self.assertEqual(s.image.pixel_size_um, 2.4)
        self.assertFalse(self.cameras.preferences.manual_pitch_um)
        demo = CameraSessionController(self.folder, demo=True)
        await demo.set_pixel_pitch(None, 1.2)
        self.assertEqual(demo.demo_image.pixel_size_um, 1.2)
        self.assertFalse(demo.preferences_path.exists())

    async def test_invalid_persisted_values_never_enable_physical_units(self):
        for raw in (True, 0, -1, float('inf'), '3.45', [], None):
            with self.subTest(raw=raw):
                path = self.cameras.preferences_path
                path.write_text(json.dumps({'restore_last_camera': False,
                                            'manual_pitch_um': {self.a.stable_id: raw}}), encoding='utf-8')
                prefs = StartupPreferences.read(path)
                self.assertFalse(prefs.restore_last_camera)
                self.assertFalse(prefs.manual_pitch_um)
