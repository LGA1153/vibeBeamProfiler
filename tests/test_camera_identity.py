"""Device selection must be checked before any acquisition settings are written."""

import asyncio
from contextlib import chdir
import ctypes
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from beam_profiler import _camera_base
from beam_profiler import camera_hikvision as mvs, camera_photometrics as pvcam
from beam_profiler._camera_base import (
    CameraError, CameraProbeCloseError, enumerate_all_devices_with_errors,
)
from beam_profiler.camera_operations import read_camera_configuration
from beam_profiler.camera_session import CameraSessionController


def usb_descriptor(serial):
    details = SimpleNamespace(
        chModelName=b'Model', chSerialNumber=serial, chUserDefinedName=b'',
        chManufacturerName=b'Manufacturer', chDeviceVersion=b'',
    )
    return SimpleNamespace(nTLayerType=mvs.MV_USB_DEVICE,
                           SpecialInfo=SimpleNamespace(stUsb3VInfo=details))


def gige_descriptor(mac_low):
    details = usb_descriptor(b'').SpecialInfo.stUsb3VInfo
    details.nCurrentIp = 0xc0a80002
    details.nCurrentSubNetMask = 0xffffff00
    details.nDefultGateWay = 0xc0a80001
    return SimpleNamespace(nTLayerType=mvs.MV_GIGE_DEVICE,
                           nMacAddrHigh=0x0011, nMacAddrLow=mac_low,
                           SpecialInfo=SimpleNamespace(stGigEInfo=details))


class TestHikvisionSelection(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.handle = self.sdk.return_value
        self.handle.MV_CC_CreateHandle.return_value = 0
        self.handle.MV_CC_OpenDevice.return_value = 0
        self.handle.MV_CC_CloseDevice.return_value = 0
        self.handle.MV_CC_DestroyHandle.return_value = 0
        self.handle.MV_CC_GetDeviceInfo.return_value = 0
        self.handle.MV_CC_SetEnumValue.return_value = 0
        self.handle.MV_CC_GetOptimalPacketSize.return_value = 1500
        self.scan = Mock(return_value=[usb_descriptor(b'A'), usb_descriptor(b'B')])
        self.enterContext(patch.multiple(
            mvs, create=True, _MVS_AVAILABLE=True, MvCamera=self.sdk,
            MV_ACCESS_Exclusive=1, MV_ACCESS_Control=2, MV_TRIGGER_MODE_OFF=0,
            _enumerate_mvs_descriptors=self.scan,
        ))
        self.camera = mvs.HikvisionCamera()
        self.addCleanup(self.camera.close)
        self.camera.get_string_param = Mock(return_value='A')
        self.camera._set_exposure_gain = Mock()
        self.selected = self.camera.enumerate_devices()[0]

    def test_sdk_lifecycle_errors_include_the_native_code(self):
        self.sdk.MV_CC_Initialize.return_value = -2147483647
        self.sdk.MV_CC_Finalize.return_value = -2147483646
        with self.assertRaisesRegex(CameraError, '0x80000001'):
            self.camera.init_sdk()
        with self.assertRaisesRegex(CameraError, '0x80000002'):
            self.camera.finalize_sdk()

    def test_reordered_or_ambiguous_index_rejected_before_handle_creation(self):
        for serials in ((b'B', b'A'), (b'A', b'A'), (b'B',)):
            with self.subTest(serials=serials):
                self.scan.return_value = [usb_descriptor(s) for s in serials]
                with self.assertRaises(CameraError):
                    self.camera.open_selected(self.selected)
                self.sdk.assert_not_called()

    def test_opened_serial_mismatch_aborts_before_first_write(self):
        self.camera.get_string_param.return_value = 'B'
        with self.assertRaises(CameraError):
            self.camera.open_selected(self.selected, exposure_us=10000, gain=0)
        self.handle.MV_CC_SetEnumValue.assert_not_called()
        self.camera._set_exposure_gain.assert_not_called()
        self.handle.MV_CC_CloseDevice.assert_called_once()
        self.handle.MV_CC_DestroyHandle.assert_called_once()
        self.assertFalse(self.camera.is_open)

    def test_missing_current_exposure_or_gain_never_writes_a_guessed_value(self):
        for missing in ('ExposureTime', 'Gain'):
            with self.subTest(missing=missing):
                values = {'ExposureTime': 7000.0, 'Gain': 0.0, missing: None}
                self.camera.get_float_param = values.get
                with self.assertRaisesRegex(CameraError, missing):
                    self.camera.open_selected(self.selected)
                self.camera._set_exposure_gain.assert_not_called()
                self.assertFalse(self.camera.is_open)

    def test_gain_and_exposure_limits_come_from_the_current_sdk_nodes(self):
        class FloatValue(ctypes.Structure):
            _fields_ = [(name, ctypes.c_float) for name in ('fCurValue', 'fMin', 'fMax')]

        def read(name, node):
            node.fCurValue, node.fMin, node.fMax = values[name]
            return 0

        self.enterContext(patch.object(mvs, 'MVCC_FLOATVALUE', FloatValue, create=True))
        self.handle.MV_CC_GetFloatValue.side_effect = read
        values = {'Gain': (1.5, 0, 23.9812), 'ExposureTime': (1000, 5.5, 40000)}
        self.camera.open_selected(self.selected)
        info = self.camera.get_gain_info()
        self.assertEqual((info['value'], info['min']), (1.5, 0))
        self.assertAlmostEqual(info['max'], 23.9812, places=5)
        self.assertEqual(self.camera.get_exposure_limits(), (5.5, 40000))
        values['Gain'] = (3, -1, 18)
        self.assertEqual(self.camera.get_gain_info()['max'], 18)
        values['ExposureTime'] = (1000, 0, float('nan'))
        self.assertEqual(self.camera.get_exposure_limits(), (44, 830000))

    def test_open_cannot_silently_leave_a_camera_waiting_for_triggers(self):
        self.handle.MV_CC_SetEnumValue.return_value = -2147483647
        self.camera.get_enum_param = Mock(return_value={'value': 1, 'symbolic': 'On'})
        with self.assertRaisesRegex(CameraError, 'TriggerMode'):
            self.camera.open_selected(self.selected, exposure_us=5000, gain=0)
        self.camera._set_exposure_gain.assert_not_called()
        self.assertIsNone(self.camera._cam)
        self.handle.MV_CC_DestroyHandle.assert_called_once()

    def test_read_only_trigger_already_off_is_usable(self):
        self.handle.MV_CC_SetEnumValue.return_value = -2147483647
        self.camera.get_enum_param = Mock(return_value={'value': 0, 'symbolic': 'Off'})
        self.camera.open_selected(self.selected, exposure_us=5000, gain=0)
        self.assertTrue(self.camera.is_open)

    def test_status_requires_readable_offsets_exposure_and_gain(self):
        self.camera.open_selected(self.selected, exposure_us=5000, gain=0)
        values = dict(SensorWidth=640, SensorHeight=480, Width=128, Height=64,
                      OffsetX=0, OffsetY=0, ExposureTime=7000.0, Gain=0.0)
        self.camera.get_int_param = self.camera.get_float_param = values.get
        self.camera.get_enum_param = Mock(return_value=None)
        for key in ('OffsetX', 'OffsetY', 'ExposureTime', 'Gain'):
            with self.subTest(missing=key), patch.dict(values, {key: None}):
                with self.assertRaisesRegex(CameraError, key):
                    self.camera.get_status()

    def test_status_uses_the_same_format_read_for_name_and_adc_range(self):
        self.camera.open_selected(self.selected, exposure_us=5000, gain=0)
        self.camera.get_int_param = dict(SensorWidth=640, SensorHeight=480, Width=128,
                                         Height=64, OffsetX=4, OffsetY=6).get
        self.camera.get_float_param = dict(ExposureTime=5000.0, Gain=0.0).get
        formats = iter([dict(symbolic='Mono12', value=0x01100005), None])
        self.camera.get_enum_param = lambda key: next(formats) if key == 'PixelFormat' else None
        status = self.camera.get_status()
        self.assertEqual((status.pixel_format, status.bit_depth), ('Mono12', 12))
        self.assertEqual((status.offset_x, status.offset_y, status.gain_db), (4, 6, 0))
        with self.assertRaisesRegex(CameraError, 'PixelFormat'):
            self.camera._get_auto_exposure_max_value()

    def test_connected_identity_does_not_follow_subsequent_scans(self):
        self.camera.open_selected(self.selected, exposure_us=10000, gain=0)
        self.camera._set_exposure_gain.assert_called_once()
        self.scan.return_value = [usb_descriptor(b'B')]
        self.assertEqual(self.camera.get_device_info().stable_id, 'hikvision:serial:A')
        self.assertEqual(self.scan.call_count, 2)

    def test_feature_files_in_non_ascii_runtime_use_the_same_ascii_filename(self):
        self.camera.open_selected(self.selected, exposure_us=10000, gain=0)
        self.handle.MV_CC_FeatureSave.return_value = self.handle.MV_CC_FeatureLoad.return_value = 0
        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder) / '\u5149\u675f'
            runtime.mkdir()
            with chdir(runtime):
                path = runtime / 'camera_config.cfg'
                self.assertTrue(self.camera.save_config(str(path)))
                self.assertTrue(self.camera.load_config(str(path)))
                self.handle.MV_CC_FeatureSave.assert_called_once_with(path.name)
                self.handle.MV_CC_FeatureLoad.assert_called_once_with(path.name)
                other = Path(folder) / path.name
                self.camera.load_config(str(other))
                self.handle.MV_CC_FeatureLoad.assert_called_with(str(other))

    def test_frame_grabber_vendor_field_does_not_break_mixed_device_scans(self):
        details = SimpleNamespace(chModelName=b'Model', chSerialNumber=b'GRABBER',
                                  chUserDefinedName=b'', chDeviceVersion=b'',
                                  chVendorName=b'Vendor')
        for layer, field in ((mvs.MV_GENTL_CAMERALINK_DEVICE, 'stCMLInfo'),
                             (mvs.MV_GENTL_CXP_DEVICE, 'stCXPInfo'),
                             (mvs.MV_GENTL_XOF_DEVICE, 'stXoFInfo')):
            with self.subTest(layer=layer):
                grabber = SimpleNamespace(nTLayerType=layer,
                                          SpecialInfo=SimpleNamespace(**{field: details}))
                self.scan.return_value = [grabber, usb_descriptor(b'A')]
                devices = self.camera.enumerate_devices()
                self.assertEqual(devices[0].manufacturer, 'Vendor')
                self.assertEqual(devices[1].stable_id, self.selected.stable_id)

    def test_gige_uses_parent_mac_and_verifies_open_handle_before_packet_write(self):
        descriptor = gige_descriptor(0x22334455)
        self.scan.return_value = [descriptor]
        selected = self.camera.enumerate_devices()[0]
        self.assertEqual(selected.stable_id, 'hikvision:mac:00:11:22:33:44:55')
        self.assertEqual(selected.gateway, '192.168.0.1')
        self.camera.get_string_param.return_value = ''
        with patch.object(mvs, 'MV_CC_DEVICE_INFO', create=True,
                          side_effect=[gige_descriptor(0x22334456), descriptor]):
            with self.assertRaises(CameraError):
                self.camera.open_selected(selected)
            self.handle.MV_CC_SetIntValue.assert_not_called()
            self.handle.MV_CC_SetEnumValue.assert_not_called()
            self.camera.open_selected(selected, exposure_us=10000, gain=0)
        self.camera._set_exposure_gain.assert_called_once()
        self.camera.get_int_param = Mock(return_value=1500)
        self.assertEqual(self.camera.get_network_info()['mac'], selected.mac)

    def test_new_serial_on_a_mac_restore_must_agree_with_the_live_gige_handle(self):
        descriptor = gige_descriptor(0x22334455)
        self.scan.return_value = [descriptor]
        selected = self.camera.enumerate_devices()[0]
        descriptor.SpecialInfo.stGigEInfo.chSerialNumber = b'A'
        opened = gige_descriptor(0x22334455)
        opened.SpecialInfo.stGigEInfo.chSerialNumber = b'B'
        self.camera.get_string_param.return_value = 'B'
        with patch.object(mvs, 'MV_CC_DEVICE_INFO', create=True, return_value=opened):
            with self.assertRaises(CameraError):
                self.camera.open_selected(selected, exposure_us=10000, gain=0)
        self.handle.MV_CC_SetIntValue.assert_not_called()
        self.handle.MV_CC_SetEnumValue.assert_not_called()
        self.camera._set_exposure_gain.assert_not_called()
        self.assertFalse(self.camera.is_open)

    def test_duplicate_gige_mac_is_detected_even_if_one_descriptor_has_a_serial(self):
        first = gige_descriptor(0x22334455)
        second = gige_descriptor(0x22334455)
        second.SpecialInfo.stGigEInfo.chSerialNumber = b'READABLE'
        self.scan.return_value = [first]
        selected = self.camera.enumerate_devices()[0]
        self.scan.return_value = [first, second]
        with self.assertRaisesRegex(CameraError, 'Ambiguous'):
            self.camera.open_selected(selected)
        self.sdk.assert_not_called()


class TestPhotometricsSelection(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.sdk.get_available_camera_names.return_value = ['PVC-0', 'PVC-1']
        self.handle = self.sdk.select_camera.return_value
        self.handle.serial_no = 'OTHER'
        self.handle.gain = 3
        self.enterContext(patch.multiple(pvcam, _PVCAM_AVAILABLE=True, _PyVCAMCamera=self.sdk))
        self.enterContext(patch.dict(pvcam.PhotometricsCamera._identity_cache, {
            'PVC-0': ('Test camera', 'TARGET', '', 'USB3')}, clear=True))
        self.camera = pvcam.PhotometricsCamera()
        self.addCleanup(self.camera.close)
        self.camera._apply_exposure = Mock()

    def test_pvcam_version_uses_the_binding_string_without_starting_the_sdk(self):
        api = Mock()
        api.get_pvcam_version.side_effect = [RuntimeError('driver busy'), '3.10.2']
        with patch.object(pvcam, 'pvc', api):
            self.assertIn('PVCAM unknown', self.camera.get_sdk_version())
            self.assertIn('PVCAM 3.10.2', self.camera.get_sdk_version())
        api.init_pvcam.assert_not_called()

    def test_failed_pvcam_init_is_reported_and_successful_init_is_idempotent(self):
        api = Mock()
        api.init_pvcam.side_effect = [RuntimeError('driver failed'), None]
        with patch.object(pvcam, 'pvc', api):
            with self.assertRaisesRegex(RuntimeError, 'driver failed'):
                self.camera.init_sdk()
            self.camera.finalize_sdk()
            api.uninit_pvcam.assert_not_called()
            self.camera.init_sdk()
            self.camera.init_sdk()
            self.camera.finalize_sdk()
            self.camera.finalize_sdk()
            self.assertEqual(api.init_pvcam.call_count, 2)
            api.uninit_pvcam.assert_called_once()

    def test_refresh_with_an_owned_camera_reads_only_names_and_cached_identity(self):
        with patch.dict(_camera_base._BACKEND_REGISTRY,
                        {'photometrics': pvcam.PhotometricsCamera}, clear=True):
            devices, errors = enumerate_all_devices_with_errors(allow_camera_open=False)
        self.assertEqual(errors, {})
        self.assertEqual(devices[0].stable_id, 'photometrics:serial:TARGET')
        self.assertIsNone(devices[1].stable_id)
        self.sdk.select_camera.assert_not_called()

    def test_probe_release_failure_transfers_ownership_and_stops_enumeration(self):
        for partial_open in (False, True):
            with self.subTest(partial_open=partial_open):
                self.sdk.reset_mock()
                handle = PhotometricsHandle()
                handle.serial_no = 'UNCACHED'
                self.sdk.select_camera.return_value = handle
                if partial_open:
                    def fail_after_open():
                        handle.is_open = True
                        raise RuntimeError('Setup failed after obtaining handle')
                    handle.open = fail_after_open
                handle.close = Mock(side_effect=[RuntimeError('busy'), RuntimeError('busy'), None])
                later_backend = Mock()
                registry = {'photometrics': pvcam.PhotometricsCamera, 'later': later_backend}
                with patch.dict(_camera_base._BACKEND_REGISTRY, registry, clear=True), \
                        patch.object(pvcam.PhotometricsCamera, 'init_sdk'), \
                        self.assertRaises(CameraProbeCloseError) as failure:
                    enumerate_all_devices_with_errors()
                self.sdk.select_camera.assert_called_once_with('PVC-0')
                later_backend.is_sdk_available.assert_not_called()
                self.assertEqual(self.camera._identity_cache['PVC-0'][1], 'TARGET')
                probe = failure.exception.manager
                self.assertTrue(probe.is_open)
                self.assertIs(probe._cam, handle)
                with self.assertRaises(CameraError):
                    probe.close()
                self.assertIs(probe._cam, handle)
                probe.close()
                self.assertEqual(handle.close.call_count, 3)
                self.assertFalse(probe.is_open)
                self.assertIsNone(probe._cam)

    def test_successful_probes_close_before_selecting_another_camera(self):
        handles = [PhotometricsHandle(), PhotometricsHandle()]
        handles[1].serial_no = 'SECOND'

        def select(name):
            if name == 'PVC-1':
                self.assertFalse(handles[0].is_open)
                return handles[1]
            return handles[0]

        self.sdk.select_camera.side_effect = select
        with patch.object(pvcam.PhotometricsCamera, 'init_sdk'):
            devices = self.camera.enumerate_devices()
        self.assertEqual([d.serial for d in devices], ['TARGET', 'SECOND'])
        self.assertFalse(any(handle.is_open for handle in handles))
        self.assertEqual(self.camera.enumerate_devices_without_opening()[1].serial, 'SECOND')

    def test_name_reordered_before_open(self):
        selected = self.camera.enumerate_devices_without_opening()[0]
        self.sdk.get_available_camera_names.return_value = ['PVC-1', 'PVC-0']
        with self.assertRaises(CameraError):
            self.camera.open_selected(selected)
        self.sdk.select_camera.assert_not_called()

    def test_reused_name_requires_actual_serial_before_restoring_settings(self):
        selected = self.camera.enumerate_devices_without_opening()[0]
        with self.assertRaises(CameraError):
            self.camera.open_selected(selected, exposure_us=10000, gain=1)
        self.camera._apply_exposure.assert_not_called()
        self.assertEqual(self.handle.gain, 3)
        self.handle.close.assert_called_once()
        self.assertFalse(self.camera.is_open)

    def _sessions(self, serial):
        handle = PhotometricsHandle()
        handle.serial_no = serial
        self.sdk.select_camera.return_value = handle
        controller = CameraSessionController(Path(self.enterContext(tempfile.TemporaryDirectory())))
        controller.devices = self.camera.enumerate_devices_without_opening()
        self.assertIsNone(controller.devices[1].stable_id)
        self.addCleanup(lambda: asyncio.run(controller.disconnect_all()))
        return controller, handle

    def test_name_only_refresh_identifies_the_opened_device_and_restores_only_its_cache(self):
        controller, handle = self._sessions('NEW')
        selected = controller.devices[1]
        identity = 'photometrics:serial:NEW'
        session = asyncio.run(controller.connect(selected))
        self.assertEqual(session.phase, 'Standby')
        self.assertEqual(session.identity, identity)
        self.assertEqual(session.device.serial, 'NEW')
        self.assertEqual(controller.devices[1].stable_id, identity)
        self.assertFalse(session.device.identity_hint)
        self.assertEqual(self.camera.enumerate_devices_without_opening()[1].stable_id, identity)
        self.assertTrue(self.camera.enumerate_devices_without_opening()[1].identity_hint)
        self.assertEqual(handle.gain_writes, [])
        self.sdk.select_camera.assert_called_once_with('PVC-1')
        asyncio.run(controller.controls.set_gain(session, 3))
        asyncio.run(controller.disconnect(session))
        self.assertEqual(controller._cache[identity].config.status.gain_index, 3)
        self.camera._identity_cache.pop('PVC-1')
        controller.devices = self.camera.enumerate_devices_without_opening()
        self.assertIsNone(controller.devices[1].stable_id)
        handle.gain_writes.clear()
        session = asyncio.run(controller.connect(controller.devices[1]))
        self.assertEqual(handle.gain_writes, [3])
        self.assertEqual(session.config.status.gain_value, 3)

    def test_duplicate_serial_discovered_on_open_never_restores_or_publishes(self):
        controller, handle = self._sessions('TARGET')
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming') as start:
            with self.assertRaisesRegex(CameraError, 'Ambiguous'):
                asyncio.run(controller.connect(controller.devices[1]))
        start.assert_not_called()
        self.assertFalse(handle.is_open)
        self.assertFalse(controller.sessions)
        self.assertEqual(handle.gain_writes, [])
        self.assertIsNone(controller.devices[1].stable_id)
        self.assertIsNone(self.camera.enumerate_devices_without_opening()[1].stable_id)

    def test_failed_start_does_not_publish_a_discovered_serial(self):
        controller, handle = self._sessions('NEW')
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming', side_effect=CameraError('busy')):
            with self.assertRaisesRegex(CameraError, 'busy'):
                asyncio.run(controller.connect(controller.devices[1], start=True))
        self.assertFalse(handle.is_open)
        self.assertFalse(controller.sessions)
        self.assertIsNone(controller.devices[1].stable_id)
        self.assertIsNone(self.camera.enumerate_devices_without_opening()[1].stable_id)

    def test_gain_rejection_and_missing_readback_never_cache_requested_index(self):
        handle = PhotometricsHandle()
        self.sdk.select_camera.return_value = handle
        device = self.camera.enumerate_devices_without_opening()[0]
        self.camera.open_selected(device, gain=3)
        self.assertEqual(self.camera.get_status().gain_index, 3)
        for failure in ('reject', 'ignore', 'readback'):
            with self.subTest(failure=failure):
                handle.failure = failure
                with self.assertRaises(CameraError):
                    self.camera.set_gain(2)
                self.assertEqual(self.camera._gain_index, 3)
        with self.assertRaises(CameraError):
            read_camera_configuration(self.camera)

    def test_reconnect_restores_verified_gain_index_once(self):
        controller, handle = self._sessions('TARGET')
        session = asyncio.run(controller.connect(controller.devices[0]))
        asyncio.run(controller.controls.set_gain(session, 3))
        self.assertEqual(session.config.status.gain_value, 3)
        handle.gain_writes.clear()
        with patch.dict(_camera_base._BACKEND_REGISTRY,
                        {'photometrics': pvcam.PhotometricsCamera}, clear=True):
            asyncio.run(controller.reconnect(session))
        self.assertEqual(session.phase, 'Standby')
        self.assertEqual(handle.gain_writes, [3])
        self.assertEqual(session.config.status.gain_value, 3)
        self.assertEqual(session.config.readout['gain_index'], 3)

    def test_manual_reconnect_by_name_still_requires_original_serial(self):
        controller, handle = self._sessions('TARGET')
        session = asyncio.run(controller.connect(controller.devices[0]))
        self.camera._identity_cache.clear()
        handle.serial_no = 'OTHER'
        handle.gain_writes.clear()
        with patch.dict(_camera_base._BACKEND_REGISTRY,
                        {'photometrics': pvcam.PhotometricsCamera}, clear=True):
            with self.assertRaisesRegex(CameraError, 'identity'):
                asyncio.run(controller.reconnect(session))
        self.assertEqual(session.identity, 'photometrics:serial:TARGET')
        self.assertFalse(handle.is_open)
        self.assertIsNone(session.manager)
        self.assertEqual(handle.gain_writes, [])


class PhotometricsHandle:
    serial_no = 'TARGET'
    sensor_size = (64, 48)
    rois = [SimpleNamespace(shape=(64, 48), s1=0, p1=0)]
    exp_time = 5
    bit_depth_host = 16
    readout_port = 0
    speed = 1
    speed_name = 'Fast'
    gain_name = 'Gain3'
    pix_time = 10
    port_speed_gain_table = {}
    failure = None

    def __init__(self):
        self.gain_writes = []

    def open(self):
        self.is_open = True
        self._gain = 1

    def close(self):
        self.is_open = False

    def reset_rois(self):
        pass

    def set_roi(self, *args):
        pass

    @property
    def gain(self):
        if self.failure == 'readback':
            raise ValueError('Gain readback unavailable')
        return self._gain

    @gain.setter
    def gain(self, value):
        self.gain_writes.append(value)
        if self.failure == 'reject':
            raise ValueError('Write rejected')
        if self.failure != 'ignore':
            self._gain = value


if __name__ == '__main__':
    unittest.main()
