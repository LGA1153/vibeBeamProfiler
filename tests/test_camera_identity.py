"""Device selection must be checked before any acquisition settings are written."""

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from beam_profiler import _camera_base
from beam_profiler import camera_hikvision as mvs, camera_photometrics as pvcam
from beam_profiler._camera_base import (
    CameraError, CameraProbeCloseError, CameraStopError, enumerate_all_devices_with_errors,
)
from beam_profiler.camera_session import get_camera_session, read_camera_configuration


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

    def test_connected_identity_does_not_follow_subsequent_scans(self):
        self.camera.open_selected(self.selected, exposure_us=10000, gain=0)
        self.camera._set_exposure_gain.assert_called_once()
        self.scan.return_value = [usb_descriptor(b'B')]
        self.assertEqual(self.camera.get_device_info().stable_id, 'hikvision:serial:A')
        self.assertEqual(self.scan.call_count, 2)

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
        self.assertEqual(self.camera.get_network_info()['mac'], selected.mac)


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
                session = get_camera_session({'mgr': None, '_recovery_generation': 1})
                session.retain_failed_stop(probe, failure.exception)
                opener = Mock()
                with self.assertRaises(CameraStopError):
                    asyncio.run(session.open_for_reconnect(1, opener, None, None))
                opener.assert_not_called()
                self.assertIs(session.retained_manager, probe)
                session.close_camera(None)
                self.assertEqual(handle.close.call_count, 3)
                self.assertFalse(probe.is_open)
                self.assertIsNone(probe._cam)
                self.assertIsNone(session.retained_manager)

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

    def _build_name_only_page(self, serial):
        from nicegui.client import Client
        from nicegui.page import page
        from live_profiler_web import build_app

        handle = PhotometricsHandle()
        handle.serial_no = serial
        self.sdk.select_camera.return_value = handle
        devices = self.camera.enumerate_devices_without_opening()
        self.assertIsNone(devices[1].stable_id)
        state = dict(mgr=None, demo=False, _devices=devices, camera_index=-1)
        client = Client(page('/pvcam-selection'), request=None)
        self.addCleanup(client.delete)
        with client:
            build_app(shared=state)
        self.addCleanup(state['_camera_session'].analysis.stop)
        self.addCleanup(lambda: state['mgr'].close() if state['mgr'] else None)
        return state, client, handle

    def test_name_only_refresh_identifies_the_opened_device_and_restores_only_its_cache(self):
        from nicegui import ui
        from live_profiler_web import _device_label

        state, client, handle = self._build_name_only_page('NEW')
        selected = state['_devices'][1]
        identity = 'photometrics:serial:NEW'
        state['_camera_snapshots_by_stable_id'][identity] = {'stable_id': identity, 'gain': 3}
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming'):
            asyncio.run(state['_reconnect'](selected))
        self.assertEqual(state['connection_state'], 'connected')
        self.assertEqual(state['_current_device_id'], identity)
        self.assertEqual(state['_current_device_info'].serial, 'NEW')
        self.assertEqual(state['_devices'][1].stable_id, identity)
        self.assertEqual(self.camera.enumerate_devices_without_opening()[1].stable_id, identity)
        self.assertEqual(handle.gain_writes, [3])
        self.sdk.select_camera.assert_called_once_with('PVC-1')
        self.assertIn(_device_label(state['_devices'][1]),
                      [item.value for item in client.elements.values() if isinstance(item, ui.select)])

    def test_duplicate_serial_discovered_on_open_never_restores_or_publishes(self):
        state, _, handle = self._build_name_only_page('TARGET')
        identity = 'photometrics:serial:TARGET'
        state['_camera_snapshots_by_stable_id'][identity] = {'stable_id': identity, 'gain': 3}
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming') as start:
            asyncio.run(state['_reconnect'](state['_devices'][1]))
        start.assert_not_called()
        self.assertFalse(handle.is_open)
        self.assertIsNone(state['mgr'])
        self.assertEqual(handle.gain_writes, [])
        self.assertIsNone(state['_devices'][1].stable_id)
        self.assertIsNone(self.camera.enumerate_devices_without_opening()[1].stable_id)

    def test_failed_start_does_not_publish_a_discovered_serial(self):
        state, _, handle = self._build_name_only_page('NEW')
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming', side_effect=CameraError('busy')):
            asyncio.run(state['_reconnect'](state['_devices'][1]))
        self.assertFalse(handle.is_open)
        self.assertIsNone(state['mgr'])
        self.assertIsNone(state['_devices'][1].stable_id)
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

    def test_reconnect_restores_verified_gain_index_once_and_updates_control(self):
        from nicegui import ui
        from nicegui.client import Client
        from nicegui.page import page
        from live_profiler_web import build_app

        handle = PhotometricsHandle()
        self.sdk.select_camera.return_value = handle
        device = self.camera.enumerate_devices_without_opening()[0]
        self.camera.open_selected(device, gain=3)
        handle.gain_writes.clear()
        state = dict(mgr=self.camera, demo=False, _devices=[device], connection_state='connected')
        session = get_camera_session(state)
        session.apply_connection(device, read_camera_configuration(self.camera), None, {})
        self.addCleanup(session.analysis.stop)
        client = Client(page('/pvcam-gain'), request=None)
        self.addCleanup(client.delete)
        with client:
            build_app(shared=state)
        self.assertEqual(state['gain_db'], 3)
        gain = next(control for control in client.elements.values()
                    if isinstance(control, ui.number) and control.label == 'Gain Index')
        self.assertEqual(gain.value, 3)
        with patch.object(pvcam.PhotometricsCamera, 'start_streaming'):
            asyncio.run(state['_reconnect'](device))
        self.assertEqual(state['connection_state'], 'connected')
        self.addCleanup(state['mgr'].close)
        self.assertEqual(handle.gain_writes, [3])
        snapshot = state['_camera_snapshots_by_stable_id'][device.stable_id]
        self.assertEqual(snapshot['gain'], 3)
        self.assertEqual(snapshot['readout_config']['gain_index'], 3)
        self.assertEqual(gain.value, 3)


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
