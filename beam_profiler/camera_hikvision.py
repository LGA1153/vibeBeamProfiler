"""HikvisionCamera — wraps Hikvision MVS SDK for laser beam profiling.

Provides:
  - Device enumeration with full info (model, serial, IP, firmware, sensor)
  - Complete parameter read/write (float, int, enum, bool, string, command)
  - Pixel format enumeration and selection
  - ROI management with sensor limits
  - Network status (GigE)
  - Dark frame capture
  - Thread-safe frame streaming → numpy float32 arrays
"""

import ctypes
import logging
import math
import os
import platform
import sys
import threading
import time
from ctypes import (
    byref,
    c_bool,
    c_ubyte,
    memset,
    sizeof,
)
from ipaddress import IPv4Address
from xml.etree import ElementTree

import numpy as np

from ._camera_base import (DeviceInfo, CameraStatus,
                           CameraError, CameraIdentityError, CameraNotAvailable, CameraStopError,
                           register_backend)
from ._genicam_binning import GenICamCamera, integer_factors
from ._mvs_grab import GrabSettings
from .utils import (
    PIXEL_TYPE_MONO8_SIGNED,
    SIGNED_MONO_ERROR,
    buffer_to_numpy,
    is_hb_format,
    is_mono_format,
    is_hb_mono,
    max_for_pixel_format,
    max_value_for_bit_depth,
)

# ---------------------------------------------------------------------------
# SDK import
# ---------------------------------------------------------------------------
_current_system = platform.system()
if _current_system == 'Windows':
    _mvs_env = os.getenv('MVCAM_COMMON_RUNENV')
    if _mvs_env:
        _mvs_path = os.path.join(_mvs_env, 'Samples', 'Python', 'MvImport')
        if _mvs_path not in sys.path:
            sys.path.append(_mvs_path)
else:
    _mvs_path = os.path.join(os.path.dirname(__file__), '..', 'mvs_ref', 'Python', 'MvImport')
    if _mvs_path not in sys.path:
        sys.path.append(_mvs_path)

try:
    from MvCameraControl_class import MvCamera
    from CameraParams_header import (
        MV_ACCESS_Exclusive,
        MV_ACCESS_Control,
        MV_CC_DEVICE_INFO,
        MV_CC_DEVICE_INFO_LIST,
        MVCC_FLOATVALUE,
        MVCC_INTVALUE_EX,
        MVCC_ENUMVALUE,
        MVCC_STRINGVALUE,
        MV_FRAME_OUT,
        MV_CC_HB_DECODE_PARAM,
        MV_CC_PIXEL_CONVERT_PARAM_EX,
        MV_TRIGGER_MODE_OFF, MV_TRIGGER_MODE_ON,
        MV_TRIGGER_SOURCE_SOFTWARE,
        MV_EXPOSURE_AUTO_MODE_OFF,
        MV_GAIN_MODE_OFF,
        MV_ACQ_MODE_CONTINUOUS,
    )
    from PixelType_header import (
        PixelType_Gvsp_Mono8,
    )
    _MVS_AVAILABLE = True
except ImportError:
    _MVS_AVAILABLE = False
except OSError as exc:
    # MvImport loads MvCameraControl.dll during import, even before discovery.
    _MVS_AVAILABLE = False
    logging.getLogger(__name__).warning('MVS unavailable. Check the runtime DLLs and PATH. %s', exc)

# Device type constants
MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000004
MV_GENTL_GIGE_DEVICE = 0x00000040
MV_GENTL_CAMERALINK_DEVICE = 0x00000080
MV_GENTL_CXP_DEVICE = 0x00000100
MV_GENTL_XOF_DEVICE = 0x00000200
MV_E_NODATA = 0x80000007
MV_E_NOENOUGH_BUF = 0x8000000A
_MAX_GENICAM_XML_BYTES = 32 * 1024 * 1024
_READABLE_NODE_ACCESS = (3, 4)  # MV_XML_AccessMode: AM_RO, AM_RW

_TRANSPORT_NAMES = {
    MV_GIGE_DEVICE: "GigE",
    MV_USB_DEVICE: "USB3",
    MV_GENTL_GIGE_DEVICE: "GigE (GenTL)",
    MV_GENTL_CAMERALINK_DEVICE: "CameraLink",
    MV_GENTL_CXP_DEVICE: "CoaXPress",
    MV_GENTL_XOF_DEVICE: "XoF",
}


def _enumerate_mvs_descriptors() -> list:
    """Own descriptor copies because MVS can recycle the list on the next scan."""
    device_list = MV_CC_DEVICE_INFO_LIST()
    layers = (MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_CAMERALINK_DEVICE
              | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE)
    ret = MvCamera.MV_CC_EnumDevices(layers, device_list)
    if ret != 0:
        raise CameraError(f"EnumDevices failed: 0x{ret:08X}")
    return [MV_CC_DEVICE_INFO.from_buffer_copy(device_list.pDeviceInfo[i].contents)
            for i in range(device_list.nDeviceNum)]


def _mvs_device_info(index: int, info) -> DeviceInfo:
    """Decode the exact descriptor used for handle creation."""
    layer = info.nTLayerType
    entry = DeviceInfo(
        index=index, backend="hikvision", transport=layer,
        transport_name=_TRANSPORT_NAMES.get(layer, f"Unknown(0x{layer:08X})"),
        model="", serial="", user_id="", manufacturer="", firmware_version="",
        device_version="", ip="N/A", subnet_mask="N/A", gateway="N/A", mac="N/A",
    )
    if layer in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
        details = info.SpecialInfo.stGigEInfo
        entry.ip = str(IPv4Address(details.nCurrentIp))
        entry.subnet_mask = str(IPv4Address(details.nCurrentSubNetMask))
        # MVS 4.7 spells this nDefultGateWay and stores MAC on the parent.
        gateway = (details.nDefultGateWay if hasattr(details, "nDefultGateWay")
                   else details.nDefaultGateWay)
        entry.gateway = str(IPv4Address(gateway))
        mac = (((info.nMacAddrHigh & 0xFFFF) << 32) | info.nMacAddrLow
               if hasattr(info, "nMacAddrHigh") else details.nMACAddress)
        entry.mac = mac.to_bytes(6, "big").hex(":").upper()
    elif layer == MV_USB_DEVICE:
        details = info.SpecialInfo.stUsb3VInfo
    elif layer == MV_GENTL_CAMERALINK_DEVICE:
        details = info.SpecialInfo.stCMLInfo
    elif layer == MV_GENTL_CXP_DEVICE:
        details = info.SpecialInfo.stCXPInfo
    elif layer == MV_GENTL_XOF_DEVICE:
        details = info.SpecialInfo.stXoFInfo
    else:
        return entry
    entry.model = _decode_str(details.chModelName)
    entry.serial = _decode_str(details.chSerialNumber, serial=True)
    entry.user_id = _decode_str(details.chUserDefinedName)
    # Frame-grabber descriptors in MVS 4.7 use chVendorName.
    entry.manufacturer = _decode_str(details.chManufacturerName
                                     if hasattr(details, "chManufacturerName")
                                     else details.chVendorName)
    entry.firmware_version = entry.device_version = _decode_str(details.chDeviceVersion)
    return entry


class HikvisionCamera(GenICamCamera):
    """Manages a single Hikvision camera for beam profiling."""

    controls = GenICamCamera.controls | {'binning'}
    _grab_settings: GrabSettings | None = None

    def __init__(self):
        if not _MVS_AVAILABLE:
            raise CameraNotAvailable(
                "MVS SDK not found. Install Hikvision MVS and set MVCAM_COMMON_RUNENV."
            )
        super().__init__()
        self._cam: MvCamera | None = None
        self._device_info = None
        self._device_index: int = -1
        self._exposure_us: float = 5000.0
        self._gain_db: float = 0.0
        self._gain_unit = ""

    # ==================================================================
    # SDK lifecycle (static)
    # ==================================================================

    @staticmethod
    def init_sdk():
        if _MVS_AVAILABLE:
            ret = MvCamera.MV_CC_Initialize()
            if ret != 0:
                raise CameraError(f"MV_CC_Initialize failed: 0x{ret & 0xFFFFFFFF:08X}")

    @staticmethod
    def finalize_sdk():
        if _MVS_AVAILABLE:
            ret = MvCamera.MV_CC_Finalize()
            if ret != 0:
                raise CameraError(f"MV_CC_Finalize failed: 0x{ret & 0xFFFFFFFF:08X}")

    @staticmethod
    def get_sdk_version() -> str:
        """Return SDK version string."""
        if not _MVS_AVAILABLE:
            return "N/A"
        ver = MvCamera.MV_CC_GetSDKVersion()
        return f"{(ver>>24)&0xFF}.{(ver>>16)&0xFF}.{(ver>>8)&0xFF}.{ver&0xFF}"

    @staticmethod
    def is_sdk_available() -> bool:
        return _MVS_AVAILABLE

    # ==================================================================
    # Device enumeration
    # ==================================================================

    @staticmethod
    def enumerate_devices() -> list[DeviceInfo]:
        """Enumerate all connected Hikvision cameras with full info."""
        if not _MVS_AVAILABLE:
            return []

        return [_mvs_device_info(index, info)
                for index, info in enumerate(_enumerate_mvs_descriptors())]

    # ==================================================================
    # Open / close
    # ==================================================================

    def open_selected(self, device: DeviceInfo, *, exposure_us: float | None = None,
                      gain: float | None = None):
        self._open(device.index, exposure_us, gain, device)

    def open(self, device_index: int = 0,
             exposure_us: float | None = None, gain: float | None = None):
        """Legacy index-only open. Use open_selected for an enumerated device."""
        self._open(device_index, exposure_us, gain, None)

    def _open(self, device_index: int, exposure_us: float | None,
              gain: float | None, selected: DeviceInfo | None):
        if self._opened:
            if selected is not None:
                raise CameraError("Close the current camera before opening another.")
            return
        if self._cam is not None:
            raise CameraError("Previous camera handle has not been released")

        descriptors = _enumerate_mvs_descriptors()
        if not 0 <= device_index < len(descriptors):
            raise CameraError(f"Camera index {device_index} unavailable. Refresh devices.")
        if selected is not None:
            devices = [_mvs_device_info(i, info) for i, info in enumerate(descriptors)]
            candidate = devices[device_index]
            selected.verify_identity("hikvision", candidate.serial, candidate.mac)
            if selected.stable_id:
                if sum(d.matches_identity(selected.stable_id) for d in devices) != 1:
                    raise CameraIdentityError("Ambiguous camera identity. Refresh devices.")
            elif candidate.model != selected.model or candidate.stable_id:
                raise CameraError("Camera selection changed. Refresh devices.")
        self._device_info = descriptors[device_index]
        self._device_index = device_index

        handle = MvCamera()
        ret = handle.MV_CC_CreateHandle(self._device_info)
        if ret != 0:
            raise CameraNotAvailable(f"CreateHandle failed: 0x{ret:08X}")
        self._cam = handle
        try:
            # Own cleanup from CreateHandle onward, even if OpenDevice raises.
            for access_mode in (MV_ACCESS_Exclusive, MV_ACCESS_Control):
                ret = self._cam.MV_CC_OpenDevice(access_mode, 0)
                if ret == 0:
                    break
            else:
                raise CameraNotAvailable(
                    f"OpenDevice failed: 0x{ret:08X}. "
                    f"Device may be in use by another application."
                )
            self._opened = True

            # Confirm the actual handle before even writing trigger/packet settings.
            if selected is not None and selected.stable_id:
                serial = self.get_string_param("DeviceSerialNumber")
                if serial and selected.stable_id.startswith("hikvision:serial:"):
                    selected.verify_identity("hikvision", serial)
                else:
                    opened = MV_CC_DEVICE_INFO()
                    ret = self._cam.MV_CC_GetDeviceInfo(opened)
                    if ret != 0:
                        raise CameraIdentityError(f"Cannot verify camera identity: 0x{ret:08X}")
                    actual = _mvs_device_info(device_index, opened)
                    selected.verify_identity("hikvision", actual.serial, actual.mac)
                    # Restoring a MAC may expose a serial in the fresh scan.
                    # Verify it on the handle before the first feature write.
                    if candidate.stable_id != selected.stable_id:
                        candidate.verify_identity("hikvision", actual.serial, actual.mac)
                    if serial and actual.stable_id != actual.mac_id:
                        actual.verify_identity("hikvision", serial)
                    self._device_info = opened

            # Resolve both values before writing anything. A failed read must
            # not turn a standby connection into a write of default settings.
            self._exposure_us = (exposure_us if exposure_us is not None
                                 else self._required_float("ExposureTime"))
            self._gain_db = gain if gain is not None else self._required_float("Gain")
            if self._device_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
                pkt = self._cam.MV_CC_GetOptimalPacketSize()
                if pkt > 0:
                    self._cam.MV_CC_SetIntValue("GevSCPSPacketSize", pkt)
            ret = self._cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
            mode = self._read_control_mode("TriggerMode")
            if mode is not None and mode["value"] != MV_TRIGGER_MODE_OFF:
                raise CameraError(f"Cannot disable TriggerMode, read back {mode['value']} "
                                  f"(MVS 0x{ret & 0xFFFFFFFF:08X})")
            if mode is None and ret != 0:
                # Some free-running devices have no writable trigger node.
                logging.getLogger(__name__).warning(
                    'Cannot verify TriggerMode after MVS error 0x%08X', ret & 0xFFFFFFFF)

            self._set_exposure_gain()
            self._gain_unit = self._read_gain_unit()
            self._reset_frame_source()
        except Exception:
            self.close()
            raise

    def close(self):
        if self._streaming or self._thread is not None or self._stop_error:
            self.stop_streaming()
        if self._cam is not None:
            if self._opened:
                ret = self._cam.MV_CC_CloseDevice()
                if ret != 0:
                    raise CameraError(f"CloseDevice failed: 0x{ret:08X}")
                self._opened = False
                self._gain_unit = ""
            # A failed destroy can be retried without closing a second time.
            ret = self._cam.MV_CC_DestroyHandle()
            if ret != 0:
                raise CameraError(f"DestroyHandle failed: 0x{ret:08X}")
            self._cam = None
        self._opened = False
        self._device_index = -1

    def _check_missing_node(self, name: str) -> None:
        """Distinguish an optional feature from a failed read of a readable node."""
        query = getattr(self._cam, 'MV_XML_GetNodeAccessMode', None)
        access = ctypes.c_int()
        if query and query(name, access) == 0 and access.value in _READABLE_NODE_ACCESS:
            raise CameraError(f"Cannot read {name} before acquisition")

    def _read_control_mode(self, name: str) -> dict | None:
        mode = self.get_enum_param(name)
        if mode is None:
            self._check_missing_node(name)
        return mode

    def _disable_auto_feature(self, name: str, off_value: int):
        """Disable an available SDK auto mode before writing its parameter."""

        if not self._cam:
            raise CameraError(f"{name} cannot be changed without a camera")
        current = self._read_control_mode(name)
        if current is None:
            return
        if current["value"] == off_value:
            return
        ret = self._cam.MV_CC_SetEnumValue(name, off_value)
        if ret != 0:
            raise CameraError(f"Set {name}=Off failed: 0x{ret:08X}")
        actual = (self.get_enum_param(name) or {}).get("value")
        if actual != off_value:
            raise CameraError(f"Cannot verify {name}=Off, read back {actual}")

    def _set_exposure_gain(self):
        if not self._cam:
            raise CameraError("camera handle is unavailable")
        self._disable_auto_feature(
            "ExposureAuto",
            MV_EXPOSURE_AUTO_MODE_OFF,
        )
        self._disable_auto_feature("GainAuto", MV_GAIN_MODE_OFF)
        time.sleep(0.05)
        ret = self._cam.MV_CC_SetFloatValue(
            "ExposureTime",
            float(self._exposure_us),
        )
        if ret != 0:
            raise CameraError(f"Set ExposureTime failed: 0x{ret:08X}")
        ret = self._cam.MV_CC_SetFloatValue("Gain", float(self._gain_db))
        if ret != 0:
            raise CameraError(f"Set Gain failed: 0x{ret:08X}")
        self._exposure_us = self._required_float("ExposureTime")
        self._gain_db = self._required_float("Gain")

    # ==================================================================
    # Streaming
    # ==================================================================

    def _restore_grab_settings(self):
        if self._grab_settings is None:
            return
        try:
            self._grab_settings.restore(self)
        except Exception as exc:
            self._stop_error = f'MVS settings restore failed: {exc}'
            self._record_acquisition_error(self._stop_error)
            raise CameraStopError(self._stop_error) from exc
        self._grab_settings = None
        self._stop_error = None

    def _start_grabbing(self, *, continuous: bool):
        """Use the same unmodified sensor data for streaming and single trials."""
        self._check_start_allowed()
        # Reserve the restore state before touching any camera feature. A
        # one-shot trial has no worker and does not set the streaming flag.
        with self._lock:
            if self._grab_settings is not None or self._streaming or self._thread is not None:
                raise CameraError('MVS acquisition is already active')
            self._grab_settings = GrabSettings()
            self._driver_stopped = True
        try:
            self._grab_settings.prepare(self, MV_ACQ_MODE_CONTINUOUS if continuous else None)
            # A native exception may leave a running grab. Only a returned
            # failure code confirms that the driver rejected the start.
            self._driver_stopped = False
            ret = self._cam.MV_CC_StartGrabbing()
            if ret != 0:
                self._driver_stopped = True
                raise CameraError(f'StartGrabbing failed: 0x{ret:08X}')
        except Exception as exc:
            self._record_acquisition_error(exc)
            if not self._driver_stopped:
                self._stop_grabbing()
            self._restore_grab_settings()
            raise

    def start_streaming(self):
        self._check_start_allowed()
        if not self._opened or self._streaming:
            return
        worker = threading.Thread(target=self._grab_loop, daemon=True)
        self._exit = False
        self._start_grabbing(continuous=True)
        self._streaming = True
        self._mark_stream_started()
        self._thread = worker
        try:
            worker.start()
        except Exception as exc:
            self._record_acquisition_error(exc)
            self.stop_streaming()
            raise

    def _stop_grabbing(self):
        try:
            ret = self._cam.MV_CC_StopGrabbing()
            if ret != 0:
                raise CameraStopError(f'StopGrabbing returned 0x{ret:08X}')
        except Exception as exc:
            self._stop_error = f'MVS stop failed: {exc}'
            self._record_acquisition_error(self._stop_error)
            raise CameraStopError(self._stop_error) from exc
        self._driver_stopped = True
        self._stop_error = None

    def stop_streaming(self):
        if not self._streaming and self._thread is None and not self._stop_error:
            return
        self._exit = True
        try:
            if not self._driver_stopped:
                self._stop_grabbing()
        finally:
            # Retry only the unfinished step if a driver call or join fails.
            self._join_acquisition_thread()
        self._restore_grab_settings()

    # ==================================================================
    # Device status
    # ==================================================================

    def get_pixel_pitch_um(self):
        # SFNC PixelSize is bits per pixel. Only these two nodes report pitch.
        return self.get_float_param("SensorPixelWidth"), self.get_float_param("SensorPixelHeight")

    @staticmethod
    def _enum_factor(name: str, symbolic: str, value: int) -> int:
        suffix = symbolic.removeprefix(name)
        return int(suffix) if suffix.isdecimal() else value

    def _binning_axis(self, name):
        access = ctypes.c_int()
        query = getattr(self._cam, 'MV_XML_GetNodeAccessMode', None)
        if query and (query(name, access) != 0 or access.value != 4):  # AM_RW
            return {}, None
        node = self.get_enum_param(name)
        if node is not None:
            values = {}
            for code in node['supported']:
                factor = self._enum_factor(name, self._get_enum_symbolic(name, code), code)
                if factor > 0:
                    values[factor] = code
            return values, self.set_enum_param
        limits = self.get_int_param_range(name)
        if not limits:
            return {}, None
        return integer_factors(limits['min'], limits['max'], limits['inc']), self.set_int_param

    def _sampling_factor(self, name: str) -> int:
        """MVS exposes binning and decimation as enum or integer nodes."""
        node = self.get_enum_param(name)
        if node is None:
            value = self.get_int_param(name)
            if value is None:
                self._check_missing_node(name)
                return 1
        else:
            value = self._enum_factor(name, node["symbolic"], node["value"])
        if value < 1:
            raise CameraError(f"Invalid {name} readback: {value}")
        return value

    def _axis_reversed(self, name: str) -> bool:
        value = self.get_bool_param(name)
        if value is None:
            self._check_missing_node(name)
            return False
        return value

    def get_status(self) -> CameraStatus:
        """Allow standalone users to inspect all modes, including external trigger."""
        return self._read_status(profiling=False)

    def get_profiler_status(self) -> CameraStatus:
        """Verify the manual, free-running modes required by the profiler."""
        return self._read_status(profiling=True)

    def _read_status(self, *, profiling: bool) -> CameraStatus:
        s = CameraStatus()
        if not self._cam or not self._opened:
            return s

        if profiling:
            # Check modes before accepting exposure and gain.
            def manual_mode(name: str, off: int) -> dict | None:
                node = self._read_control_mode(name)
                if node and node['value'] != off:
                    value = node.get('symbolic') or node['value']
                    raise CameraError(f'Live profiling requires {name}=Off, read back {value}')
                return node

            tm = manual_mode('TriggerMode', MV_TRIGGER_MODE_OFF)
            manual_mode('ExposureAuto', MV_EXPOSURE_AUTO_MODE_OFF)
            manual_mode('GainAuto', MV_GAIN_MODE_OFF)
        else:
            tm = self.get_enum_param("TriggerMode")
        s.trigger_mode = tm["symbolic"] if tm else "Unknown"

        s.is_connected = self._opened
        s.is_streaming = self._streaming

        # Device identity
        s.device_model = self.get_string_param("DeviceModelName") or ""
        s.device_serial = self.get_string_param("DeviceSerialNumber") or ""
        s.device_user_id = self.get_string_param("DeviceUserID") or ""
        s.firmware_version = self.get_string_param("DeviceVersion") or ""

        # Sensor
        s.sensor_width, s.sensor_height = self.get_sensor_size()
        s.binning = self.get_binning()
        s.decimation = self.get_decimation()
        s.reverse = self._axis_reversed("ReverseX"), self._axis_reversed("ReverseY")

        # ROI
        roi = self.get_roi()
        s.width, s.height = roi["width"], roi["height"]
        s.offset_x, s.offset_y = roi["offset_x"], roi["offset_y"]

        # Pixel format
        pf = self.get_enum_param("PixelFormat")
        s.pixel_format_value = pf["value"] if pf else 0
        s.pixel_format = pf["symbolic"] if pf else "Unknown"
        if s.pixel_format_value == PIXEL_TYPE_MONO8_SIGNED:
            if profiling:
                raise CameraError(SIGNED_MONO_ERROR)
            s.bit_depth = 8  # Standalone status can still describe the device.
        else:
            s.bit_depth = max_for_pixel_format(s.pixel_format_value).bit_length() if pf else 0

        # Exposure / gain / frame rate
        s.exposure_us = self._exposure_us = self._required_float("ExposureTime")
        s.gain_db = self._gain_db = self._required_float("Gain")
        s.gain_unit = self._gain_unit
        s.frame_rate = self.get_float_param("ResultingFrameRate") or 0.0

        # Acquisition mode
        am = self.get_enum_param("AcquisitionMode")
        s.acquisition_mode = am["symbolic"] if am else "Unknown"

        # Trigger
        ts = self.get_enum_param("TriggerSource")
        s.trigger_source = ts["symbolic"] if ts else "Unknown"

        # Transport
        s.transport = _TRANSPORT_NAMES.get(
            self._device_info.nTLayerType, "Unknown"
        ) if self._device_info else "Unknown"

        # GigE
        if self._device_info and self._device_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            g = self._device_info.SpecialInfo.stGigEInfo
            nip = g.nCurrentIp
            s.ip = f"{(nip>>24)&0xFF}.{(nip>>16)&0xFF}.{(nip>>8)&0xFF}.{nip&0xFF}"
            s.packet_size = self.get_int_param("GevSCPSPacketSize") or 0

        # Temperature
        s.temperature_c = self.get_float_param("DeviceTemperature")

        # Multi-backend fields (MVS defaults)
        s.gain_name = "Gain"
        s.gain_index = 0
        s.readout_port = ""
        s.speed_name = ""
        s.pixel_time_ns = 0.0
        s.backend = "hikvision"

        return s

    def get_device_info(self) -> DeviceInfo | None:
        """Return the DeviceInfo for the currently connected camera."""
        if not self._opened or self._device_info is None:
            return None
        return _mvs_device_info(self._device_index, self._device_info)

    # ==================================================================
    # Parameter API — typed getters/setters via GenICam string keys
    # ==================================================================

    def get_float_param_range(self, name: str) -> dict | None:
        """Read a floating-point node and its current GenICam limits together."""
        if not self._cam:
            return None
        st = MVCC_FLOATVALUE()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetFloatValue(name, st) == 0:
            return {"value": float(st.fCurValue), "min": float(st.fMin), "max": float(st.fMax)}
        return None

    def get_float_param(self, name: str) -> float | None:
        node = self.get_float_param_range(name)
        return node["value"] if node else None

    def _float_with_limits(self, name: str, current: float, low: float, high: float) -> tuple[float, float, float]:
        """Keep usable bounds and include the last readback if the SDK omits a limit."""
        node = self.get_float_param_range(name)
        if node:
            floor = 0.0 if name == "ExposureTime" else -math.inf
            if floor < node["value"] < math.inf:
                current = node["value"]
            if floor < node["min"] <= current:
                low = node["min"]
            if current <= node["max"] < math.inf:
                high = node["max"]
        return current, min(low, current), max(high, current)

    def _required_float(self, name: str) -> float:
        value = self.get_float_param(name)
        if value is None or not math.isfinite(value) or (name == 'ExposureTime' and value <= 0):
            raise CameraError(f"Cannot read back {name}")
        return value

    def set_float_param(self, name: str, value: float) -> bool:
        if not self._cam:
            return False
        return self._cam.MV_CC_SetFloatValue(name, float(value)) == 0

    def get_int_param(self, name: str) -> int | None:
        if not self._cam:
            return None
        st = MVCC_INTVALUE_EX()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetIntValueEx(name, st) == 0:
            return int(st.nCurValue)
        return None

    def set_int_param(self, name: str, value: int) -> bool:
        if not self._cam:
            return False
        return self._cam.MV_CC_SetIntValueEx(name, value) == 0

    def get_int_param_range(self, name: str) -> dict | None:
        """Return {cur, min, max, inc} for an integer parameter."""
        if not self._cam:
            return None
        st = MVCC_INTVALUE_EX()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetIntValueEx(name, st) == 0:
            return {
                "value": int(st.nCurValue),
                "min": int(st.nMin),
                "max": int(st.nMax),
                "inc": int(st.nInc),
            }
        return None

    def get_enum_param(self, name: str) -> dict | None:
        """Return {value, symbolic, supported} for an enum parameter."""
        if not self._cam:
            return None
        st = MVCC_ENUMVALUE()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetEnumValue(name, st) == 0:
            return {
                "value": int(st.nCurValue),
                "symbolic": self._get_enum_symbolic(name, int(st.nCurValue)),
                "supported": list(st.nSupportValue[:st.nSupportedNum]),
            }
        return None

    def set_enum_param(self, name: str, value: int) -> bool:
        if not self._cam:
            return False
        return self._cam.MV_CC_SetEnumValue(name, value) == 0

    def set_enum_param_by_string(self, name: str, symbolic: str) -> bool:
        """Set an enum parameter by its symbolic string name."""
        if not self._cam:
            return False
        return self._cam.MV_CC_SetEnumValueByString(name, symbolic) == 0

    def get_bool_param(self, name: str) -> bool | None:
        if not self._cam:
            return None
        st = c_bool(False)
        if self._cam.MV_CC_GetBoolValue(name, st) == 0:
            return bool(st.value)
        return None

    def set_bool_param(self, name: str, value: bool) -> bool:
        if not self._cam:
            return False
        return self._cam.MV_CC_SetBoolValue(name, c_bool(value)) == 0

    def get_string_param(self, name: str) -> str | None:
        if not self._cam:
            return None
        st = MVCC_STRINGVALUE()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetStringValue(name, st) == 0:
            return _decode_str(st.chCurValue, serial=name == 'DeviceSerialNumber')
        return None

    def set_string_param(self, name: str, value: str) -> bool:
        if not self._cam:
            return False
        return self._cam.MV_CC_SetStringValue(name, value) == 0

    def execute_command(self, name: str) -> bool:
        """Execute a command parameter (e.g. 'TriggerSoftware')."""
        if not self._cam:
            return False
        return self._cam.MV_CC_SetCommandValue(name) == 0

    def _get_enum_symbolic(self, name: str, value: int) -> str:
        """Get the symbolic string for an enum value."""
        if not self._cam:
            return str(value)
        try:
            from CameraParams_header import MVCC_ENUMENTRY
            st = MVCC_ENUMENTRY()
            memset(byref(st), 0, sizeof(st))
            st.nValue = value
            if self._cam.MV_CC_GetEnumEntrySymbolic(name, st) == 0:
                return _decode_str(st.chSymbolic)
        except Exception:
            pass
        return str(value)

    # ==================================================================
    # Convenience parameter accessors
    # ==================================================================

    def set_exposure(self, exposure_us: float) -> float:
        if not self._cam or not self._opened:
            raise CameraError("cannot set exposure while camera is closed")
        self._disable_auto_feature(
            "ExposureAuto",
            MV_EXPOSURE_AUTO_MODE_OFF,
        )
        ret = self._cam.MV_CC_SetFloatValue(
            "ExposureTime",
            float(exposure_us),
        )
        if ret != 0:
            raise CameraError(f"Set ExposureTime failed: 0x{ret:08X}")
        self._exposure_us = self._required_float("ExposureTime")
        return self._exposure_us

    def set_gain(self, gain_db: float) -> float:
        if not self._cam or not self._opened:
            raise CameraError("cannot set gain while camera is closed")
        self._disable_auto_feature("GainAuto", MV_GAIN_MODE_OFF)
        ret = self._cam.MV_CC_SetFloatValue("Gain", float(gain_db))
        if ret != 0:
            raise CameraError(f"Set Gain failed: 0x{ret:08X}")
        self._gain_db = self._required_float("Gain")
        return self._gain_db

    def get_exposure(self) -> float | None:
        value = self.get_float_param("ExposureTime")
        if value is not None and 0 < value < math.inf:
            self._exposure_us = value
        return value

    def get_gain(self) -> float | None:
        value = self.get_float_param("Gain")
        if value is not None and math.isfinite(value):
            self._gain_db = value
        return value

    def set_frame_rate(self, fps: float) -> bool:
        return self.set_float_param("AcquisitionFrameRate", fps)

    def get_frame_rate(self) -> float | None:
        return self.get_float_param("ResultingFrameRate")

    # ==================================================================
    # Pixel format
    # ==================================================================

    def get_pixel_format(self) -> dict | None:
        """Return current pixel format {value, symbolic}."""
        return self.get_enum_param("PixelFormat")

    def set_pixel_format(self, value_or_name) -> bool:
        """Set pixel format by integer value or symbolic name."""
        # _get_enum_symbolic uses the numeric code when a label is unavailable.
        if isinstance(value_or_name, str) and not value_or_name.isdecimal():
            if value_or_name.replace('_', '').casefold() == 'mono8signed':
                raise CameraError(SIGNED_MONO_ERROR)
            return self.set_enum_param_by_string("PixelFormat", value_or_name)
        code = int(value_or_name)
        if code == PIXEL_TYPE_MONO8_SIGNED:
            raise CameraError(SIGNED_MONO_ERROR)
        return self.set_enum_param("PixelFormat", code)

    def get_supported_pixel_formats(self) -> list[dict]:
        """List all supported pixel formats with symbolic names."""
        pf = self.get_enum_param("PixelFormat")
        if not pf:
            return []
        result = []
        for v in pf["supported"]:
            if v == PIXEL_TYPE_MONO8_SIGNED:
                continue
            sym = self._get_enum_symbolic("PixelFormat", v)
            result.append({"value": v, "symbolic": sym})
        return result

    def get_bit_depth(self) -> int:
        """Return current native bit depth derived from PixelFormat."""
        pf = self.get_pixel_format()
        if pf is None:
            raise CameraError("Cannot read back PixelFormat")
        if pf["value"] == PIXEL_TYPE_MONO8_SIGNED:
            raise CameraError(SIGNED_MONO_ERROR)
        return max_for_pixel_format(pf["value"]).bit_length()

    def _read_gain_unit(self) -> str:
        """Read optional metadata once per open. MVCC_FLOATVALUE has no unit."""
        try:
            read_xml = self._cam.MV_XML_GetGenICamXML
            size = ctypes.c_uint()
            # MVS 4.7 reports an insufficient buffer on a successful size query.
            ret = read_xml(None, 0, size) & 0xFFFFFFFF
            if ret not in (0, MV_E_NOENOUGH_BUF) or not 0 < size.value <= _MAX_GENICAM_XML_BYTES:
                return ""
            data = (c_ubyte * size.value)()
            if read_xml(data, len(data), size) != 0 or not 0 < size.value <= len(data):
                return ""
            root = ElementTree.fromstring(bytes(data)[:size.value].rstrip(b"\0"))
            # Selector EnumEntry nodes can also be named Gain.
            for node in root.iterfind(".//*[@Name='Gain']"):
                if node.tag.rsplit("}", 1)[-1] in ("Float", "FloatReg", "Converter", "SwissKnife"):
                    return (node.findtext("{*}Unit") or "").strip()
        except Exception:
            logging.getLogger(__name__).debug("MVS gain unit unavailable", exc_info=True)
        return ""

    def get_gain_info(self) -> dict:
        """Read current limits and value, reusing the connected camera's unit."""
        current, low, high = self._float_with_limits("Gain", self._gain_db, 0.0, 30.0)
        label = f"Gain ({self._gain_unit})" if self._gain_unit else "Gain"
        return {"value": current, "min": low, "max": high, "step": 0.1, "label": label, "unit": self._gain_unit}

    # ==================================================================
    # ROI
    # ==================================================================

    def get_roi(self) -> dict:
        """Return current ROI {width, height, offset_x, offset_y}."""
        roi = {}
        for field, name in (("width", "Width"), ("height", "Height"),
                            ("offset_x", "OffsetX"), ("offset_y", "OffsetY")):
            value = self.get_int_param(name)
            if value is None:
                raise CameraError(f"Cannot read back {name}")
            roi[field] = value
        return roi

    def set_roi(self, x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
        """Apply a sensor-plane ROI; return only confirmed hardware readback."""
        if self._streaming or self._thread is not None or self._stop_error:
            raise CameraError("Cannot change ROI before acquisition has stopped")
        if not self._cam:
            raise CameraError("Cannot change ROI while camera is closed")
        requested = (x, y, width, height)
        sensor_width, sensor_height = self.get_sensor_size()
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise CameraError("ROI offsets must be nonnegative and dimensions positive")
        if x + width > sensor_width or y + height > sensor_height:
            raise CameraError("ROI exceeds sensor bounds")

        def align(name: str, value: int) -> tuple[int, int]:
            limits = self.get_int_param_range(name)
            if limits is None:
                raise CameraError(f"Cannot read ROI limits for {name}")
            minimum = limits['min']
            if value < minimum:
                raise CameraError(f"{name} must be at least {minimum}")
            increment = max(1, limits['inc'])
            return minimum, minimum + (value - minimum) // increment * increment

        # A node's first valid value need not be a multiple of its increment.
        min_x, x = align('OffsetX', x)
        min_y, y = align('OffsetY', y)
        _, width = align('Width', width)
        _, height = align('Height', height)
        for name, value in (('OffsetX', min_x), ('OffsetY', min_y), ('Width', width),
                            ('Height', height), ('OffsetX', x), ('OffsetY', y)):
            if not self.set_int_param(name, value):
                raise CameraError(f"ROI write rejected: {name}={value}; "
                                  f"actual ROI={self.get_roi()}")
        roi = self.get_roi()
        actual = (roi['offset_x'], roi['offset_y'], roi['width'], roi['height'])
        aligned = (x, y, width, height)
        if actual != aligned:
            raise CameraError(f'ROI readback mismatch: requested {requested}, '
                              f'aligned {aligned}, got {actual}')
        self._roi_aligned = actual != requested
        return actual

    def get_sensor_size(self) -> tuple[int, int]:
        """Return the full image dimensions in the current ROI coordinates."""
        def extent(axis: str) -> int:
            # SensorWidth/Height can stay at native resolution under binning.
            # The Width/Height node ranges can also shrink at a nonzero offset.
            maximum = self.get_int_param(axis + "Max")
            if maximum is None:
                self._check_missing_node(axis + "Max")
                return self.get_int_param("Sensor" + axis) or 0
            if maximum <= 0:
                raise CameraError(f"Invalid {axis}Max readback: {maximum}")
            return maximum

        return extent("Width"), extent("Height")

    def reset_roi(self):
        """Reset ROI to full sensor."""
        sw, sh = self.get_sensor_size()
        if not sw or not sh:
            raise CameraError("Cannot reset ROI without sensor dimensions")
        actual = self.set_roi(0, 0, sw, sh)
        if actual != (0, 0, sw, sh):
            raise CameraError(f"Full sensor ROI readback mismatch: {actual}")
        return actual

    # ==================================================================
    # Trigger
    # ==================================================================

    def set_trigger_mode(self, enabled: bool, source: int | None = None):
        if not self._cam or not self._opened:
            raise CameraError("Cannot change trigger mode while camera is closed")
        self._check_start_allowed()
        mode = MV_TRIGGER_MODE_ON if enabled else MV_TRIGGER_MODE_OFF
        ret = self._cam.MV_CC_SetEnumValue("TriggerMode", mode)
        if ret != 0:
            raise CameraError(f"Set TriggerMode failed: 0x{ret & 0xFFFFFFFF:08X}")
        if enabled:
            if source is None:
                source = MV_TRIGGER_SOURCE_SOFTWARE
            ret = self._cam.MV_CC_SetEnumValue("TriggerSource", source)
            if ret != 0:
                raise CameraError(f"Set TriggerSource failed: 0x{ret & 0xFFFFFFFF:08X}")

    def software_trigger(self):
        if not self._cam or not self._opened:
            raise CameraError("Cannot trigger while camera is closed")
        self._check_start_allowed()
        ret = self._cam.MV_CC_SetCommandValue("TriggerSoftware")
        if ret != 0:
            raise CameraError(f"TriggerSoftware failed: 0x{ret & 0xFFFFFFFF:08X}")

    # ==================================================================
    # Network (GigE)
    # ==================================================================

    def get_network_info(self) -> dict:
        """Return GigE network info. Empty dict if not GigE."""
        if not self._cam or not self._device_info:
            return {}
        if self._device_info.nTLayerType not in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            return {}
        device = _mvs_device_info(self._device_index, self._device_info)
        return {
            "ip": device.ip, "subnet": device.subnet_mask,
            "gateway": device.gateway, "mac": device.mac,
            "packet_size": self.get_int_param("GevSCPSPacketSize"),
            "packet_size_optimal": self._cam.MV_CC_GetOptimalPacketSize() if self._cam else 0,
        }

    # ==================================================================
    # Auto-exposure
    # ==================================================================

    def _get_auto_exposure_max_value(self) -> float:
        return float(max_value_for_bit_depth(self.get_bit_depth()))

    @staticmethod
    def _check_frame_exposure(actual: float, expected: float | None) -> None:
        # MVS returns zero when the camera supplies no per-frame exposure.
        if expected is None or actual == 0:
            return
        if not np.isclose(actual, expected, rtol=0.01, atol=1.0):
            raise CameraError(
                'frame exposure does not match requested exposure: '
                f'frame={actual:.1f} us, requested={expected:.1f} us')

    def _grab_single_frame(
        self,
        timeout_ms: int,
        expected_exposure_us: float | None = None,
        *,
        cancel: threading.Event | None = None,
    ) -> np.ndarray:
        """Grab one frame while the continuous grab thread is stopped."""

        if not self._cam or not self._opened:
            raise CameraError("cannot capture while camera is closed")
        self._start_grabbing(continuous=False)
        operation_error: Exception | None = None
        converted_frame: np.ndarray | None = None
        free_ret = 0
        try:
            st_frame = MV_FRAME_OUT()
            memset(byref(st_frame), 0, sizeof(st_frame))
            # Keep the same grab active across short waits. Only a no-data
            # timeout is retryable, and a received buffer must always be freed.
            remaining = timeout_ms
            while True:
                if cancel is not None and cancel.is_set():
                    raise CameraError("MVS capture cancelled")
                wait_ms = min(remaining, 250) if cancel is not None else remaining
                ret = self._cam.MV_CC_GetImageBuffer(st_frame, wait_ms)
                remaining -= wait_ms
                if (ret & 0xFFFFFFFF) != MV_E_NODATA or remaining <= 0:
                    break
            if ret != 0 or not st_frame.pBufAddr:
                if ret != 0:
                    raise CameraError(
                        f"GetImageBuffer failed after {timeout_ms} ms: "
                        f"0x{ret:08X}"
                    )
                raise CameraError("GetImageBuffer returned a null buffer")
            try:
                if cancel is not None and cancel.is_set():
                    raise CameraError("MVS capture cancelled")
                self._check_frame_exposure(st_frame.stFrameInfo.fExposureTime, expected_exposure_us)
                converted_frame = self._convert_frame_to_numpy(st_frame)
                if converted_frame is None:
                    raise CameraError("pixel conversion returned no frame")
            finally:
                free_ret = self._cam.MV_CC_FreeImageBuffer(st_frame)
        except Exception as exc:
            operation_error = exc
        finally:
            self._stop_grabbing()
            self._restore_grab_settings()

        if operation_error is not None:
            raise operation_error
        if free_ret != 0:
            raise CameraError(f"FreeImageBuffer failed: 0x{free_ret:08X}")
        if converted_frame is None:
            raise CameraError("camera returned no converted frame")
        return converted_frame

    def get_exposure_limits(self) -> tuple[float, float]:
        """Return (min, max) exposure in microseconds."""
        _, low, high = self._float_with_limits("ExposureTime", self._exposure_us, 44.0, 830000.0)
        return low, high

    # ==================================================================
    # Grab thread
    # ==================================================================

    def _grab_loop(self):
        st_frame = MV_FRAME_OUT()
        memset(byref(st_frame), 0, sizeof(st_frame))
        try:
            while not self._exit:
                self._grab_stream_frame(st_frame)
        except Exception as exc:
            # A native call failed. Keep the handle for the normal stop path.
            self._record_acquisition_error(exc)

    def _grab_stream_frame(self, st_frame):
        ret = self._cam.MV_CC_GetImageBuffer(st_frame, 500)
        if ret != 0:
            if (ret & 0xFFFFFFFF) != MV_E_NODATA:
                self._record_acquisition_error(f"GetImageBuffer failed: 0x{ret & 0xFFFFFFFF:08X}")
            return
        if not st_frame.pBufAddr:
            self._record_acquisition_error("GetImageBuffer returned a null buffer")
            return
        try:
            fi = st_frame.stFrameInfo
            self._check_frame_exposure(fi.fExposureTime, self._expected_exposure_us)
            np_frame = self._convert_frame_to_numpy(st_frame)
            if np_frame is None:
                raise CameraError("Pixel conversion returned no frame")
            metadata = {
                "width": np_frame.shape[1],
                "height": np_frame.shape[0],
                "pixel_type": fi.enPixelType,
                "color_converted_to_mono": not (
                    is_mono_format(fi.enPixelType) or is_hb_mono(fi.enPixelType)
                ),
                "frame_num": fi.nFrameNum,
                "timestamp": fi.nDevTimeStampHigh * (2 ** 32) + fi.nDevTimeStampLow,
                "exposure": fi.fExposureTime,
                "gain": fi.fGain,
                "lost_packets": fi.nLostPacket,
            }
        except Exception as exc:
            self._record_acquisition_error(exc)
            return
        finally:
            # The pixels and metadata are independent of the native buffer.
            # A release failure must stop the worker before the next grab.
            ret = self._cam.MV_CC_FreeImageBuffer(st_frame)
            if ret != 0:
                raise CameraError(f"FreeImageBuffer failed: 0x{ret & 0xFFFFFFFF:08X}")
        self._publish_frame(np_frame, metadata)

    def _convert_frame_to_numpy(self, st_frame) -> np.ndarray | None:
        fi = st_frame.stFrameInfo
        if getattr(fi, 'nLostPacket', 0):
            raise CameraError(f"Discarded frame with {fi.nLostPacket} lost packet(s)")
        # MVS keeps the old 16-bit fields for compatibility with older SDKs.
        w = getattr(fi, 'nExtendWidth', 0) or fi.nWidth
        h = getattr(fi, 'nExtendHeight', 0) or fi.nHeight
        if w == 0 or h == 0:
            return None
        # Reject a delayed ROI before sizing a potentially large decode buffer.
        shape = getattr(self, '_expected_frame_shape', None)
        if shape is not None and (h, w) != shape:
            raise CameraError(f"Discarded frame with shape {(h, w)}, expected ROI shape {shape}")
        en_src = fi.enPixelType
        if en_src == PIXEL_TYPE_MONO8_SIGNED:
            raise CameraError(SIGNED_MONO_ERROR)
        # A delayed frame from the previous format can have exactly the same
        # size but a different ADC range. Check before decoding or metering.
        expected = getattr(self, '_expected_pixel_type', 0)
        if expected and (en_src & 0xFFFFFFFF) != expected:
            raise CameraError(f"Discarded pixel type 0x{en_src & 0xFFFFFFFF:08X}, "
                              f"expected 0x{expected:08X}")
        src_data = st_frame.pBufAddr
        extended_len = getattr(fi, 'nFrameLenEx', 0)
        if extended_len > 0xFFFFFFFF or w * h > 0xFFFFFFFF:
            raise CameraError("Frame exceeds MVS 32-bit conversion limits")
        # If both fields are present, never read past the shorter length.
        src_len = min(fi.nFrameLen, extended_len) if extended_len else fi.nFrameLen
        if not src_data or not src_len:
            return None

        if is_hb_format(en_src):
            # PFNC bits 16..23 describe the decoded storage bits per pixel.
            # RGB16 and RGBA16 need more than the sample SDK's RGB8 buffer.
            storage_bits = (en_src >> 16) & 0xFF
            capacity = w * h * max(2, (storage_bits + 7) // 8)
            if capacity > 0xFFFFFFFF:
                raise CameraError("HB output exceeds MVS 32-bit conversion limits")
            decoded = (c_ubyte * capacity)()
            sd = MV_CC_HB_DECODE_PARAM()
            memset(byref(sd), 0, sizeof(sd))
            sd.pSrcBuf = src_data
            sd.nSrcLen = src_len
            sd.pDstBuf = decoded
            sd.nDstBufSize = capacity
            if (self._cam.MV_CC_HBDecode(sd) != 0
                    or (sd.nWidth, sd.nHeight) != (w, h)
                    or not 0 < sd.nDstBufLen <= capacity
                    or not sd.enDstPixelType):
                return None
            src_data = sd.pDstBuf
            src_len = sd.nDstBufLen
            en_src = sd.enDstPixelType
            if (is_hb_mono(fi.enPixelType) != is_mono_format(en_src)
                    or is_hb_format(en_src)
                    or max_for_pixel_format(fi.enPixelType) != max_for_pixel_format(en_src)):
                raise CameraError("HB decoder returned an unexpected pixel format")

        # Reject truncated standard PFNC data before invoking either conversion
        # path. Custom types such as JPEG can have variable compressed lengths.
        storage_bits = (en_src >> 16) & 0xFF
        if not (en_src & 0x80000000) and src_len * 8 < w * h * storage_bits:
            return None
        if is_mono_format(en_src):
            return buffer_to_numpy(src_data, w, h, en_src)

        dbuf = (c_ubyte * (w * h))()
        sc = MV_CC_PIXEL_CONVERT_PARAM_EX()
        memset(byref(sc), 0, sizeof(sc))
        sc.nWidth = w
        sc.nHeight = h
        sc.pSrcData = src_data
        sc.nSrcDataLen = src_len
        sc.enSrcPixelType = en_src
        sc.enDstPixelType = PixelType_Gvsp_Mono8
        sc.pDstBuffer = dbuf
        sc.nDstBufferSize = w * h
        if self._cam.MV_CC_ConvertPixelTypeEx(sc) != 0 or sc.nDstLen != w * h:
            return None
        arr = np.frombuffer(dbuf, dtype=np.uint8, count=w * h)
        return arr.reshape(h, w).astype(np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_str(char_array, *, serial: bool = False) -> str:
    """Decode descriptor c_ubyte arrays and live c_char fields consistently."""
    data = getattr(char_array, 'value', char_array)
    if isinstance(data, str):
        return data.split('\x00', 1)[0]
    raw = bytes(data).split(b'\x00', 1)[0]
    if serial:
        # An escaped invalid byte could match a literal serial on another
        # camera. Leave the serial unavailable and allow a verified MAC.
        try:
            return raw.decode('utf-8')
        except UnicodeDecodeError:
            logging.getLogger(__name__).warning('Ignoring invalid UTF-8 camera serial number')
            return ''
    return raw.decode('utf-8', errors='backslashreplace')

# ---------------------------------------------------------------------------
# Register backend
# ---------------------------------------------------------------------------

register_backend("hikvision", HikvisionCamera)
