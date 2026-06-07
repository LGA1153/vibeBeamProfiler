"""CameraManager — wraps Hikvision MVS SDK for laser beam profiling.

Provides:
  - Device enumeration with full info (model, serial, IP, firmware, sensor)
  - Complete parameter read/write (float, int, enum, bool, string, command)
  - Pixel format enumeration and selection
  - ROI management with sensor limits
  - Config save/load (camera feature file)
  - Network status (GigE)
  - Dark frame capture
  - Thread-safe frame streaming → numpy float32 arrays
"""

import ctypes
import os
import platform
import sys
import threading
import time
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_int64,
    c_ubyte,
    c_uint,
    cast,
    memset,
    sizeof,
)
from dataclasses import dataclass, field

import numpy as np

from .utils import (
    PIXEL_TYPE_MONO8,
    buffer_to_numpy,
    is_hb_format,
    is_mono_format,
    max_for_pixel_format,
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
    from MvCameraControl_class import MvCamera, MV_OK
    from CameraParams_header import (
        MV_ACCESS_Exclusive,
        MV_ACCESS_Control,
        MV_ACCESS_Monitor,
        MV_CC_DEVICE_INFO,
        MV_CC_DEVICE_INFO_LIST,
        MVCC_FLOATVALUE,
        MVCC_INTVALUE_EX,
        MVCC_ENUMVALUE,
        MVCC_STRINGVALUE,
        MV_FRAME_OUT,
        MV_FRAME_OUT_INFO_EX,
        MV_CC_HB_DECODE_PARAM,
        MV_CC_PIXEL_CONVERT_PARAM_EX,
        MV_Image_Bmp, MV_Image_Jpeg, MV_Image_Png, MV_Image_Tif,
        MV_TRIGGER_MODE_OFF, MV_TRIGGER_MODE_ON,
        MV_TRIGGER_SOURCE_SOFTWARE,
        MV_EXPOSURE_AUTO_MODE_OFF,
        MV_EXPOSURE_AUTO_MODE_CONTINUOUS,
        MV_GAIN_MODE_OFF, MV_GAIN_MODE_CONTINUOUS,
        MV_ACQ_MODE_SINGLE, MV_ACQ_MODE_MUTLI, MV_ACQ_MODE_CONTINUOUS,
    )
    from PixelType_header import (
        PixelType_Gvsp_Mono8,
        PixelType_Gvsp_RGB8_Packed,
    )
    _MVS_AVAILABLE = True
except ImportError:
    _MVS_AVAILABLE = False

# Device type constants
MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000004
MV_GENTL_GIGE_DEVICE = 0x00000040
MV_GENTL_CAMERALINK_DEVICE = 0x00000080
MV_GENTL_CXP_DEVICE = 0x00000100
MV_GENTL_XOF_DEVICE = 0x00000200

_TRANSPORT_NAMES = {
    MV_GIGE_DEVICE: "GigE",
    MV_USB_DEVICE: "USB3",
    MV_GENTL_GIGE_DEVICE: "GigE (GenTL)",
    MV_GENTL_CAMERALINK_DEVICE: "CameraLink",
    MV_GENTL_CXP_DEVICE: "CoaXPress",
    MV_GENTL_XOF_DEVICE: "XoF",
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CameraError(Exception):
    """A camera operation failed."""


class CameraNotAvailable(CameraError):
    """MVS SDK not installed or no camera connected."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DeviceInfo:
    """Full information about one discovered camera."""
    index: int
    transport: int
    transport_name: str
    model: str
    serial: str
    user_id: str
    ip: str
    subnet_mask: str
    gateway: str
    mac: str
    firmware_version: str
    device_version: str
    manufacturer: str

    def summary(self) -> str:
        lines = [
            f"  [{self.index}] {self.model}",
            f"      Transport:  {self.transport_name}",
            f"      Serial:     {self.serial}",
            f"      Firmware:   {self.firmware_version}",
        ]
        if self.ip != 'N/A':
            lines.append(f"      IP:         {self.ip}")
            lines.append(f"      MAC:        {self.mac}")
        if self.user_id:
            lines.append(f"      User ID:    {self.user_id}")
        return "\n".join(lines)


@dataclass
class CameraStatus:
    """Live status snapshot of a connected camera."""
    # Device identity
    device_model: str = ""
    device_serial: str = ""
    device_user_id: str = ""
    firmware_version: str = ""
    # Sensor
    sensor_width: int = 0
    sensor_height: int = 0
    # Current acquisition settings
    pixel_format: str = ""
    pixel_format_value: int = 0
    width: int = 0
    height: int = 0
    offset_x: int = 0
    offset_y: int = 0
    exposure_us: float = 0.0
    gain_db: float = 0.0
    frame_rate: float = 0.0
    acquisition_mode: str = ""
    trigger_mode: str = ""
    trigger_source: str = ""
    # Network (GigE)
    transport: str = ""
    ip: str = ""
    packet_size: int = 0
    # Temperature
    temperature_c: float = 0.0
    # SDK
    is_connected: bool = False
    is_streaming: bool = False

    def summary(self) -> str:
        lines = [
            f"  Device:     {self.device_model}  (S/N: {self.device_serial})",
            f"  Firmware:   {self.firmware_version}",
            f"  Transport:  {self.transport}",
        ]
        if self.ip:
            lines.append(f"  IP:         {self.ip}")
        lines += [
            f"  Sensor:     {self.sensor_width} x {self.sensor_height}",
            f"  ROI:        {self.width} x {self.height} @ ({self.offset_x}, {self.offset_y})",
            f"  Pixel fmt:  {self.pixel_format}",
            f"  Exposure:   {self.exposure_us:.1f} us",
            f"  Gain:       {self.gain_db:.2f} dB",
            f"  Frame rate: {self.frame_rate:.1f} fps",
            f"  Trigger:    {self.trigger_mode}  source={self.trigger_source}",
        ]
        if self.temperature_c > 0:
            lines.append(f"  Temp:       {self.temperature_c:.1f} C")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CameraManager
# ---------------------------------------------------------------------------


class CameraManager:
    """Manages a single Hikvision camera for beam profiling."""

    def __init__(self):
        if not _MVS_AVAILABLE:
            raise CameraNotAvailable(
                "MVS SDK not found. Install Hikvision MVS and set MVCAM_COMMON_RUNENV."
            )
        self._cam: MvCamera | None = None
        self._device_info = None
        self._device_index: int = -1
        self._opened: bool = False
        self._streaming: bool = False
        self._exit: bool = False

        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_info: dict | None = None
        self._frame_count: int = 0
        self._new_frame_event = threading.Event()

        self._thread: threading.Thread | None = None
        self._exposure_us: float = 5000.0
        self._gain_db: float = 0.0
        self._roi_aligned: bool = False

    # ==================================================================
    # SDK lifecycle (static)
    # ==================================================================

    @staticmethod
    def init_sdk():
        if _MVS_AVAILABLE:
            MvCamera.MV_CC_Initialize()

    @staticmethod
    def finalize_sdk():
        if _MVS_AVAILABLE:
            MvCamera.MV_CC_Finalize()

    @staticmethod
    def get_sdk_version() -> str:
        """Return SDK version string."""
        if not _MVS_AVAILABLE:
            return "N/A"
        ver = MvCamera.MV_CC_GetSDKVersion()
        return f"{(ver>>24)&0xFF}.{(ver>>16)&0xFF}.{(ver>>8)&0xFF}.{ver&0xFF}"

    # ==================================================================
    # Device enumeration
    # ==================================================================

    @staticmethod
    def enumerate_devices() -> list[DeviceInfo]:
        """Enumerate all connected Hikvision cameras with full info."""
        if not _MVS_AVAILABLE:
            return []

        device_list = MV_CC_DEVICE_INFO_LIST()
        tlayer = (
            MV_GIGE_DEVICE | MV_USB_DEVICE
            | MV_GENTL_CAMERALINK_DEVICE | MV_GENTL_CXP_DEVICE
            | MV_GENTL_XOF_DEVICE
        )
        ret = MvCamera.MV_CC_EnumDevices(tlayer, device_list)
        if ret != 0:
            return []

        devices = []
        for i in range(device_list.nDeviceNum):
            info = cast(device_list.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            entry = DeviceInfo(
                index=i,
                transport=info.nTLayerType,
                transport_name=_TRANSPORT_NAMES.get(info.nTLayerType, f"Unknown(0x{info.nTLayerType:08X})"),
                model="",
                serial="",
                user_id="",
                ip="N/A",
                subnet_mask="N/A",
                gateway="N/A",
                mac="N/A",
                firmware_version="",
                device_version="",
                manufacturer="",
            )

            if info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
                g = info.SpecialInfo.stGigEInfo
                entry.model = _decode_str(g.chModelName)
                entry.serial = _decode_str(g.chSerialNumber)
                entry.user_id = _decode_str(g.chUserDefinedName)
                entry.manufacturer = _decode_str(g.chManufacturerName)
                entry.firmware_version = _decode_str(g.chDeviceVersion)
                entry.device_version = _decode_str(g.chDeviceVersion)
                nip = g.nCurrentIp
                entry.ip = f"{(nip>>24)&0xFF}.{(nip>>16)&0xFF}.{(nip>>8)&0xFF}.{nip&0xFF}"
                nsip = g.nCurrentSubNetMask
                entry.subnet_mask = f"{(nsip>>24)&0xFF}.{(nsip>>16)&0xFF}.{(nsip>>8)&0xFF}.{nsip&0xFF}"
                ngw = g.nDefaultGateWay
                entry.gateway = f"{(ngw>>24)&0xFF}.{(ngw>>16)&0xFF}.{(ngw>>8)&0xFF}.{ngw&0xFF}"
                mac = g.nMACAddress
                entry.mac = f"{(mac>>40)&0xFF:02X}:{(mac>>32)&0xFF:02X}:{(mac>>24)&0xFF:02X}:{(mac>>16)&0xFF:02X}:{(mac>>8)&0xFF:02X}:{mac&0xFF:02X}"

            elif info.nTLayerType == MV_USB_DEVICE:
                u = info.SpecialInfo.stUsb3VInfo
                entry.model = _decode_str(u.chModelName)
                entry.serial = _decode_str(u.chSerialNumber)
                entry.user_id = _decode_str(u.chUserDefinedName)
                entry.manufacturer = _decode_str(u.chManufacturerName)
                entry.firmware_version = _decode_str(u.chDeviceVersion)
                entry.device_version = _decode_str(u.chDeviceVersion)

            elif info.nTLayerType == MV_GENTL_CAMERALINK_DEVICE:
                c = info.SpecialInfo.stCMLInfo
                entry.model = _decode_str(c.chModelName)
                entry.serial = _decode_str(c.chSerialNumber)
                entry.user_id = _decode_str(c.chUserDefinedName)
                entry.manufacturer = _decode_str(c.chManufacturerName)
                entry.firmware_version = _decode_str(c.chDeviceVersion)
                entry.device_version = _decode_str(c.chDeviceVersion)

            elif info.nTLayerType == MV_GENTL_CXP_DEVICE:
                c = info.SpecialInfo.stCXPInfo
                entry.model = _decode_str(c.chModelName)
                entry.serial = _decode_str(c.chSerialNumber)
                entry.user_id = _decode_str(c.chUserDefinedName)
                entry.manufacturer = _decode_str(c.chManufacturerName)
                entry.firmware_version = _decode_str(c.chDeviceVersion)
                entry.device_version = _decode_str(c.chDeviceVersion)

            elif info.nTLayerType == MV_GENTL_XOF_DEVICE:
                x = info.SpecialInfo.stXoFInfo
                entry.model = _decode_str(x.chModelName)
                entry.serial = _decode_str(x.chSerialNumber)
                entry.user_id = _decode_str(x.chUserDefinedName)
                entry.manufacturer = _decode_str(x.chManufacturerName)
                entry.firmware_version = _decode_str(x.chDeviceVersion)
                entry.device_version = _decode_str(x.chDeviceVersion)

            devices.append(entry)
        return devices

    # ==================================================================
    # Open / close
    # ==================================================================

    def open(self, device_index: int = 0,
             exposure_us: float = 5000.0, gain_db: float = 0.0):
        """Connect to a camera by enumeration index."""
        if self._opened:
            return

        self._exposure_us = exposure_us
        self._gain_db = gain_db

        device_list = MV_CC_DEVICE_INFO_LIST()
        tlayer = (
            MV_GIGE_DEVICE | MV_USB_DEVICE
            | MV_GENTL_CAMERALINK_DEVICE | MV_GENTL_CXP_DEVICE
            | MV_GENTL_XOF_DEVICE
        )
        ret = MvCamera.MV_CC_EnumDevices(tlayer, device_list)
        if ret != 0:
            raise CameraError(f"EnumDevices failed: 0x{ret:08X}")
        if device_index >= device_list.nDeviceNum:
            raise CameraError(
                f"Device index {device_index} out of range "
                f"(found {device_list.nDeviceNum})"
            )
        self._device_info = cast(
            device_list.pDeviceInfo[device_index], POINTER(MV_CC_DEVICE_INFO)
        ).contents
        self._device_index = device_index

        self._cam = MvCamera()
        ret = self._cam.MV_CC_CreateHandle(self._device_info)
        if ret != 0:
            raise CameraError(f"CreateHandle failed: 0x{ret:08X}")
        # Try Exclusive first, fall back to Control if device is in use
        for access_mode, mode_name in [(MV_ACCESS_Exclusive, "Exclusive"),
                                        (MV_ACCESS_Control, "Control")]:
            ret = self._cam.MV_CC_OpenDevice(access_mode, 0)
            if ret == 0:
                break
        else:
            self._cam.MV_CC_DestroyHandle()
            self._cam = None
            raise CameraError(
                f"OpenDevice failed: 0x{ret:08X}. "
                f"Device may be in use by another application."
            )

        # GigE packet size
        if self._device_info.nTLayerType in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            pkt = self._cam.MV_CC_GetOptimalPacketSize()
            if pkt > 0:
                self._cam.MV_CC_SetIntValue("GevSCPSPacketSize", pkt)

        self._cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self._set_exposure_gain()
        self._opened = True

    def close(self):
        if self._streaming:
            self.stop_streaming()
        if self._cam and self._opened:
            self._cam.MV_CC_CloseDevice()
            self._cam.MV_CC_DestroyHandle()
            self._cam = None
        self._opened = False
        self._device_index = -1

    def _set_exposure_gain(self):
        if not self._cam:
            return
        self._cam.MV_CC_SetEnumValue("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF)
        time.sleep(0.05)
        self._cam.MV_CC_SetFloatValue("ExposureTime", float(self._exposure_us))
        self._cam.MV_CC_SetFloatValue("Gain", float(self._gain_db))

    # ==================================================================
    # Streaming
    # ==================================================================

    def start_streaming(self):
        if not self._opened or self._streaming:
            return
        self._exit = False
        ret = self._cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise CameraError(f"StartGrabbing failed: 0x{ret:08X}")
        self._streaming = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def stop_streaming(self):
        if not self._streaming:
            return
        self._exit = True
        if self._thread and self._thread.is_alive():
            self._force_stop_thread(self._thread)
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cam:
            self._cam.MV_CC_StopGrabbing()
        self._streaming = False

    # ==================================================================
    # Frame access
    # ==================================================================

    def get_latest_frame(self, timeout: float | None = None) -> np.ndarray | None:
        if timeout is not None:
            self._new_frame_event.wait(timeout)
            self._new_frame_event.clear()
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_latest_frame_info(self) -> dict | None:
        with self._lock:
            return dict(self._latest_frame_info) if self._latest_frame_info else None

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def is_open(self) -> bool:
        return self._opened

    # ==================================================================
    # Device status
    # ==================================================================

    def get_status(self) -> CameraStatus:
        """Query live camera status."""
        s = CameraStatus()
        if not self._cam or not self._opened:
            return s

        s.is_connected = self._opened
        s.is_streaming = self._streaming

        # Device identity
        s.device_model = self.get_string_param("DeviceModelName") or ""
        s.device_serial = self.get_string_param("DeviceSerialNumber") or ""
        s.device_user_id = self.get_string_param("DeviceUserID") or ""
        s.firmware_version = self.get_string_param("DeviceVersion") or ""

        # Sensor
        s.sensor_width = self.get_int_param("SensorWidth") or 0
        s.sensor_height = self.get_int_param("SensorHeight") or 0

        # ROI
        s.width = self.get_int_param("Width") or 0
        s.height = self.get_int_param("Height") or 0
        s.offset_x = self.get_int_param("OffsetX") or 0
        s.offset_y = self.get_int_param("OffsetY") or 0

        # Pixel format
        pf = self.get_enum_param("PixelFormat")
        s.pixel_format_value = pf["value"] if pf else 0
        s.pixel_format = pf["symbolic"] if pf else "Unknown"

        # Exposure / gain / frame rate
        s.exposure_us = self.get_float_param("ExposureTime") or 0.0
        s.gain_db = self.get_float_param("Gain") or 0.0
        s.frame_rate = self.get_float_param("ResultingFrameRate") or 0.0

        # Acquisition mode
        am = self.get_enum_param("AcquisitionMode")
        s.acquisition_mode = am["symbolic"] if am else "Unknown"

        # Trigger
        tm = self.get_enum_param("TriggerMode")
        s.trigger_mode = tm["symbolic"] if tm else "Unknown"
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
        s.temperature_c = self.get_float_param("DeviceTemperature") or 0.0

        return s

    def get_device_info(self) -> DeviceInfo | None:
        """Return the DeviceInfo for the currently connected camera."""
        devices = self.enumerate_devices()
        for d in devices:
            if d.index == self._device_index:
                return d
        return None

    # ==================================================================
    # Parameter API — typed getters/setters via GenICam string keys
    # ==================================================================

    def get_float_param(self, name: str) -> float | None:
        if not self._cam:
            return None
        st = MVCC_FLOATVALUE()
        memset(byref(st), 0, sizeof(st))
        if self._cam.MV_CC_GetFloatValue(name, st) == 0:
            return float(st.fCurValue)
        return None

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
            return _decode_str(st.chCurValue)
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

    def set_exposure(self, exposure_us: float):
        self._exposure_us = exposure_us
        self.set_float_param("ExposureTime", exposure_us)

    def set_gain(self, gain_db: float):
        self._gain_db = gain_db
        self.set_float_param("Gain", gain_db)

    def get_exposure(self) -> float | None:
        return self.get_float_param("ExposureTime")

    def get_gain(self) -> float | None:
        return self.get_float_param("Gain")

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
        if isinstance(value_or_name, str):
            return self.set_enum_param_by_string("PixelFormat", value_or_name)
        return self.set_enum_param("PixelFormat", int(value_or_name))

    def get_supported_pixel_formats(self) -> list[dict]:
        """List all supported pixel formats with symbolic names."""
        pf = self.get_enum_param("PixelFormat")
        if not pf:
            return []
        result = []
        for v in pf["supported"]:
            sym = self._get_enum_symbolic("PixelFormat", v)
            result.append({"value": v, "symbolic": sym})
        return result

    # ==================================================================
    # ROI
    # ==================================================================

    def get_roi(self) -> dict:
        """Return current ROI {width, height, offset_x, offset_y}."""
        return {
            "width": self.get_int_param("Width") or 0,
            "height": self.get_int_param("Height") or 0,
            "offset_x": self.get_int_param("OffsetX") or 0,
            "offset_y": self.get_int_param("OffsetY") or 0,
        }

    def set_roi(self, x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
        """Set ROI. Returns (ox, oy, w, h) aligned to camera granularity."""
        if self._streaming:
            raise CameraError("Cannot change ROI while streaming.")
        if not self._cam:
            return x, y, width, height
        # Align to camera granularity only if needed
        inc_x = (self.get_int_param_range("OffsetX") or {}).get("inc", 1)
        inc_y = (self.get_int_param_range("OffsetY") or {}).get("inc", 1)
        inc_w = (self.get_int_param_range("Width") or {}).get("inc", 1)
        inc_h = (self.get_int_param_range("Height") or {}).get("inc", 1)
        aligned = False
        def _align(v, inc):
            return (v // inc) * inc
        if inc_x > 1 and x % inc_x:
            x = _align(x, inc_x); aligned = True
        if inc_y > 1 and y % inc_y:
            y = _align(y, inc_y); aligned = True
        if inc_w > 1 and width % inc_w:
            width = max(inc_w, _align(width, inc_w)); aligned = True
        if inc_h > 1 and height % inc_h:
            height = max(inc_h, _align(height, inc_h)); aligned = True
        if aligned:
            # Inform caller via a flag that values were adjusted
            self._roi_aligned = True
        # Reset offset to 0 first, then size, then final offset — avoids
        # intermediate state where offset + width exceeds sensor boundary
        self.set_int_param("OffsetX", 0)
        self.set_int_param("OffsetY", 0)
        self.set_int_param("Width", width)
        self.set_int_param("Height", height)
        self.set_int_param("OffsetX", x)
        self.set_int_param("OffsetY", y)
        return x, y, width, height

    def get_sensor_size(self) -> tuple[int, int]:
        """Return max sensor (width, height)."""
        w = self.get_int_param("SensorWidth") or 0
        h = self.get_int_param("SensorHeight") or 0
        return w, h

    def reset_roi(self):
        """Reset ROI to full sensor."""
        sw, sh = self.get_sensor_size()
        if sw and sh:
            self.set_roi(0, 0, sw, sh)
        return 0, 0, sw, sh

    # ==================================================================
    # Trigger
    # ==================================================================

    def set_trigger_mode(self, enabled: bool, source: int | None = None):
        if not self._cam:
            return
        if source is None:
            source = MV_TRIGGER_SOURCE_SOFTWARE
        if enabled:
            self._cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_ON)
            self._cam.MV_CC_SetEnumValue("TriggerSource", source)
        else:
            self._cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

    def software_trigger(self):
        if self._cam and self._opened:
            self._cam.MV_CC_SetCommandValue("TriggerSoftware")

    # ==================================================================
    # Config save / load
    # ==================================================================

    def save_config(self, path: str) -> bool:
        """Save all camera parameters to a feature file."""
        if not self._cam:
            return False
        return self._cam.MV_CC_FeatureSave(path) == 0

    def load_config(self, path: str) -> bool:
        """Load camera parameters from a feature file."""
        if not self._cam:
            return False
        return self._cam.MV_CC_FeatureLoad(path) == 0

    # ==================================================================
    # Network (GigE)
    # ==================================================================

    def get_network_info(self) -> dict:
        """Return GigE network info. Empty dict if not GigE."""
        if not self._cam or not self._device_info:
            return {}
        if self._device_info.nTLayerType not in (MV_GIGE_DEVICE, MV_GENTL_GIGE_DEVICE):
            return {}
        g = self._device_info.SpecialInfo.stGigEInfo
        nip = g.nCurrentIp
        return {
            "ip": f"{(nip>>24)&0xFF}.{(nip>>16)&0xFF}.{(nip>>8)&0xFF}.{nip&0xFF}",
            "subnet": f"{(g.nCurrentSubNetMask>>24)&0xFF}.{(g.nCurrentSubNetMask>>16)&0xFF}.{(g.nCurrentSubNetMask>>8)&0xFF}.{g.nCurrentSubNetMask&0xFF}",
            "gateway": f"{(g.nDefaultGateWay>>24)&0xFF}.{(g.nDefaultGateWay>>16)&0xFF}.{(g.nDefaultGateWay>>8)&0xFF}.{g.nDefaultGateWay&0xFF}",
            "mac": f"{(g.nMACAddress>>40)&0xFF:02X}:{(g.nMACAddress>>32)&0xFF:02X}:{(g.nMACAddress>>24)&0xFF:02X}:{(g.nMACAddress>>16)&0xFF:02X}:{(g.nMACAddress>>8)&0xFF:02X}:{g.nMACAddress&0xFF:02X}",
            "packet_size": self.get_int_param("GevSCPSPacketSize"),
            "packet_size_optimal": self._cam.MV_CC_GetOptimalPacketSize() if self._cam else 0,
        }

    # ==================================================================
    # Image save
    # ==================================================================

    def save_image(self, path: str):
        frame = self.get_latest_frame()
        if frame is None:
            return
        fmax = frame.max()
        if fmax > 255:
            frame_u8 = (frame / fmax * 255).astype(np.uint8) if fmax > 0 else frame.astype(np.uint8)
        else:
            frame_u8 = frame.astype(np.uint8)
        import cv2
        cv2.imwrite(path, frame_u8)

    def capture_dark_frame(self, n_frames: int = 10) -> np.ndarray | None:
        """Average N frames for background subtraction. Block laser first."""
        frames = []
        for _ in range(n_frames):
            f = self.get_latest_frame(timeout=1.0)
            if f is not None:
                frames.append(f)
            else:
                time.sleep(0.05)
        if not frames:
            return None
        return np.mean(frames, axis=0).astype(np.float32)

    # ==================================================================
    # Auto-exposure
    # ==================================================================

    def auto_exposure(self, target_pct: float = 0.9, max_iters: int = 12) -> float:
        """Adjust exposure so the peak pixel value reaches target_pct of max.

        Stops streaming, grabs single frames at each exposure setting,
        and converges using the linear relationship peak ∝ exposure.
        Restores original streaming state on completion.

        Returns the final exposure value in microseconds.
        """
        was_streaming = self._streaming
        if was_streaming:
            self.stop_streaming()
            time.sleep(0.2)  # let SDK release resources

        try:
            exp = self.get_exposure()
            if exp is None:
                return 0.0
            exp_min, exp_max = self._get_exposure_limits()
            pf = self.get_pixel_format()
            max_val = float(max_for_pixel_format(pf['value']) if pf else 255)
            target = target_pct * max_val

            for _ in range(max_iters):
                frame = self._grab_single_frame()
                if frame is None:
                    break
                peak = float(frame.max())

                # Converged?
                if 0.85 * target <= peak <= 0.98 * target:
                    break

                # At limit and can't go further in the needed direction?
                if exp <= exp_min and peak > target:
                    exp = exp_min
                    break
                if exp >= exp_max and peak < target:
                    exp = exp_max
                    break

                if peak >= 0.98 * max_val:
                    # Saturated — reduce based on how much clipping
                    sat_frac = float(np.sum(frame >= 0.98 * max_val)) / frame.size
                    if sat_frac > 0.01:
                        factor = 0.2
                    elif sat_frac > 0.001:
                        factor = 0.4
                    else:
                        factor = 0.7
                    new_exp = exp * factor
                else:
                    # Linear regime — proportional control
                    peak_safe = max(peak, 1.0)
                    new_exp = exp * target / peak_safe
                    new_exp = min(new_exp, exp * 50.0)  # cap jump to 50x

                new_exp = max(exp_min, min(new_exp, exp_max))

                if abs(new_exp - exp) / max(exp, 1.0) < 0.02:
                    exp = new_exp
                    break

                exp = new_exp
                self.set_exposure(exp)

            return exp
        finally:
            if was_streaming:
                self.start_streaming()

    def _grab_single_frame(self, timeout_ms: int = 1000) -> np.ndarray | None:
        """Grab one frame via MV_CC_GetImageBuffer. Returns float32 array.

        Must be called while NOT streaming (no grab thread running).
        Temporarily starts and stops internal grabbing.
        """
        if not self._cam or not self._opened:
            return None
        ret = self._cam.MV_CC_StartGrabbing()
        if ret != 0:
            return None
        try:
            st_frame = MV_FRAME_OUT()
            memset(byref(st_frame), 0, sizeof(st_frame))
            ret = self._cam.MV_CC_GetImageBuffer(st_frame, timeout_ms)
            if ret != 0 or st_frame.pBufAddr is None:
                return None
            try:
                return self._convert_frame_to_numpy(st_frame)
            finally:
                self._cam.MV_CC_FreeImageBuffer(st_frame)
        finally:
            self._cam.MV_CC_StopGrabbing()

    def _get_exposure_limits(self) -> tuple[float, float]:
        """Return (min, max) exposure in microseconds."""
        exp_min, exp_max = 44.0, 830000.0
        if self._cam:
            try:
                from CameraParams_header import MVCC_FLOATVALUE
                st = MVCC_FLOATVALUE()
                memset(byref(st), 0, sizeof(st))
                if self._cam.MV_CC_GetFloatValue("ExposureTime", st) == 0:
                    exp_min = float(st.fMin)
                    exp_max = float(st.fMax)
            except Exception:
                pass
        return exp_min, exp_max

    # ==================================================================
    # Grab thread
    # ==================================================================

    def _grab_loop(self):
        st_frame = MV_FRAME_OUT()
        memset(byref(st_frame), 0, sizeof(st_frame))
        while not self._exit:
            ret = self._cam.MV_CC_GetImageBuffer(st_frame, 500)
            if ret != 0 or st_frame.pBufAddr is None:
                continue
            try:
                fi = st_frame.stFrameInfo
                np_frame = self._convert_frame_to_numpy(st_frame)
                if np_frame is None:
                    continue
                with self._lock:
                    self._latest_frame = np_frame
                    self._latest_frame_info = {
                        "width": fi.nWidth,
                        "height": fi.nHeight,
                        "pixel_type": fi.enPixelType,
                        "frame_num": fi.nFrameNum,
                        "timestamp": fi.nDevTimeStampHigh * (2 ** 32) + fi.nDevTimeStampLow,
                        "exposure": fi.fExposureTime,
                        "gain": fi.fGain,
                        "lost_packets": fi.nLostPacket,
                    }
                    self._frame_count += 1
                self._new_frame_event.set()
            finally:
                self._cam.MV_CC_FreeImageBuffer(st_frame)

    def _convert_frame_to_numpy(self, st_frame) -> np.ndarray | None:
        fi = st_frame.stFrameInfo
        w, h = fi.nWidth, fi.nHeight
        if w == 0 or h == 0:
            return None
        en_src = fi.enPixelType
        src_data = st_frame.pBufAddr
        src_len = fi.nFrameLen

        if is_hb_format(en_src):
            dbuf = (c_ubyte * (w * h * 3))()
            sd = MV_CC_HB_DECODE_PARAM()
            memset(byref(sd), 0, sizeof(sd))
            sd.pSrcBuf = src_data
            sd.nSrcLen = src_len
            sd.pDstBuf = dbuf
            sd.nDstBufSize = w * h * 3
            if self._cam.MV_CC_HBDecode(sd) != 0:
                return None
            src_data = sd.pDstBuf
            src_len = sd.nDstBufLen
            en_src = sd.enDstPixelType

        if is_mono_format(en_src) or en_src == PIXEL_TYPE_MONO8:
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
        if self._cam.MV_CC_ConvertPixelTypeEx(sc) != 0:
            return None
        arr = np.frombuffer(dbuf, dtype=np.uint8, count=w * h)
        return arr.reshape(h, w).astype(np.float32)

    # ==================================================================
    # Thread management
    # ==================================================================

    @staticmethod
    def _force_stop_thread(thread: threading.Thread):
        if not thread.is_alive():
            return
        tid = ctypes.c_long(thread.ident)
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            tid, ctypes.py_object(SystemExit)
        )
        if res == 0:
            raise ValueError("Invalid thread id")
        if res != 1:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, None)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_str(char_array) -> str:
    """Convert a ctypes char array to a Python string."""
    if hasattr(char_array, 'value'):
        char_array = char_array.value
    if isinstance(char_array, bytes):
        return char_array.split(b'\x00')[0].decode('utf-8', errors='replace')
    result = []
    for c in char_array:
        if isinstance(c, str):
            if c == '\x00':
                break
            result.append(c)
        else:
            if c == 0 or c == b'\x00':
                break
            result.append(chr(c) if not isinstance(c, str) else c)
    return ''.join(result)
