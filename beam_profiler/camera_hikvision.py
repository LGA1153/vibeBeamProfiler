"""HikvisionCamera — wraps Hikvision MVS SDK for laser beam profiling.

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

from ._camera_base import (BaseCamera, DeviceInfo, CameraStatus,
                           CameraError, CameraNotAvailable, register_backend)
from .utils import (
    buffer_to_numpy,
    is_hb_format,
    is_mono_format,
    is_hb_mono,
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
MV_E_NODATA = 0x80000007

_TRANSPORT_NAMES = {
    MV_GIGE_DEVICE: "GigE",
    MV_USB_DEVICE: "USB3",
    MV_GENTL_GIGE_DEVICE: "GigE (GenTL)",
    MV_GENTL_CAMERALINK_DEVICE: "CameraLink",
    MV_GENTL_CXP_DEVICE: "CoaXPress",
    MV_GENTL_XOF_DEVICE: "XoF",
}


# ---------------------------------------------------------------------------
# HikvisionCamera
# ---------------------------------------------------------------------------


class HikvisionCamera(BaseCamera):
    """Manages a single Hikvision camera for beam profiling."""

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
             exposure_us: float | None = None, gain: float | None = None):
        """Connect to a camera by enumeration index.

        If *exposure_us* / *gain* are None (default), the camera's current
        hardware values are read and kept.  Pass explicit values to override.
        """
        if self._opened:
            return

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

        handle = MvCamera()
        ret = handle.MV_CC_CreateHandle(self._device_info)
        if ret != 0:
            raise CameraError(f"CreateHandle failed: 0x{ret:08X}")
        self._cam = handle
        # Try Exclusive first, fall back to Control if device is in use
        for access_mode, mode_name in [(MV_ACCESS_Exclusive, "Exclusive"),
                                        (MV_ACCESS_Control, "Control")]:
            ret = self._cam.MV_CC_OpenDevice(access_mode, 0)
            if ret == 0:
                break
        else:
            self.close()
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

        # Read current hardware values for parameters not explicitly provided
        if exposure_us is None:
            cur = self.get_float_param("ExposureTime")
            self._exposure_us = cur if cur else 5000.0
        else:
            self._exposure_us = exposure_us
        if gain is None:
            cur = self.get_float_param("Gain")
            self._gain_db = cur if cur else 0.0
        else:
            self._gain_db = gain

        try:
            self._set_exposure_gain()
        except Exception:
            self._cam.MV_CC_CloseDevice()
            self._cam.MV_CC_DestroyHandle()
            self._cam = None
            raise
        self._opened = True

    def close(self):
        if self._streaming or self._thread is not None:
            self.stop_streaming()
        if self._cam is not None:
            if self._opened:
                ret = self._cam.MV_CC_CloseDevice()
                if ret != 0:
                    raise CameraError(f"CloseDevice failed: 0x{ret:08X}")
                self._opened = False
            # A failed destroy can be retried without closing a second time.
            ret = self._cam.MV_CC_DestroyHandle()
            if ret != 0:
                raise CameraError(f"DestroyHandle failed: 0x{ret:08X}")
            self._cam = None
        self._opened = False
        self._device_index = -1

    def _disable_auto_feature(self, name: str, off_value: int):
        """Disable an available SDK auto mode before writing its parameter."""

        if not self._cam:
            raise CameraError(f"{name} cannot be changed without a camera")
        current = self.get_enum_param(name)
        if current is None:
            return
        if current["value"] == off_value:
            return
        ret = self._cam.MV_CC_SetEnumValue(name, off_value)
        if ret != 0:
            raise CameraError(f"Set {name}=Off failed: 0x{ret:08X}")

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
        actual_exposure = self.get_float_param("ExposureTime")
        actual_gain = self.get_float_param("Gain")
        if actual_exposure is None or actual_gain is None:
            raise CameraError("failed to read back exposure or gain")
        self._exposure_us = actual_exposure
        self._gain_db = actual_gain

    # ==================================================================
    # Streaming
    # ==================================================================

    def start_streaming(self):
        self._check_start_allowed()
        if not self._opened or self._streaming:
            return
        self._exit = False
        ret = self._cam.MV_CC_StartGrabbing()
        if ret != 0:
            self._record_acquisition_error(
                f"StartGrabbing failed: 0x{ret:08X}")
            raise CameraError(f"StartGrabbing failed: 0x{ret:08X}")
        self._streaming = True
        self._mark_stream_started()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def stop_streaming(self):
        if not self._streaming and self._thread is None:
            return
        self._exit = True
        if self._cam:
            try:
                ret = self._cam.MV_CC_StopGrabbing()
                if ret != 0:
                    self._record_acquisition_error(f'StopGrabbing returned 0x{ret:08X}')
            except Exception as exc:
                self._record_acquisition_error(exc)
        self._join_acquisition_thread()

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

        # Multi-backend fields (MVS defaults)
        s.gain_name = "Gain"
        s.gain_index = 0
        s.readout_port = ""
        s.speed_name = ""
        s.bit_depth = self.get_bit_depth()
        s.pixel_time_ns = 0.0
        s.backend = "hikvision"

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
        actual = self.get_float_param("ExposureTime")
        if actual is None:
            raise CameraError("failed to read back ExposureTime")
        self._exposure_us = actual
        return actual

    def set_gain(self, gain_db: float) -> float:
        if not self._cam or not self._opened:
            raise CameraError("cannot set gain while camera is closed")
        self._disable_auto_feature("GainAuto", MV_GAIN_MODE_OFF)
        ret = self._cam.MV_CC_SetFloatValue("Gain", float(gain_db))
        if ret != 0:
            raise CameraError(f"Set Gain failed: 0x{ret:08X}")
        actual = self.get_float_param("Gain")
        if actual is None:
            raise CameraError("failed to read back Gain")
        self._gain_db = actual
        return actual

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

    def get_bit_depth(self) -> int:
        """Return current native bit depth derived from PixelFormat."""
        pf = self.get_pixel_format()
        if pf is None:
            return 8
        return max_for_pixel_format(pf["value"]).bit_length()

    def get_gain_info(self) -> dict:
        """Return gain metadata for GUI rendering (float dB for MVS)."""
        cur = self.get_gain() or 0.0
        return {
            "value": cur, "min": 0.0, "max": 30.0,
            "step": 0.1, "label": "Gain (dB)", "unit": "dB",
        }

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
        """Apply a sensor-plane ROI; return only confirmed hardware readback."""
        if self._streaming or self._thread is not None:
            raise CameraError("Cannot change ROI before acquisition has stopped")
        if not self._cam:
            raise CameraError("Cannot change ROI while camera is closed")
        requested = (x, y, width, height)
        sensor_width, sensor_height = self.get_sensor_size()
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise CameraError("ROI offsets must be nonnegative and dimensions positive")
        if x + width > sensor_width or y + height > sensor_height:
            raise CameraError("ROI exceeds sensor bounds")
        aligned = []
        for name, value in zip(('OffsetX', 'OffsetY', 'Width', 'Height'), requested):
            limits = self.get_int_param_range(name)
            if limits is None:
                raise CameraError(f"Cannot read ROI limits for {name}")
            minimum = limits['min']
            if value < minimum:
                raise CameraError(f"{name} must be at least {minimum}")
            increment = max(1, limits['inc'])
            actual = value // increment * increment
            if actual < minimum:
                raise CameraError(f"Aligned {name} would be below {minimum}")
            aligned.append(actual)
        x, y, width, height = aligned
        for name, value in (('OffsetX', 0), ('OffsetY', 0), ('Width', width),
                            ('Height', height), ('OffsetX', x), ('OffsetY', y)):
            if not self.set_int_param(name, value):
                raise CameraError(f"ROI write rejected: {name}={value}; "
                                  f"actual ROI={self.get_roi()}")
        roi = self.get_roi()
        actual = (roi['offset_x'], roi['offset_y'], roi['width'], roi['height'])
        if actual[2] <= 0 or actual[3] <= 0:
            raise CameraError('Cannot read back applied ROI')
        self._roi_aligned = actual != requested
        return actual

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
        return super().capture_dark_frame(n_frames)

    # ==================================================================
    # Auto-exposure
    # ==================================================================

    def _get_auto_exposure_max_value(self) -> float:
        pixel_format = self.get_pixel_format()
        if pixel_format is None:
            return 255.0
        return float(max_for_pixel_format(pixel_format["value"]))

    def _grab_single_frame(
        self,
        timeout_ms: int,
        expected_exposure_us: float | None = None,
    ) -> np.ndarray:
        """Grab one frame while the continuous grab thread is stopped."""

        if not self._cam or not self._opened:
            raise CameraError("cannot capture while camera is closed")
        ret = self._cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise CameraError(f"StartGrabbing failed: 0x{ret:08X}")

        operation_error: Exception | None = None
        converted_frame: np.ndarray | None = None
        free_ret = 0
        try:
            st_frame = MV_FRAME_OUT()
            memset(byref(st_frame), 0, sizeof(st_frame))
            ret = self._cam.MV_CC_GetImageBuffer(st_frame, timeout_ms)
            if ret != 0 or st_frame.pBufAddr is None:
                if ret != 0:
                    raise CameraError(
                        f"GetImageBuffer failed after {timeout_ms} ms: "
                        f"0x{ret:08X}"
                    )
                raise CameraError("GetImageBuffer returned a null buffer")
            try:
                frame_exposure = float(st_frame.stFrameInfo.fExposureTime)
                if (
                    expected_exposure_us is not None
                    and frame_exposure > 0
                    and not np.isclose(
                        frame_exposure,
                        expected_exposure_us,
                        rtol=0.01,
                        atol=1.0,
                    )
                ):
                    raise CameraError(
                        "frame exposure does not match requested exposure: "
                        f"frame={frame_exposure:.1f} us, "
                        f"requested={expected_exposure_us:.1f} us"
                    )
                converted_frame = self._convert_frame_to_numpy(st_frame)
                if converted_frame is None:
                    raise CameraError("pixel conversion returned no frame")
            finally:
                free_ret = self._cam.MV_CC_FreeImageBuffer(st_frame)
        except Exception as exc:
            operation_error = exc
        finally:
            stop_ret = self._cam.MV_CC_StopGrabbing()

        if operation_error is not None:
            raise operation_error
        if free_ret != 0:
            raise CameraError(f"FreeImageBuffer failed: 0x{free_ret:08X}")
        if stop_ret != 0:
            raise CameraError(f"StopGrabbing failed: 0x{stop_ret:08X}")
        if converted_frame is None:
            raise CameraError("camera returned no converted frame")
        return converted_frame

    def get_exposure_limits(self) -> tuple[float, float]:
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
                if ret not in (MV_OK, MV_E_NODATA):
                    self._record_acquisition_error(
                        f"GetImageBuffer failed: 0x{ret:08X}")
                continue
            try:
                fi = st_frame.stFrameInfo
                np_frame = self._convert_frame_to_numpy(st_frame)
                if np_frame is None:
                    continue
                self._publish_frame(np_frame, {
                    "width": fi.nWidth,
                    "height": fi.nHeight,
                    "pixel_type": fi.enPixelType,
                    "color_converted_to_mono": not (
                        is_mono_format(fi.enPixelType) or is_hb_mono(fi.enPixelType)
                    ),
                    "frame_num": fi.nFrameNum,
                    "timestamp": fi.nDevTimeStampHigh * (2 ** 32) + fi.nDevTimeStampLow,
                    "exposure": fi.fExposureTime,
                    "gain": fi.fGain,
                    "lost_packets": fi.nLostPacket,
                })
            except Exception as exc:
                self._record_acquisition_error(exc)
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
        if not src_data or not src_len:
            return None

        if is_hb_format(en_src):
            # PFNC bits 16..23 describe the decoded storage bits per pixel.
            # RGB16 and RGBA16 need more than the sample SDK's RGB8 buffer.
            storage_bits = (en_src >> 16) & 0xFF
            capacity = w * h * max(2, (storage_bits + 7) // 8)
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

        if is_mono_format(en_src):
            # ctypes pointers do not carry a length. Reject truncated rows
            # before exposing either native or HB-decoded memory to NumPy.
            storage_bits = (en_src >> 16) & 0xFF
            if src_len * 8 < w * h * storage_bits:
                return None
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

    # ==================================================================
    # Thread management
    # ==================================================================

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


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

# ---------------------------------------------------------------------------
# Register backend
# ---------------------------------------------------------------------------

register_backend("hikvision", HikvisionCamera)
