"""PhotometricsCamera — wraps Teledyne PVCAM SDK (via PyVCAM) for beam profiling.

Provides:
  - Device enumeration (camera name, serial, firmware)
  - Readout port / speed / gain table management
  - Thread-safe continuous streaming via ``poll_frame`` loop
  - ROI management with binning
  - Temperature monitoring
  - Auto-exposure via single-frame sequence grabs

Usage:
    from beam_profiler.camera_photometrics import PhotometricsCamera

    PhotometricsCamera.init_sdk()
    devices = PhotometricsCamera.enumerate_devices()
    cam = PhotometricsCamera()
    cam.open(device_index=0)
    cam.start_streaming()
    frame = cam.get_latest_frame(timeout=1.0)
"""

import ctypes
import logging
import os
import sys
import threading
import time
from typing import Optional

import numpy as np

from ._camera_base import (BaseCamera, DeviceInfo, CameraStatus,
                           CameraError, CameraIdentityError, CameraNotAvailable, CameraProbeCloseError,
                           CameraStopError, register_backend)
from .utils import max_value_for_bit_depth, bit_depth_to_pixel_name

# ---------------------------------------------------------------------------
# SDK import
# ---------------------------------------------------------------------------

try:
    from pyvcam import pvc
    from pyvcam.camera import Camera as _PyVCAMCamera
    from pyvcam import constants as _const
    _PVCAM_AVAILABLE = True
except (ImportError, OSError) as exc:
    if isinstance(exc, OSError):
        logging.getLogger(__name__).warning('PVCAM unavailable. Check the driver installation. %s', exc)
    pvc = None  # type: ignore
    _PyVCAMCamera = None  # type: ignore
    _const = None  # type: ignore
    _PVCAM_AVAILABLE = False


_PVCAM_VERSION: str = "N/A"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lookup_pvcam_version() -> str:
    """Get PVCAM driver version from the DLL if SDK is available."""
    global _PVCAM_VERSION
    if _PVCAM_VERSION != "N/A":
        return _PVCAM_VERSION
    if not _PVCAM_AVAILABLE:
        return "N/A"
    try:
        PhotometricsCamera.init_sdk()
        ver = pvc.get_pvcam_version()  # type: ignore
        _PVCAM_VERSION = f"{(ver >> 24) & 0xFF}.{(ver >> 16) & 0xFF}." \
                         f"{(ver >> 8) & 0xFF}.{ver & 0xFF}"
    except Exception:
        _PVCAM_VERSION = "unknown"
    return _PVCAM_VERSION


# ---------------------------------------------------------------------------
# PhotometricsCamera
# ---------------------------------------------------------------------------


class PhotometricsCamera(BaseCamera):
    """Manages a single Teledyne Photometrics camera for beam profiling."""

    _identity_cache: dict[str, tuple[str, str, str, str]] = {}

    def __init__(self):
        if not _PVCAM_AVAILABLE:
            raise CameraNotAvailable(
                "PyVCAM not installed. Install with: pip install pyvcam"
            )
        super().__init__()
        self._cam: Optional[_PyVCAMCamera] = None  # type: ignore
        self._device_index: int = -1
        self._camera_name: str = ""

        # PVCAM exposure is integer, unit depends on exp_res.
        # We store the user-facing value in float microseconds.
        self._exposure_us: float = 5000.0
        self._gain_index: int = 1

    # ==================================================================
    # SDK lifecycle (static)
    # ==================================================================

    @staticmethod
    def init_sdk():
        """Initialise the PVCAM driver."""
        if _PVCAM_AVAILABLE:
            try:
                pvc.init_pvcam()  # type: ignore
            except RuntimeError:
                # Already initialised
                pass

    @staticmethod
    def finalize_sdk():
        """Unload the PVCAM driver."""
        if _PVCAM_AVAILABLE:
            try:
                pvc.uninit_pvcam()  # type: ignore
            except RuntimeError:
                pass

    @staticmethod
    def get_sdk_version() -> str:
        """Return PVCAM driver version string."""
        if not _PVCAM_AVAILABLE:
            return "N/A"
        try:
            from pyvcam import __version__ as pv
        except ImportError:
            pv = "?"
        return f"PVCAM {_lookup_pvcam_version()} (PyVCAM {pv})"

    @staticmethod
    def is_sdk_available() -> bool:
        return _PVCAM_AVAILABLE

    # ==================================================================
    # Device enumeration
    # ==================================================================

    @classmethod
    def _device_info(cls, index: int, name: str, camera=None) -> DeviceInfo:
        """Cached names are selection hints only. Never use one to verify a handle."""
        model, serial, firmware, transport = cls._identity_cache.get(
            name, (name, "", "", "Unknown"))
        if camera is not None:
            try:
                model = str(camera.get_param(_const.PARAM_PRODUCT_NAME))
            except Exception:
                pass
            try:
                serial = str(camera.serial_no or "")
            except Exception:
                serial = ""
            try:
                firmware = str(camera.cam_fw)
            except Exception:
                pass
            try:
                if camera.check_param(_const.PARAM_CAM_INTERFACE_TYPE):
                    enums = camera.read_enum(_const.PARAM_CAM_INTERFACE_TYPE)
                    value = camera.get_param(_const.PARAM_CAM_INTERFACE_TYPE)
                    transport = {v: k for k, v in enums.items()}.get(value, f"Unknown({value})")
            except Exception:
                pass
        return DeviceInfo(
            index=index, backend="photometrics", camera_name=name,
            identity_hint=camera is None,
            transport=0, transport_name=transport, model=model, serial=serial,
            user_id="", ip="N/A", subnet_mask="N/A", gateway="N/A", mac="N/A",
            firmware_version=firmware, device_version="",
            manufacturer="Teledyne Photometrics",
        )

    @classmethod
    def remember_device_info(cls, device: DeviceInfo):
        """Cache only a completed probe or a connection adopted by the session."""
        cls._identity_cache[device.camera_name] = (
            device.model, device.serial, device.firmware_version, device.transport_name)

    @classmethod
    def enumerate_devices_without_opening(cls) -> list[DeviceInfo]:
        """A Refresh while another camera is owned must never open a PVCAM handle."""
        if not _PVCAM_AVAILABLE:
            return []
        names = _PyVCAMCamera.get_available_camera_names()
        return [cls._device_info(index, name) for index, name in enumerate(names)]

    @classmethod
    def enumerate_devices(cls) -> list[DeviceInfo]:
        """When no camera is owned, briefly open each name for serial readback."""
        if not _PVCAM_AVAILABLE:
            return []
        cls.init_sdk()
        devices = []
        for index, name in enumerate(_PyVCAMCamera.get_available_camera_names()):
            probe = cls()
            probe._camera_name = name
            probe._device_index = index
            try:
                probe._cam = _PyVCAMCamera.select_camera(name)
                probe._cam.open()
                probe._opened = True
                device = cls._device_info(index, name, probe._cam)
            except Exception:
                device = cls._device_info(index, name)
            finally:
                # PyVCAM can raise during setup after acquiring a native handle.
                if probe._cam is not None and (probe._opened or probe._cam.is_open):
                    probe._opened = True
                    try:
                        probe.close()
                    except CameraError as exc:
                        raise CameraProbeCloseError(probe, exc) from exc
            cls.remember_device_info(device)
            devices.append(device)
        return devices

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

        names = _PyVCAMCamera.get_available_camera_names()
        if not 0 <= device_index < len(names):
            raise CameraError(f"Camera index {device_index} unavailable. Refresh devices.")
        if (selected is not None and selected.camera_name
                and names[device_index] != selected.camera_name):
            raise CameraError("Camera selection changed. Refresh devices.")
        self._camera_name = names[device_index]
        self._device_index = device_index

        try:
            self._cam = _PyVCAMCamera.select_camera(self._camera_name)
            self._cam.open()
            self._opened = True
            if selected is not None and selected.stable_id:
                selected.verify_identity("photometrics", self._cam.serial_no)
        except Exception as exc:
            if self._cam is not None and (self._opened or self._cam.is_open):
                self._opened = True
                self.close()
            if isinstance(exc, CameraIdentityError):
                # A reused PVCAM name must be selectable again after a fresh scan.
                self._identity_cache.pop(self._camera_name, None)
                raise
            raise CameraError(f"Failed to open camera '{names[device_index]}': {exc}") from exc

        # Read current hardware values for parameters not explicitly provided
        if exposure_us is None:
            try:
                self._exposure_us = self._cam.exp_time * 1000.0  # type: ignore  # ms → µs
            except Exception:
                self._exposure_us = 5000.0
        else:
            self._exposure_us = exposure_us

        try:
            if exposure_us is not None:
                self._apply_exposure()
            if gain is None:
                self.get_gain()
            else:
                self.set_gain(gain)
        except Exception:
            self.close()
            raise

    def close(self):
        """Disconnect from the camera."""
        if self._streaming or self._thread is not None or self._stop_error:
            self.stop_streaming()
        if self._cam and self._opened:
            try:
                self._cam.close()
            except Exception as exc:
                raise CameraError(f"PVCAM close failed: {exc}") from exc
        self._cam = None
        self._opened = False
        self._device_index = -1
        self._camera_name = ""

    # ==================================================================
    # Streaming
    # ==================================================================

    def start_streaming(self):
        """Begin continuous acquisition using sequence mode.

        Uses ``start_seq`` (multi-frame sequence) instead of
        ``start_live`` (circular buffer) because some PyVCAM /
        PVCAM driver combinations hang on ``start_live`` for
        sCMOS cameras.  Sequence mode with max frame count
        provides equivalent functionality for beam profiling.
        """
        self._check_start_allowed()
        if not self._opened or self._streaming:
            return
        self._exit = False
        self._streaming = True
        self._mark_stream_started()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def _finish_sequence(self):
        try:
            self._cam.finish()
        except Exception as exc:
            self._stop_error = f'PVCAM finish failed: {exc}'
            self._record_acquisition_error(self._stop_error)
            raise CameraStopError(self._stop_error) from exc
        self._stop_error = None

    def stop_streaming(self):
        """Join before touching the handle. A failed finish needs an explicit retry."""
        if not self._streaming and self._thread is None:
            if self._stop_error:
                self._finish_sequence()
            return
        self._exit = True
        self._join_acquisition_thread()
        if self._stop_error:
            raise CameraStopError(self._stop_error)

    # ==================================================================
    # Grab loop (internal)
    # ==================================================================

    def _grab_loop(self):
        """Continuous acquisition via repeated ``start_seq`` / ``poll_frame``.

        Uses sequence mode (not live mode) because ``start_live`` hangs
        on some sCMOS + PyVCAM combinations.  Each iteration starts a
        short sequence, polls frames until the exit flag is set or the
        sequence is exhausted, then restarts.
        """
        while not self._exit:
            try:
                # Start a sequence — 1000 frames per batch, then restart
                self._cam.start_seq(exp_time=self._to_pvcam_exp(),  # type: ignore
                                    num_frames=1000)
                # timeout = exposure_ms + 2000ms margin for readout
                poll_timeout = max(1000, self._to_pvcam_exp() + 2000)
                while not self._exit:
                    frame, _fps, fc = self._cam.poll_frame(  # type: ignore
                        timeout_ms=poll_timeout, oldestFrame=True)
                    if frame is not None:
                        data = frame['pixel_data']
                        if isinstance(data, list):
                            data = data[0]
                        self._publish_frame(
                            data.astype(np.float32),
                            {"frame_num": fc},
                            frame_count=fc,
                        )
            except Exception as exc:
                self._record_acquisition_error(exc)
                time.sleep(0.01)
            try:
                self._finish_sequence()
            except CameraStopError:
                # Never start a new sequence after an unconfirmed finish.
                return

    # ==================================================================
    # Exposure / gain
    # ==================================================================

    def set_exposure(self, exposure_us: float) -> float:
        """Set exposure and return the quantized hardware value in microseconds."""

        if self._cam is None or not self._opened:
            raise CameraError("cannot set exposure while camera is closed")
        previous_exposure = self._exposure_us
        self._exposure_us = float(exposure_us)
        try:
            return self._apply_exposure()
        except Exception:
            self._exposure_us = previous_exposure
            raise

    def get_exposure(self) -> Optional[float]:
        if self._cam is not None and self._opened:
            try:
                self._exposure_us = float(self._cam.exp_time) * 1000.0  # type: ignore
            except Exception:
                return None
        return self._exposure_us

    def set_gain(self, value: int | float) -> int:
        """Set a 1-based gain index and cache only verified hardware state."""
        if self._cam is None or not self._opened:
            raise CameraError("Cannot set gain while camera is closed")
        try:
            index = int(value)
            if index < 1 or index != value:
                raise ValueError("Gain index must be a positive integer")
            self._cam.gain = index
        except Exception as exc:
            raise CameraError(f"PVCAM gain write failed: {exc}") from exc
        actual = self.get_gain()
        if actual != index:
            raise CameraError(f"PVCAM gain index mismatch: requested {index}, got {actual}")
        return actual

    def get_gain(self) -> int:
        if self._cam is not None and self._opened:
            try:
                index = int(self._cam.gain)
                if index < 1:
                    raise ValueError(f"Invalid index {index}")
            except Exception as exc:
                raise CameraError(f"PVCAM gain readback failed: {exc}") from exc
            self._gain_index = index
        return self._gain_index

    def get_exposure_limits(self) -> "tuple[float, float]":
        """Return (min_us, max_us)."""
        if self._cam is None:
            return (10.0, 10_000_000.0)
        try:
            exp_min = self._cam.get_param(_const.PARAM_EXPOSURE_TIME,  # type: ignore
                                          _const.ATTR_MIN)  # type: ignore
            exp_max = self._cam.get_param(_const.PARAM_EXPOSURE_TIME,  # type: ignore
                                          _const.ATTR_MAX)  # type: ignore
            exp_min_us = self._pvcam_to_us(exp_min)
            exp_max_us = self._pvcam_to_us(exp_max)
            return (max(exp_min_us, 1.0), exp_max_us)
        except Exception:
            return (10.0, 10_000_000.0)

    def get_gain_info(self) -> dict:
        """Return gain metadata — integer index for PVCAM."""
        if self._cam is not None and self._opened:
            try:
                mi = self._cam.get_param(_const.PARAM_GAIN_INDEX,  # type: ignore
                                         _const.ATTR_MIN)  # type: ignore
                mx = self._cam.get_param(_const.PARAM_GAIN_INDEX,  # type: ignore
                                         _const.ATTR_MAX)  # type: ignore
            except Exception:
                mi, mx = 1, 4
        else:
            mi, mx = 1, 4
        return {
            "value": self.get_gain(), "min": mi, "max": mx,
            "step": 1, "label": "Gain Index", "unit": "",
        }

    # ---- exposure unit helpers --------------------------------------

    def _to_pvcam_exp(self) -> int:
        """Convert float microseconds to PVCAM integer exposure.

        PVCAM exposure is an integer whose unit depends on ``exp_res``
        (default: milliseconds).  We keep the default resolution to
        avoid touching EXP_RES which can trigger C-extension edge cases
        in some PyVCAM versions.
        """
        return max(1, int(self._exposure_us / 1000.0))

    def _pvcam_to_us(self, value: int) -> float:
        """Convert PVCAM integer exposure value (milliseconds) to microseconds."""
        return float(value) * 1000.0

    def _apply_exposure(self) -> float:
        """Set PVCAM exposure and return its quantized hardware value."""

        if self._cam is None or not self._opened:
            raise CameraError("cannot apply exposure while camera is closed")
        try:
            self._cam.exp_time = self._to_pvcam_exp()  # type: ignore
            actual = float(self._cam.exp_time) * 1000.0  # type: ignore
        except Exception as exc:
            raise CameraError(f"PVCAM exposure write failed: {exc}") from exc
        self._exposure_us = actual
        return actual

    # ==================================================================
    # Pixel format
    # ==================================================================

    def get_pixel_format(self) -> Optional[dict]:
        """Derive pixel format from current bit depth."""
        bd = self.get_bit_depth()
        if not bd:
            return None
        return {"value": 0, "symbolic": bit_depth_to_pixel_name(bd)}

    def set_pixel_format(self, _value_or_name) -> bool:
        """PVCAM does not allow direct pixel format setting.

        Bit depth changes through readout port / speed / gain selection.
        """
        raise NotImplementedError(
            "Cannot set pixel format directly on PVCAM cameras. "
            "Use set_readout_config() to change port/speed/gain, "
            "which determines the bit depth."
        )

    def get_supported_pixel_formats(self) -> list[dict]:
        """Return a single entry derived from bit_depth."""
        pf = self.get_pixel_format()
        return [pf] if pf else []

    # ==================================================================
    # Bit depth
    # ==================================================================

    def get_bit_depth(self) -> int:
        """Return current host-side bit depth."""
        if self._cam is not None and self._opened:
            try:
                return int(self._cam.bit_depth_host)  # type: ignore
            except Exception:
                pass
        return 0

    # ==================================================================
    # ROI
    # ==================================================================

    def get_roi(self) -> dict:
        """Return current ROI {width, height, offset_x, offset_y}."""
        if self._cam is None or not self._opened:
            return {"width": 0, "height": 0, "offset_x": 0, "offset_y": 0}
        try:
            roi = self._cam.rois[0]  # type: ignore
            return {
                "width": roi.shape[0],
                "height": roi.shape[1],
                "offset_x": roi.s1,
                "offset_y": roi.p1,
            }
        except Exception:
            return {"width": 0, "height": 0, "offset_x": 0, "offset_y": 0}

    def set_roi(self, x: int, y: int, width: int, height: int
                ) -> "tuple[int, int, int, int]":
        """Set ROI. PVCAM uses (s1, p1, w, h) which maps to (x, y, w, h)."""
        if self._cam is None or not self._opened:
            return x, y, width, height
        if self._streaming:
            raise CameraError("Cannot change ROI while streaming.")
        try:
            self._cam.reset_rois()  # type: ignore
            self._cam.set_roi(x, y, width, height)  # type: ignore
        except Exception as e:
            raise CameraError(f"set_roi failed: {e}") from e
        return x, y, width, height

    def get_sensor_size(self) -> "tuple[int, int]":
        """Return (width, height) of full sensor."""
        if self._cam is None or not self._opened:
            return (0, 0)
        try:
            sz = self._cam.sensor_size  # type: ignore
            return (int(sz[0]), int(sz[1]))
        except Exception:
            return (0, 0)

    def reset_roi(self):
        """Reset ROI to full sensor."""
        if self._cam is None or not self._opened:
            return
        try:
            self._cam.reset_rois()  # type: ignore
        except Exception:
            pass
        sw, sh = self.get_sensor_size()
        return 0, 0, sw, sh

    # ==================================================================
    # Readout config (sCMOS-specific)
    # ==================================================================

    def get_readout_config(self) -> dict:
        """Return current readout port / speed / gain / bit depth."""
        if self._cam is None or not self._opened:
            return {}
        try:
            port = self._cam.readout_port  # type: ignore
            spd = self._cam.speed  # type: ignore
            gn = self._cam.gain  # type: ignore
            return {
                "port": port,
                "speed_index": spd,
                "speed_name": self._cam.speed_name,  # type: ignore
                "gain_index": gn,
                "gain_name": self._cam.gain_name,  # type: ignore
                "bit_depth": self.get_bit_depth(),
                "pixel_time_ns": float(self._cam.pix_time),  # type: ignore
            }
        except Exception:
            return {}

    def set_readout_config(self, port=None, speed_index=None,
                           gain_index=None):
        """Change readout config. Order matters: port → speed → gain."""
        if self._cam is None or not self._opened:
            return
        try:
            if port is not None:
                self._cam.readout_port = port  # type: ignore
            if speed_index is not None:
                self._cam.speed = speed_index  # type: ignore
            if gain_index is not None:
                self.set_gain(gain_index)
        except Exception as e:
            raise CameraError(f"set_readout_config failed: {e}") from e

    def get_supported_readout_configs(self) -> list[dict]:
        """Return all available (port, speed, gain, bit_depth) combos."""
        if self._cam is None or not self._opened:
            return []
        try:
            table = self._cam.port_speed_gain_table  # type: ignore
        except Exception:
            return []

        configs = []
        for port_name, port_info in table.items():
            for speed_name, speed_info in port_info.items():
                if speed_name in ("port_value",):
                    continue
                for gain_name, gain_info in speed_info.items():
                    if gain_name in ("speed_index", "pixel_time", "gain_range"):
                        continue
                    configs.append({
                        "port": port_info.get("port_value", 0),
                        "port_name": port_name,
                        "speed_index": speed_info.get("speed_index", 0),
                        "speed_name": speed_name,
                        "pixel_time_ns": float(
                            speed_info.get("pixel_time", 0)),
                        "gain_index": gain_info.get("gain_index", 0),
                        "gain_name": gain_name,
                        "bit_depth": gain_info.get("bit_depth", 0),
                    })
        return configs

    # ==================================================================
    # Trigger
    # ==================================================================

    def set_trigger_mode(self, enabled: bool, source=None):
        """Enable/disable trigger via exposure mode.

        For PVCAM, trigger modes are part of the exposure mode enum.
        Simplest setup: TIMED_MODE = internal trigger (no external sync).
        """
        if self._cam is None or not self._opened:
            return
        if enabled:
            # If source is requested, map appropriately
            if source is not None:
                # External trigger via exp_mode
                self._cam.exp_mode = _const.TIMED_MODE  # type: ignore
        else:
            self._cam.exp_mode = _const.TIMED_MODE  # type: ignore

    def software_trigger(self):
        """Issue a software trigger."""
        if self._cam is not None and self._opened:
            try:
                self._cam.sw_trigger()  # type: ignore
            except Exception as e:
                raise CameraError(f"sw_trigger failed: {e}") from e

    # ==================================================================
    # Config save / load
    # ==================================================================

    def save_config(self, path: str) -> bool:
        """PVCAM does not support feature save to file."""
        return False

    def load_config(self, path: str) -> bool:
        """PVCAM does not support feature load from file."""
        return False

    # ==================================================================
    # Network
    # ==================================================================

    def get_network_info(self) -> dict:
        """PVCAM cameras use local interfaces — no network info."""
        return {}

    # ==================================================================
    # Status
    # ==================================================================

    def get_status(self) -> CameraStatus:
        """Query live camera status."""
        s = CameraStatus()
        if self._cam is None or not self._opened:
            return s

        s.is_connected = self._opened
        s.is_streaming = self._streaming

        # Device identity
        try:
            s.device_model = self._cam.get_param(_const.PARAM_PRODUCT_NAME)  # type: ignore
        except Exception:
            s.device_model = self._camera_name
        try:
            s.device_serial = self._cam.serial_no  # type: ignore
        except Exception:
            s.device_serial = ""
        try:
            s.firmware_version = self._cam.cam_fw  # type: ignore
        except Exception:
            s.firmware_version = ""

        # Sensor
        sw, sh = self.get_sensor_size()
        s.sensor_width = sw
        s.sensor_height = sh

        # ROI
        roi = self.get_roi()
        s.width = roi["width"]
        s.height = roi["height"]
        s.offset_x = roi["offset_x"]
        s.offset_y = roi["offset_y"]

        # Pixel format
        pf = self.get_pixel_format()
        s.pixel_format = pf["symbolic"] if pf else "Unknown"
        s.pixel_format_value = 0

        # Exposure / gain
        s.exposure_us = self._exposure_us
        s.gain_db = 0.0  # PVCAM doesn't use dB
        s.frame_rate = 0.0  # Will be filled by streaming if available

        # Acquisition mode
        s.acquisition_mode = "Live" if self._streaming else "Idle"

        # Trigger — PVCAM doesn't expose trigger mode as a simple string
        s.trigger_mode = "N/A"
        s.trigger_source = "N/A"

        # Transport
        try:
            enums = self._cam.read_enum(_const.PARAM_CAM_INTERFACE_TYPE)  # type: ignore
            itype = self._cam.get_param(_const.PARAM_CAM_INTERFACE_TYPE)  # type: ignore
            rev = {v: k for k, v in enums.items()}
            s.transport = rev.get(itype, f"Unknown({itype})")
        except Exception:
            s.transport = "Unknown"
        s.ip = ""
        s.packet_size = 0

        # Temperature
        try:
            s.temperature_c = float(self._cam.temp)  # type: ignore
        except Exception:
            s.temperature_c = 0.0

        # Multi-backend fields
        try:
            s.gain_name = self._cam.gain_name  # type: ignore
        except Exception:
            s.gain_name = ""
        s.gain_index = self.get_gain()

        rc = self.get_readout_config()
        if rc:
            s.readout_port = rc.get("port_name", "")
            s.speed_name = rc.get("speed_name", "")
            s.bit_depth = rc.get("bit_depth", 0)
            s.pixel_time_ns = rc.get("pixel_time_ns", 0.0)
        s.backend = "photometrics"

        return s

    def get_device_info(self) -> Optional[DeviceInfo]:
        """Return DeviceInfo for the currently connected camera."""
        if not self._opened or self._cam is None:
            return None
        return self._device_info(self._device_index, self._camera_name, self._cam)

    # ==================================================================
    # Frame rate
    # ==================================================================

    def set_frame_rate(self, fps: float) -> bool:
        """PVCAM does not support direct frame rate control.

        Frame rate is determined by exposure time + readout time.
        """
        return False

    def get_frame_rate(self) -> Optional[float]:
        """PVCAM doesn't expose a simple frame rate parameter."""
        return None

    # ==================================================================
    # Auto-exposure
    # ==================================================================

    def _get_auto_exposure_max_value(self) -> float:
        bit_depth = self.get_bit_depth()
        if bit_depth <= 0:
            return 255.0
        return float(max_value_for_bit_depth(bit_depth))

    def _grab_single_frame(
        self,
        timeout_ms: int,
        expected_exposure_us: float | None = None,
    ) -> np.ndarray:
        """Grab one frame via start_seq / poll_frame / finish."""

        if self._cam is None or not self._opened:
            raise CameraError("cannot capture while camera is closed")
        self._check_start_allowed()
        operation_error: Exception | None = None
        data: np.ndarray | None = None
        try:
            self._cam.start_seq(exp_time=self._to_pvcam_exp(),  # type: ignore
                                num_frames=1)
            frame, _fps, _fc = self._cam.poll_frame(  # type: ignore
                timeout_ms=timeout_ms)
            if frame is None:
                raise CameraError(
                    f"PVCAM poll_frame returned no frame after {timeout_ms} ms"
                )
            pixel_data = frame["pixel_data"]
            if isinstance(pixel_data, list):
                pixel_data = pixel_data[0]
            data = pixel_data.astype(np.float32)
        except Exception as exc:
            operation_error = exc
        finally:
            self._finish_sequence()

        if operation_error is not None:
            if isinstance(operation_error, CameraError):
                raise operation_error
            raise CameraError(
                f"PVCAM single-frame capture failed: {operation_error}"
            ) from operation_error
        if data is None:
            raise CameraError("PVCAM returned no pixel data")
        return data

    # ==================================================================
    # Thread management
    # ==================================================================



# ---------------------------------------------------------------------------
# Register backend
# ---------------------------------------------------------------------------

register_backend("photometrics", PhotometricsCamera)
