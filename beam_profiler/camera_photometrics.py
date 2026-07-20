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
import os
import sys
import threading
import time
from typing import Optional

import numpy as np

from ._camera_base import (BaseCamera, DeviceInfo, CameraStatus,
                           CameraError, CameraNotAvailable, register_backend)
from .utils import max_value_for_bit_depth, bit_depth_to_pixel_name

# ---------------------------------------------------------------------------
# SDK import
# ---------------------------------------------------------------------------

try:
    from pyvcam import pvc
    from pyvcam.camera import Camera as _PyVCAMCamera
    from pyvcam import constants as _const
    _PVCAM_AVAILABLE = True
except ImportError:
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

    @staticmethod
    def enumerate_devices() -> list[DeviceInfo]:
        """Enumerate all connected PVCAM cameras.

        Briefly opens each camera to read the real product name,
        serial, and firmware, then closes immediately.
        """
        if not _PVCAM_AVAILABLE:
            return []

        PhotometricsCamera.init_sdk()
        names = _PyVCAMCamera.get_available_camera_names()
        devices = []
        for i, name in enumerate(names):
            cached = PhotometricsCamera._identity_cache.get(name)
            model, serial, fw, transport_name = cached or (
                name, "", "", "Unknown")
            manufacturer = "Teledyne Photometrics"
            # Briefly open to read real identity
            try:
                tmp = _PyVCAMCamera.select_camera(name)
                tmp.open()
                try:
                    model = tmp.get_param(_const.PARAM_PRODUCT_NAME)
                except Exception:
                    pass
                try:
                    serial = tmp.serial_no
                except Exception:
                    pass
                try:
                    fw = tmp.cam_fw
                except Exception:
                    pass
                try:
                    if tmp.check_param(_const.PARAM_CAM_INTERFACE_TYPE):
                        enums = tmp.read_enum(_const.PARAM_CAM_INTERFACE_TYPE)
                        itype = tmp.get_param(_const.PARAM_CAM_INTERFACE_TYPE)
                        # read_enum returns {name: value}; reverse to look up
                        rev = {v: k for k, v in enums.items()}
                        transport_name = rev.get(itype, f"Unknown({itype})")
                except Exception:
                    pass
                tmp.close()
                PhotometricsCamera._identity_cache[name] = (
                    str(model), str(serial), str(fw), str(transport_name))
            except Exception:
                pass

            d = DeviceInfo(
                index=i,
                transport=0,
                transport_name=transport_name,
                model=model,
                serial=serial,
                user_id="",
                ip="N/A",
                subnet_mask="N/A",
                gateway="N/A",
                mac="N/A",
                firmware_version=fw,
                device_version="",
                manufacturer=manufacturer,
                backend="photometrics",
            )
            devices.append(d)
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

        names = _PyVCAMCamera.get_available_camera_names()
        if device_index >= len(names):
            raise CameraError(
                f"Device index {device_index} out of range "
                f"(found {len(names)} cameras)"
            )

        self._camera_name = names[device_index]
        self._device_index = device_index

        try:
            self._cam = _PyVCAMCamera.select_camera(self._camera_name)
            self._cam.open()
        except Exception as e:
            raise CameraError(
                f"Failed to open camera '{self._camera_name}': {e}"
            ) from e

        self._opened = True

        # Read current hardware values for parameters not explicitly provided
        if exposure_us is None:
            try:
                self._exposure_us = self._cam.exp_time * 1000.0  # type: ignore  # ms → µs
            except Exception:
                self._exposure_us = 5000.0
        else:
            self._exposure_us = exposure_us

        if gain is None:
            try:
                self._gain_index = self._cam.gain  # type: ignore
            except Exception:
                self._gain_index = 1
        else:
            self._gain_index = int(gain) if gain >= 1 else 1

        # Only apply if user passed explicit values (otherwise keep hardware state)
        if exposure_us is not None:
            self._apply_exposure()
        if gain is not None:
            try:
                self._cam.gain = self._gain_index  # type: ignore
            except Exception:
                pass

    def close(self):
        """Disconnect from the camera."""
        if self._streaming:
            self.stop_streaming()
        if self._cam and self._opened:
            try:
                self._cam.close()
            except Exception:
                pass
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
        if not self._opened or self._streaming:
            return
        self._exit = False
        self._streaming = True
        self._mark_stream_started()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def stop_streaming(self):
        """Stop acquisition and join the grab thread."""
        if not self._streaming:
            return
        self._exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        if self._cam is not None:
            try:
                self._cam.finish()  # type: ignore
            except Exception:
                pass
        self._streaming = False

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
                self._cam.finish()  # type: ignore
            except Exception as exc:
                self._record_acquisition_error(exc)
                try:
                    self._cam.finish()  # type: ignore
                except Exception:
                    pass
                time.sleep(0.01)

    # ==================================================================
    # Exposure / gain
    # ==================================================================

    def set_exposure(self, exposure_us: float):
        """Set exposure in microseconds (converted to PVCAM int units)."""
        self._exposure_us = exposure_us
        self._apply_exposure()

    def get_exposure(self) -> Optional[float]:
        return self._exposure_us

    def set_gain(self, value):
        """Set gain index (integer, 1-based)."""
        self._gain_index = int(value)
        if self._cam is not None and self._opened:
            try:
                self._cam.gain = self._gain_index  # type: ignore
            except Exception:
                pass

    def get_gain(self) -> int:
        if self._cam is not None and self._opened:
            try:
                self._gain_index = self._cam.gain  # type: ignore
            except Exception:
                pass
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
            "value": self._gain_index, "min": mi, "max": mx,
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

    def _apply_exposure(self):
        """Set the PVCAM exposure from the cached microsecond value."""
        if self._cam is None or not self._opened:
            return
        try:
            self._cam.exp_time = self._to_pvcam_exp()  # type: ignore
        except Exception:
            pass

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
                self._cam.gain = gain_index  # type: ignore
                self._gain_index = gain_index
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
        s.gain_index = self._gain_index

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
        devices = self.enumerate_devices()
        for d in devices:
            if d.index == self._device_index:
                return d
        return None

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

    def auto_exposure(self, target_pct: float = 0.9,
                      max_iters: int = 12) -> float:
        """Adjust exposure via single-frame sequence grabs."""
        was_streaming = self._streaming
        if was_streaming:
            self.stop_streaming()
            time.sleep(0.2)

        try:
            exp = self.get_exposure()
            if exp is None:
                return 0.0
            exp_min, exp_max = self.get_exposure_limits()
            bit_depth = self.get_bit_depth()
            max_val = float(max_value_for_bit_depth(bit_depth)) if bit_depth else 255.0
            target = target_pct * max_val

            for _ in range(max_iters):
                frame = self._grab_single_frame()
                if frame is None:
                    break
                peak = float(frame.max())

                if 0.85 * target <= peak <= 0.98 * target:
                    break
                if exp <= exp_min and peak > target:
                    exp = exp_min
                    break
                if exp >= exp_max and peak < target:
                    exp = exp_max
                    break

                if peak >= 0.98 * max_val:
                    sat_frac = float(np.sum(frame >= 0.98 * max_val)) / frame.size
                    if sat_frac > 0.01:
                        factor = 0.2
                    elif sat_frac > 0.001:
                        factor = 0.4
                    else:
                        factor = 0.7
                    new_exp = exp * factor
                else:
                    peak_safe = max(peak, 1.0)
                    new_exp = exp * target / peak_safe
                    new_exp = min(new_exp, exp * 50.0)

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

    def _grab_single_frame(self, timeout_ms: int = 1000
                           ) -> Optional[np.ndarray]:
        """Grab one frame via start_seq / poll_frame / finish.

        Returns float32 numpy array (H, W) or None.
        """
        if self._cam is None or not self._opened:
            return None
        try:
            self._cam.start_seq(exp_time=self._to_pvcam_exp(),  # type: ignore
                                num_frames=1)
            frame, _fps, _fc = self._cam.poll_frame(  # type: ignore
                timeout_ms=timeout_ms)
            if frame is None:
                return None
            data = frame['pixel_data']
            if isinstance(data, list):
                data = data[0]
            self._cam.finish()  # type: ignore
            return data.astype(np.float32)
        except Exception:
            try:
                self._cam.finish()  # type: ignore
            except Exception:
                pass
            return None

    # ==================================================================
    # Thread management
    # ==================================================================

    @staticmethod
    def _force_stop_thread(thread: threading.Thread):
        """Raise SystemExit in *thread* to unblock it."""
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


# ---------------------------------------------------------------------------
# Register backend
# ---------------------------------------------------------------------------

register_backend("photometrics", PhotometricsCamera)
