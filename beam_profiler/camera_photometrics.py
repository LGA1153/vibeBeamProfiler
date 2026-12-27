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

import logging
from numbers import Integral
import threading
import time
from typing import Callable, Literal, Optional

import numpy as np

from ._camera_base import (BaseCamera, DeviceInfo, CameraStatus,
                           CameraError, CameraIdentityError, CameraNotAvailable, CameraProbeCloseError,
                           CameraStopError, register_backend)
from .auto_exposure import auto_exposure_timeout_ms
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


_PVCAM_INITIALIZED = False
_SEQUENCE_PIXEL_BUDGET = 256 * 1024**2
# PARAM_EXPOSURE_TIME can be 64-bit, but PyVCAM's start_seq takes uns32.
_MAX_SEQUENCE_TICKS = (1 << 32) - 1
_POLL_SLICE_MS = 250


# ---------------------------------------------------------------------------
# PhotometricsCamera
# ---------------------------------------------------------------------------


class PhotometricsCamera(BaseCamera):
    """Manages a single Teledyne Photometrics camera for beam profiling."""

    controls = BaseCamera.controls | {'binning'}
    _identity_cache: dict[str, tuple[str, str, str, str]] = {}
    _exposure_unit_us = 1000  # Default for cameras without PARAM_EXP_RES
    _sequence_cleanup: Literal['abort', 'finish'] | None = None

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
        self._exposure_resolution_known = False
        self._exposure_initialized = False
        self._gain_index: int = 1

    # ==================================================================
    # SDK lifecycle (static)
    # ==================================================================

    @staticmethod
    def init_sdk():
        """Initialise the PVCAM driver."""
        global _PVCAM_INITIALIZED
        if _PVCAM_AVAILABLE and not _PVCAM_INITIALIZED:
            pvc.init_pvcam()  # type: ignore
            _PVCAM_INITIALIZED = True

    @staticmethod
    def finalize_sdk():
        """Unload the PVCAM driver."""
        global _PVCAM_INITIALIZED
        if _PVCAM_INITIALIZED:
            pvc.uninit_pvcam()  # type: ignore
            _PVCAM_INITIALIZED = False

    @staticmethod
    def get_sdk_version() -> str:
        """Return PVCAM driver version string."""
        if not _PVCAM_AVAILABLE:
            return "N/A"
        try:
            from pyvcam import __version__ as pv
        except ImportError:
            pv = "?"
        try:
            # PyVCAM returns the formatted version and needs no open camera.
            version = pvc.get_pvcam_version()
        except Exception:
            version = "unknown"
        return f"PVCAM {version} (PyVCAM {pv})"

    @staticmethod
    def is_sdk_available() -> bool:
        return _PVCAM_AVAILABLE

    # ==================================================================
    # Device enumeration
    # ==================================================================

    @classmethod
    def _device_info(cls, index: int, name: str, camera=None) -> DeviceInfo:
        """Cached names are selection hints only. Never use one to verify a handle."""
        if camera is None:
            model, serial, firmware, transport = cls._identity_cache.get(
                name, (name, "", "", "Unknown"))
        else:
            model, serial, firmware, transport = name, "", "", "Unknown"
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
        if device.identity_hint:
            return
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
        name = names[device_index]
        if selected is not None and selected.camera_name and name != selected.camera_name:
            raise CameraError("Camera selection changed. Refresh devices.")
        self._camera_name = name
        self._device_index = device_index

        try:
            self._cam = _PyVCAMCamera.select_camera(name)
            self._exposure_resolution_known = False
            self._exposure_initialized = False
            self._cam.open()
            self._opened = True
            self._reset_frame_source()
            if selected is not None and selected.stable_id:
                selected.verify_identity("photometrics", self._cam.serial_no)
        except Exception as exc:
            if isinstance(exc, CameraIdentityError):
                # Invalidate a reused name even if releasing the handle fails.
                self._identity_cache.pop(name, None)
            if self._cam is not None and (self._opened or self._cam.is_open):
                self._opened = True
                self.close()
            if isinstance(exc, CameraIdentityError):
                raise
            raise CameraError(f"Failed to open camera '{name}': {exc}") from exc

        try:
            if exposure_us is not None:
                self.set_exposure(exposure_us)
            elif self.get_exposure() is None:
                raise CameraError("PVCAM exposure readback failed")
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
        sCMOS cameras. A sequence allocates space for every frame up front.
        """
        self._check_start_allowed()
        if not self._opened or self._streaming:
            return
        roi = self.get_roi()
        frame_bytes = roi["width"] * roi["height"] * ((self.get_bit_depth() + 7) // 8)
        if frame_bytes <= 0:
            raise CameraError("Cannot determine PVCAM frame size")
        # PyVCAM 2.3.2 uses a 32-bit byte count for the entire sequence.
        batch = max(1, min(1000, _SEQUENCE_PIXEL_BUDGET // frame_bytes))
        worker = threading.Thread(target=self._grab_loop, args=(batch,), daemon=True)
        # Let the session confirm native startup before it adopts the source.
        self._start_sequence(batch)
        self._exit = False
        self._streaming = True
        self._mark_stream_started()
        self._thread = worker
        try:
            worker.start()
        except Exception:
            self._thread = None
            self._streaming = False
            self._finish_sequence()
            raise

    def _optional_integer(self, name: str) -> int | None:
        """Old cameras may lack a parameter. A failed read is not a default."""
        param = getattr(_const, name, None)
        if param is None:
            return None
        try:
            # PyVCAM check_param returns a Python bool for ATTR_AVAIL.
            if self._cam.check_param(param) is not True:
                return None
            value = self._cam.get_param(param)
        except Exception as exc:
            raise CameraError(f"Cannot read PVCAM {name}: {exc}") from exc
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise CameraError(f"Invalid PVCAM {name}: {value}")
        return int(value)

    def _check_host_encoding(self) -> None:
        # PVCAM can decompress a packed camera stream before delivery. PyVCAM
        # 2.3.2 views the host buffer as one integer per pixel based on depth.
        compression = self._optional_integer("PARAM_IMAGE_COMPRESSION_HOST")
        if compression is not None and compression != _const.PL_IMAGE_COMPRESSION_NONE:
            raise CameraError(f"Unsupported PVCAM host compression: {compression}")
        layout = self._optional_integer("PARAM_IMAGE_FORMAT_HOST")
        if layout is not None:
            depth = self.get_bit_depth()
            width = ((depth + 7) // 8) * 8
            if width not in (8, 16, 32) or layout not in (
                getattr(_const, f"PL_IMAGE_FORMAT_MONO{width}", None),
                getattr(_const, f"PL_IMAGE_FORMAT_BAYER{width}", None),
            ):
                raise CameraError(f"Unsupported PVCAM host image format {layout} at {depth} bits")

    def _start_sequence(self, batch: int) -> None:
        """Own the cleanup path even if setup fails before buffer allocation."""
        if self._sequence_cleanup is not None:
            raise CameraStopError("PVCAM sequence has not stopped")
        self._check_host_encoding()
        ticks = self._to_pvcam_exp()
        try:
            self._cam.start_seq(exp_time=ticks, num_frames=batch)
        except Exception as exc:
            self._sequence_cleanup = 'abort'
            self._finish_sequence()
            raise CameraError(f'PVCAM sequence start failed: {exc}') from exc
        self._sequence_cleanup = 'finish'

    def _require_idle(self) -> None:
        """SDK writes and single-frame grabs require a confirmed stop."""
        if self._cam is None or not self._opened:
            raise CameraError("PVCAM camera is closed")
        self._check_start_allowed()
        if self._streaming or self._thread is not None or self._sequence_cleanup:
            raise CameraError("PVCAM acquisition must stop first")

    def _finish_sequence(self):
        action = self._sequence_cleanup
        if action is None:
            return
        try:
            if action == 'abort':
                # In PyVCAM 2.3.2 Camera.abort() delegates to finish_seq,
                # which dereferences the sequence buffer even after a failed
                # setup. The native abort entry point needs only the handle.
                pvc.abort(self._cam.handle)
            else:
                self._cam.finish()
        except Exception as exc:
            self._stop_error = f'PVCAM {action} failed: {exc}'
            self._record_acquisition_error(self._stop_error)
            raise CameraStopError(self._stop_error) from exc
        self._sequence_cleanup = None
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

    @staticmethod
    def _frame_pixels(frame) -> np.ndarray:
        """A profiler frame must describe one complete two-dimensional ROI."""
        if frame is None:
            raise CameraError("PVCAM poll_frame returned no frame")
        headers = (frame.get("meta_data") or {}).get("roi_headers")
        if headers is not None:
            if len(headers) != 1:
                raise CameraError(f"Expected one PVCAM ROI header, received {len(headers)}")
            flags = headers[0].get("flags", 0)
            if flags & (_const.PL_MD_ROI_FLAG_INVALID | _const.PL_MD_ROI_FLAG_HEADER_ONLY):
                raise CameraError(f"Invalid or header-only PVCAM ROI flags: {flags:#x}")
        pixels = frame["pixel_data"]
        if isinstance(pixels, list):
            if len(pixels) != 1:
                raise CameraError(f"Expected one PVCAM ROI, received {len(pixels)}")
            pixels = pixels[0]
        if not isinstance(pixels, np.ndarray) or pixels.ndim != 2 or not pixels.size:
            raise CameraError("Invalid PVCAM ROI pixels")
        return pixels.astype(np.float32)

    def _poll_frame(self, timeout_ms: int, cancelled: Callable[[], bool]):
        """Wait for one frame, checking for Stop during long exposures."""
        while not cancelled():
            wait_ms = min(timeout_ms, _POLL_SLICE_MS)
            try:
                # Non-circular sequences keep the slot until finish. Check
                # metadata before making our single independent float32 copy.
                frame, _fps, number = self._cam.poll_frame(
                    timeout_ms=wait_ms, oldestFrame=True, copyData=False)
            except RuntimeError as exc:
                # PyVCAM 2.3.2 reports a poll timeout as RuntimeError and
                # leaves the sequence running. Other driver errors are fatal.
                if not str(exc).startswith("Frame timeout."):
                    raise
                timeout_ms -= wait_ms
                if timeout_ms <= 0 and not cancelled():
                    raise
            else:
                if cancelled():
                    return None
                return self._frame_pixels(frame), number
        return None

    def _grab_loop(self, batch: int = 1):
        """Continuous acquisition via repeated ``start_seq`` / ``poll_frame``.

        Uses sequence mode (not live mode) because ``start_live`` hangs
        on some sCMOS + PyVCAM combinations.  Each iteration starts a
        short sequence, polls frames until the exit flag is set or the
        sequence is exhausted, then restarts.
        """
        # A stop may arrive before the worker's first instruction. The
        # sequence started by start_streaming still has to be finished.
        while self._sequence_cleanup or not self._exit:
            if self._sequence_cleanup is None:
                try:
                    self._start_sequence(batch)
                except CameraStopError:
                    # The failed abort was already recorded by _finish_sequence.
                    return
                except CameraError as exc:
                    self._record_acquisition_error(exc)
                    return
            try:
                poll_timeout = auto_exposure_timeout_ms(self._exposure_us)
                # A non-circular sequence ends after exactly this many frames.
                # Another poll would wait for a timeout before each restart.
                for _ in range(batch):
                    received = self._poll_frame(poll_timeout, lambda: self._exit)
                    if self._exit:
                        break
                    pixels, fc = received
                    self._publish_frame(pixels, {"frame_num": fc}, frame_count=fc)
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
        """Set and verify the PyVCAM exposure used for the next sequence."""
        self._require_idle()
        previous = self._exposure_us, self._exposure_unit_us
        try:
            self._exposure_unit_us = self._read_exposure_unit()
            self._exposure_us = float(exposure_us)
            return self._apply_exposure()
        except Exception:
            self._exposure_us, self._exposure_unit_us = previous
            raise

    def get_exposure(self) -> Optional[float]:
        if self._cam is not None and self._opened and not self._streaming:
            previous_unit = self._exposure_unit_us
            try:
                # Timing parameters may be unavailable during a sequence.
                # Re-read them while idle, including after a readout change.
                self._exposure_unit_us = self._read_exposure_unit()
                # A fresh PyVCAM handle caches zero until exp_time is written.
                # Some cameras require more than one tick for start_seq.
                exposure = self._read_exposure_us(allow_unset=not self._exposure_initialized)
                minimum, maximum = self._exposure_limits(exposure)
                self._exposure_us = min(maximum, max(minimum, exposure))
                self._exposure_initialized = exposure > 0
            except Exception:
                self._exposure_unit_us = previous_unit
                return None
        return self._exposure_us

    def set_gain(self, value: int | float) -> int:
        """Set a 1-based gain index and cache only verified hardware state."""
        self._require_idle()
        try:
            index = int(value)
            if isinstance(value, bool) or index < 1 or index != value:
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
                index = self._cam.gain
                if not isinstance(index, Integral) or isinstance(index, bool) or index < 1:
                    raise ValueError(f"Invalid index {index}")
            except Exception as exc:
                raise CameraError(f"PVCAM gain readback failed: {exc}") from exc
            self._gain_index = int(index)
        return self._gain_index

    def get_exposure_limits(self) -> "tuple[float, float]":
        """Return (min_us, max_us)."""
        return self._exposure_limits(self._exposure_us)

    def _exposure_limits(self, current_us: float) -> tuple[float, float]:
        if self._cam is None:
            return (10.0, 10_000_000.0)
        # Either attribute can be unavailable after a readout change. Preserve
        # the other bound and never shorten a known exposure on a missing max.
        minimum = self._exposure_limit_us('ATTR_MIN')
        maximum = self._exposure_limit_us('ATTR_MAX')
        minimum = max(minimum or 0.0, self._exposure_unit_us)
        if maximum is None:
            maximum = max(10_000_000.0, current_us, minimum)
        maximum = min(maximum, self._pvcam_to_us(_MAX_SEQUENCE_TICKS))
        if not 0 < minimum <= maximum < float('inf'):
            raise CameraError("Invalid PVCAM exposure limits")
        return minimum, maximum

    def _optional_limit(self, parameter: str, attribute: str):
        """The driver may support only one of ATTR_MIN and ATTR_MAX."""
        try:
            return self._cam.get_param(getattr(_const, parameter), getattr(_const, attribute))
        except Exception:
            return None

    def _exposure_limit_us(self, attribute: str) -> float | None:
        value = self._optional_limit('PARAM_EXPOSURE_TIME', attribute)
        if value is None:
            return None
        try:
            ticks = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CameraError(f"Invalid PVCAM exposure limit {attribute}: {value}") from exc
        if isinstance(value, bool) or not ticks.is_integer() or ticks < 0:
            raise CameraError(f"Invalid PVCAM exposure limit {attribute}: {value}")
        return self._pvcam_to_us(int(ticks))

    def get_gain_info(self) -> dict:
        """Return gain metadata — integer index for PVCAM."""
        current = self.get_gain()
        mi, mx = 1, max(4, current)
        if self._cam is not None and self._opened:
            lower = self._optional_limit('PARAM_GAIN_INDEX', 'ATTR_MIN')
            upper = self._optional_limit('PARAM_GAIN_INDEX', 'ATTR_MAX')
            if isinstance(lower, Integral) and not isinstance(lower, bool) and 1 <= lower <= current:
                mi = int(lower)
            if isinstance(upper, Integral) and not isinstance(upper, bool) and current <= upper:
                mx = int(upper)
        return {
            "value": current, "min": mi, "max": mx,
            "step": 1, "label": "Gain Index", "unit": "",
        }

    # ---- exposure unit helpers --------------------------------------

    def _read_exposure_unit(self) -> int:
        """Read the existing resolution. Do not write EXP_RES."""
        try:
            resolution = self._cam.exp_res
        except AttributeError as exc:
            # Legacy cameras can lack EXP_RES. A disappearing property on a
            # handle that exposed it is a failed read, not a unit change.
            if self._exposure_resolution_known:
                raise CameraError("PVCAM exposure resolution unavailable") from exc
            return 1000
        units = {_const.EXP_RES_ONE_MICROSEC: 1, _const.EXP_RES_ONE_MILLISEC: 1000,
                 _const.EXP_RES_ONE_SEC: 1_000_000}
        if isinstance(resolution, bool) or resolution not in units:
            raise CameraError(f"Unknown PVCAM exposure resolution: {resolution}")
        self._exposure_resolution_known = True
        return units[resolution]

    def _to_pvcam_exp(self) -> int:
        """Convert microseconds to whole ticks at the camera's resolution."""
        ticks = self._exposure_us / self._exposure_unit_us
        if not 0 < ticks < _MAX_SEQUENCE_TICKS + 1:
            raise CameraError(f"Invalid PVCAM sequence exposure: {ticks} ticks")
        return max(1, int(ticks))

    def _pvcam_to_us(self, value: int) -> float:
        """Convert PVCAM exposure ticks to microseconds."""
        return float(value) * self._exposure_unit_us

    def _read_exposure_us(self, *, allow_unset: bool = False) -> float:
        """Only a fresh PyVCAM handle can report zero as an unset tick count."""
        ticks = self._cam.exp_time
        if (not isinstance(ticks, Integral) or isinstance(ticks, bool)
                or not (0 if allow_unset else 1) <= ticks <= _MAX_SEQUENCE_TICKS):
            raise CameraError(f"Invalid PVCAM exposure ticks: {ticks}")
        return self._pvcam_to_us(int(ticks))

    def _apply_exposure(self) -> float:
        """Set PVCAM exposure and return its quantized hardware value."""

        if self._cam is None or not self._opened:
            raise CameraError("cannot apply exposure while camera is closed")
        try:
            self._cam.exp_time = self._to_pvcam_exp()  # type: ignore
            actual = self._read_exposure_us()
        except Exception as exc:
            raise CameraError(f"PVCAM exposure write failed: {exc}") from exc
        self._exposure_us = actual
        self._exposure_initialized = True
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
                depth = self._cam.bit_depth_host
                if isinstance(depth, Integral) and not isinstance(depth, bool) and depth > 0:
                    return int(depth)
            except Exception:
                pass
        return 0

    # ==================================================================
    # ROI
    # ==================================================================

    def get_supported_binning(self) -> tuple[int, ...]:
        if not self.is_open:
            return ()
        pairs = getattr(self._cam, 'binnings', ())
        if pairs is None:
            # PyVCAM uses None for arbitrary integer binning.
            pairs = ((1, 1), (2, 2), (4, 4))
        limit = min(self._cam.sensor_size)
        return tuple(sorted({int(x) for x, y in pairs if x == y and 0 < x <= limit}))

    def _write_binning(self, factors):
        self._require_idle()
        self._cam.binning = factors

    def get_binning(self) -> tuple[int, int]:
        regions = self._cam.rois
        if len(regions) != 1:
            raise CameraError("PVCAM requires a single ROI")
        factors = getattr(regions[0], "sbin", 1), getattr(regions[0], "pbin", 1)
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for n in factors):
            raise CameraError(f"Invalid PVCAM binning: {factors}")
        return int(factors[0]), int(factors[1])

    def get_roi(self) -> dict:
        """Report size and origin in the same output pixels as the image."""
        if self._cam is None or not self._opened:
            return {"width": 0, "height": 0, "offset_x": 0, "offset_y": 0}
        try:
            bx, by = self.get_binning()
            roi = self._cam.rois[0]  # type: ignore
            # PyVCAM bins shape but leaves s1 and p1 in native pixels.
            if roi.s1 % bx or roi.p1 % by:
                raise CameraError("PVCAM ROI origin is not aligned with binning")
            return {
                "width": roi.shape[0],
                "height": roi.shape[1],
                "offset_x": roi.s1 // bx,
                "offset_y": roi.p1 // by,
            }
        except CameraError:
            raise
        except Exception:
            return {"width": 0, "height": 0, "offset_x": 0, "offset_y": 0}

    def set_roi(self, x: int, y: int, width: int, height: int
                ) -> "tuple[int, int, int, int]":
        """Set the ROI in output pixels, preserving the current binning."""
        return self._apply_roi((x, y, width, height))

    def reset_roi(self):
        """Restore the full sensor at the current binning."""
        return self._apply_roi(None)

    def _apply_roi(self, requested: tuple[int, int, int, int] | None):
        self._require_idle()
        sw, sh = self.get_sensor_size()
        if not sw or not sh:
            raise CameraError("Cannot change ROI without sensor dimensions")
        target = requested or (0, 0, sw, sh)
        if any(not isinstance(n, Integral) or isinstance(n, bool) for n in target):
            raise CameraError(f"Invalid ROI {target}")
        x, y, width, height = map(int, target)
        if x < 0 or y < 0 or width < 1 or height < 1 or x + width > sw or y + height > sh:
            raise CameraError(f"Invalid ROI {target} for sensor {sw}x{sh}")
        bx, by = self.get_binning()
        try:
            self._cam.reset_rois()  # type: ignore
            # reset_rois restores the default region, which can have different
            # binning from a crop. set_roi takes native sensor coordinates.
            if self.get_binning() != (bx, by):
                self._cam.binning = (bx, by)
            if requested is not None or (sw * bx, sh * by) != tuple(self._cam.sensor_size):
                self._cam.set_roi(x * bx, y * by, width * bx, height * by)
        except Exception as exc:
            raise CameraError(f"PVCAM ROI change failed: {exc}") from exc
        if self.get_binning() != (bx, by):
            raise CameraError("PVCAM binning changed during ROI update")
        roi = self.get_roi()
        actual = roi["offset_x"], roi["offset_y"], roi["width"], roi["height"]
        if actual != target:
            raise CameraError(f"PVCAM ROI readback mismatch: requested {target}, got {actual}")
        return actual

    def get_pixel_pitch_um(self):
        # DIST is centre-to-centre spacing in nm. SIZE measures the active area.
        x = self._optional_integer("PARAM_PIX_SER_DIST")
        y = self._optional_integer("PARAM_PIX_PAR_DIST")
        if x is not None and y is not None:
            return x / 1000, y / 1000
        return None

    def get_sensor_size(self) -> "tuple[int, int]":
        """Return full sensor dimensions in output pixels."""
        if self._cam is None or not self._opened:
            return (0, 0)
        try:
            sz = self._cam.sensor_size  # type: ignore
            bx, by = self.get_binning()
            return int(sz[0]) // bx, int(sz[1]) // by
        except CameraError:
            raise
        except Exception:
            return (0, 0)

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
        except Exception:
            return {}
        config = {"port": port, "speed_index": spd, "gain_index": gn,
                  "bit_depth": self.get_bit_depth()}
        # Optional labels and pixel timing must not erase verified indices.
        try:
            config["port_name"] = self._cam.readout_ports[port]
        except Exception:
            pass
        for field in ("speed_name", "gain_name"):
            try:
                config[field] = getattr(self._cam, field)
            except Exception:
                pass
        try:
            config["pixel_time_ns"] = float(self._cam.pix_time)
        except Exception:
            pass
        return config

    def set_readout_config(self, port=None, speed_index=None,
                           gain_index=None):
        """Change readout config. Order matters: port → speed → gain."""
        self._require_idle()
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
        if not isinstance(table, dict):
            return []

        configs = []
        for port_name, port_info in table.items():
            if not isinstance(port_info, dict) or 'port_value' not in port_info:
                continue
            for speed_name, speed_info in port_info.items():
                if not isinstance(speed_info, dict) or 'speed_index' not in speed_info:
                    continue
                for gain_name, gain_info in speed_info.items():
                    if not isinstance(gain_info, dict) or 'gain_index' not in gain_info:
                        continue
                    configs.append({
                        "port": port_info["port_value"],
                        "port_name": port_name,
                        "speed_index": speed_info["speed_index"],
                        "speed_name": speed_name,
                        "pixel_time_ns": speed_info.get("pixel_time"),
                        "gain_index": gain_info["gain_index"],
                        "gain_name": gain_name,
                        "bit_depth": gain_info.get("bit_depth"),
                    })
        return configs

    # ==================================================================
    # Trigger
    # ==================================================================

    @staticmethod
    def _trigger_modes(enabled: bool) -> tuple[int, ...]:
        names = (
            "STROBED_MODE", "BULB_MODE", "TRIGGER_FIRST_MODE",
            "EXT_TRIG_TRIG_FIRST", "EXT_TRIG_EDGE_RISING", "EXT_TRIG_LEVEL",
            "EXT_TRIG_SOFTWARE_FIRST", "EXT_TRIG_SOFTWARE_EDGE",
            "EXT_TRIG_LEVEL_OVERLAP", "EXT_TRIG_LEVEL_PULSED",
        ) if enabled else ("TIMED_MODE", "EXT_TRIG_INTERNAL")
        return tuple(getattr(_const, name) for name in names if hasattr(_const, name))

    def set_trigger_mode(self, enabled: bool, source=None):
        """Enable an explicit PyVCAM exposure mode, or select internal timing."""
        self._require_idle()
        try:
            advertised = self._cam.exp_modes
            allowed = [mode for mode in self._trigger_modes(enabled) if mode in advertised.values()]
            if enabled:
                mode = advertised.get(source) if isinstance(source, str) else source
            else:
                mode = allowed[0] if allowed else None
            # PyVCAM caches the requested mode before checking the enum.
            if isinstance(mode, bool) or not isinstance(mode, Integral) or mode not in allowed:
                raise ValueError(f"Unsupported PVCAM trigger mode: {source!r}")
            self._cam.exp_mode = int(mode)
            actual = self._cam.exp_mode
        except Exception as exc:
            raise CameraError(f"PVCAM trigger change failed: {exc}") from exc
        if actual != mode:
            raise CameraError(f"PVCAM trigger mismatch: requested {mode}, got {actual}")

    def software_trigger(self):
        """Issue a software trigger."""
        if self._cam is None or not self._opened:
            raise CameraError("PVCAM camera is closed")
        self._check_start_allowed()
        try:
            self._cam.sw_trigger()
        except Exception as exc:
            raise CameraError(f"sw_trigger failed: {exc}") from exc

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
        if s.width and s.height:
            s.binning = self.get_binning()

        # Pixel format
        s.bit_depth = self.get_bit_depth()
        s.pixel_format = bit_depth_to_pixel_name(s.bit_depth) if s.bit_depth else "Unknown"
        s.pixel_format_value = 0

        # Exposure / gain
        exposure = self.get_exposure()
        if exposure is None:
            raise CameraError("PVCAM exposure readback failed")
        s.exposure_us = exposure
        s.gain_db = 0.0  # PVCAM doesn't use dB
        s.frame_rate = 0.0  # Will be filled by streaming if available

        # Acquisition mode
        s.acquisition_mode = "Live" if self._streaming else "Idle"

        s.trigger_mode = s.trigger_source = "N/A"
        try:
            mode = self._cam.exp_mode
            if mode in self._trigger_modes(False):
                s.trigger_mode = "Off"
            elif mode in self._trigger_modes(True):
                s.trigger_mode = "On"
            s.trigger_source = next(k for k, v in self._cam.exp_modes.items() if v == mode)
        except Exception:
            pass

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
            s.temperature_c = None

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
            raise CameraError("Cannot read PVCAM bit depth for automatic exposure")
        return float(max_value_for_bit_depth(bit_depth))

    def _get_auto_exposure_step_us(self) -> float:
        return self._exposure_unit_us

    def _grab_single_frame(
        self,
        timeout_ms: int,
        expected_exposure_us: float | None = None,
        *,
        cancel: threading.Event | None = None,
    ) -> np.ndarray:
        """Grab one frame via start_seq / poll_frame / finish."""

        self._require_idle()
        self._start_sequence(1)
        try:
            received = self._poll_frame(timeout_ms, lambda: cancel is not None and cancel.is_set())
            if received is None or (cancel is not None and cancel.is_set()):
                raise CameraError("PVCAM capture cancelled")
            pixels, _number = received
            return pixels
        except CameraError:
            raise
        except Exception as exc:
            raise CameraError(f"PVCAM single-frame capture failed: {exc}") from exc
        finally:
            self._finish_sequence()


# ---------------------------------------------------------------------------
# Register backend
# ---------------------------------------------------------------------------

register_backend("photometrics", PhotometricsCamera)
