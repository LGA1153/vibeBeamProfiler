"""Camera abstraction layer — shared base class, dataclasses, and factory.

Defines the public interface that every camera backend must implement.
Provides shared frame-buffer infrastructure (thread-safe, lock-protected)
so backends only need to implement SDK-specific lifecycle and acquisition.

Usage:
    from beam_profiler._camera_base import (BaseCamera, DeviceInfo,
        CameraStatus, AcquisitionHealth, CameraError, CameraNotAvailable,
        register_backend, get_camera_class, available_backends,
        enumerate_all_devices, enumerate_all_devices_with_errors)
"""

from collections import Counter
from dataclasses import dataclass, field, replace
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ._file_output import staged_output
from .auto_exposure import (
    AutoExposureResult,
    AutoExposureStatus,
    run_auto_exposure,
)


# ============================================================================
# Dataclasses
# ============================================================================


def frame_interval_seconds(exposure_us: float, frame_rate: float | None = None) -> float:
    """Allow for a slower readout or frame-rate limit even at short exposures."""
    exposure = max(0.0, exposure_us / 1_000_000.0)
    if frame_rate and frame_rate > 0 and math.isfinite(frame_rate):
        interval = 1.0 / frame_rate
        # Reject unusable SDK rates before passing a timeout to Condition.wait.
        if 2.0 * interval + 2.0 <= threading.TIMEOUT_MAX:
            return max(exposure, interval)
    return exposure


def _stable_camera_id(backend: str, serial: str, mac: str) -> str | None:
    serial = (serial or "").strip()
    if serial and serial.upper() not in {"N/A", "UNKNOWN", "NONE"}:
        return f"{backend}:serial:{serial}"

    mac = (mac or "").strip().lower().replace("-", ":")
    if re.fullmatch(r"[0-9a-f]{12}|(?:[0-9a-f]{2}:){5}[0-9a-f]{2}", mac):
        compact = mac.replace(":", "")
        if compact not in {"0" * 12, "f" * 12}:
            return f"{backend}:mac:{bytes.fromhex(compact).hex(':')}"
    return None


@dataclass
class DeviceInfo:
    """Full information about one discovered camera.

    The ``backend`` field identifies which SDK discovered this device.
    An alternative route is valid only for this enumeration, never persisted.
    """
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
    backend: str = ""
    camera_name: str = ""  # Backend selection key, not a physical identity
    identity_hint: bool = False  # A cached name-to-serial mapping cannot authorize recovery.
    fallback: Optional["DeviceInfo"] = field(default=None, repr=False)

    @property
    def stable_id(self) -> Optional[str]:
        """Return a stable physical-device identity when one is available.

        Enumeration indices are intentionally excluded because they may change
        after a USB/GigE device is unplugged and reconnected.  Serial numbers
        are preferred; a non-placeholder MAC address is used as a fallback.
        """
        return _stable_camera_id(self.backend, self.serial, self.mac)

    @property
    def mac_id(self) -> Optional[str]:
        return _stable_camera_id(self.backend, "", self.mac)

    def matches_identity(self, identity: str | None) -> bool:
        """Match the recorded field, even if a later scan reports both fields."""
        return bool(identity and (identity == self.stable_id or identity == self.mac_id))

    def verify_identity(self, backend: str, serial: str, mac: str = ""):
        """A missing readback cannot confirm a previously known identity."""
        expected = self.stable_id
        observed = _stable_camera_id(backend, "" if expected == self.mac_id else serial, mac)
        if expected and observed != expected:
            logging.getLogger(__name__).warning(
                'Identity mismatch: expected=%s, observed=%s', expected, observed)
            raise CameraIdentityError("Camera identity changed or unavailable. Refresh devices.")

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
    """Live status snapshot of a connected camera.

    Fields that are not applicable to a particular backend are left at
    their default (empty string / zero).
    """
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
    gain_db: float = 0.0          # Legacy field for numeric gain in device units
    frame_rate: float = 0.0
    acquisition_mode: str = ""
    trigger_mode: str = ""
    trigger_source: str = ""
    # Network (GigE)
    transport: str = ""
    ip: str = ""
    packet_size: int = 0
    # Temperature
    temperature_c: float | None = None
    # Multi-backend additions
    gain_name: str = ""            # "Gain 1" (PVCAM) / "Gain" (MVS)
    gain_index: int = 0            # integer gain index (PVCAM only)
    readout_port: str = ""         # "Port 0" / "" (MVS)
    speed_name: str = ""           # "100MHz" / "" (MVS)
    bit_depth: int = 0             # native sensor bit depth (12, 16 …)
    pixel_time_ns: float = 0.0     # pixel readout time in nanoseconds
    backend: str = ""              # Registered camera backend
    # Connection state
    is_connected: bool = False
    is_streaming: bool = False
    # Horizontal and vertical settings that change the sensor pixels at a given ROI index.
    binning: tuple[int, int] = (1, 1)
    decimation: tuple[int, int] = (1, 1)
    reverse: tuple[bool, bool] = (False, False)
    exposure_known: bool = True
    gain_known: bool = True
    gain_unit: str = ""

    @property
    def gain_value(self) -> int | float:
        """Value accepted by this camera's set_gain (PVCAM index or device gain)."""
        return self.gain_index if self.backend == "photometrics" else self.gain_db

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
            f"  ROI:        {self.width} x {self.height} "
            f"@ ({self.offset_x}, {self.offset_y})",
            f"  Pixel fmt:  {self.pixel_format}",
            f"  Exposure:   {self.exposure_us:.1f} us" if self.exposure_known else "  Exposure:   N/A",
        ]
        if self.backend == "photometrics" and self.gain_index:
            lines.append(f"  Gain index: {self.gain_index}")
        elif self.backend == "gentl" and self.gain_known and self.is_connected:
            lines.append(f"  Gain:       {self.gain_db:g}")
        elif self.gain_db or (self.backend == "hikvision" and self.is_connected):
            lines.append(f"  Gain:       {self.gain_db:.2f} {self.gain_unit}".rstrip())
        if self.gain_name:
            lines.append(f"  Gain name:  {self.gain_name}")
        if self.bit_depth:
            lines.append(f"  Bit depth:  {self.bit_depth}-bit")
        lines.append(f"  Frame rate: {self.frame_rate:.1f} fps")
        lines.append(f"  Trigger:    {self.trigger_mode}  "
                     f"source={self.trigger_source}")
        if self.temperature_c is not None and math.isfinite(self.temperature_c):
            lines.append(f"  Temp:       {self.temperature_c:.1f} C")
        return "\n".join(lines)


@dataclass(frozen=True)
class FrameSnapshot:
    """Owned pixels and metadata from one publication; token is camera-local.

    Consumers must also track manager/connection identity. SDK frame numbers are
    metadata only: they can repeat or restart. Published arrays must not be
    modified by the producer after _publish_frame returns.
    """

    frame: np.ndarray
    metadata: dict
    acquisition_generation: int
    sequence: int
    timestamp: float

    @property
    def token(self) -> tuple[int, int]:
        return self.acquisition_generation, self.sequence


@dataclass(frozen=True)
class AcquisitionHealth:
    """Thread-safe snapshot of a camera's acquisition health."""

    is_open: bool
    is_streaming: bool
    thread_alive: bool
    stream_started_time: Optional[float]
    last_frame_time: Optional[float]
    last_error: Optional[str]
    last_error_time: Optional[float]
    consecutive_errors: int


# ============================================================================
# Exceptions
# ============================================================================


class CameraError(Exception):
    """A camera operation failed."""


class CameraNotAvailable(CameraError):
    """SDK not installed or no camera connected."""


class CameraIdentityError(CameraError):
    """Do not retry an open when the physical identity cannot be confirmed."""


class CameraStopError(CameraError):
    """Acquisition termination was not confirmed; keep hardware ownership."""


class CameraProbeCloseError(CameraStopError):
    """Enumeration left a handle open. The session must take ownership."""

    def __init__(self, manager: "BaseCamera", cause: Exception):
        super().__init__(f"Camera scan could not release the device: {cause}")
        self.manager = manager


# ============================================================================
# BaseCamera
# ============================================================================


class BaseCamera:
    """Abstract camera interface for beam profiling.

    Provides thread-safe frame buffering.  Subclasses implement
    SDK-specific lifecycle, acquisition, and parameter access.

    Every method that **must** be overridden raises ``NotImplementedError``
    by default.  Methods with a reasonable default implementation
    (e.g. ``get_latest_frame``, ``capture_dark_frame``, ``save_image``)
    are provided in the base class and may be overridden if the backend
    can do something more efficient.
    """

    controls = frozenset({'exposure', 'gain', 'roi', 'format', 'auto_exposure', 'readout'})

    # ---- shared frame-buffer infrastructure -------------------------

    def __init__(self):
        self._lock = threading.Lock()
        self._frame_condition = threading.Condition(self._lock)
        self._acquisition_generation = 0
        self._publication_sequence = 0
        self._expected_frame_shape: tuple[int, int] | None = None
        self._expected_pixel_type = 0
        self._expected_exposure_us: float | None = None
        self._expected_frame_rate: float | None = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_info: Optional[dict] = None
        self._frame_count: int = 0
        self._last_timed_sequence = 0

        self._thread: Optional[threading.Thread] = None
        self._opened: bool = False
        self._streaming: bool = False
        self._exit: bool = False
        self._stop_error: str | None = None
        self._driver_stopped = False
        self._roi_aligned: bool = False
        self._stream_started_time: Optional[float] = None
        self._last_frame_time: Optional[float] = None
        self._last_acquisition_error: Optional[str] = None
        self._last_acquisition_error_time: Optional[float] = None
        self._consecutive_acquisition_errors: int = 0

    # ---- SDK lifecycle (static — override in subclass) --------------

    @staticmethod
    def init_sdk():
        """Initialise the camera SDK (one-time, process-wide)."""
        raise NotImplementedError

    @staticmethod
    def finalize_sdk():
        """Shut down the camera SDK."""
        raise NotImplementedError

    @staticmethod
    def get_sdk_version() -> str:
        """Return SDK version string, e.g. ``"2.3.2"``."""
        raise NotImplementedError

    @staticmethod
    def is_sdk_available() -> bool:
        """Return True if the SDK can be imported on this machine."""
        raise NotImplementedError

    # ---- device enumeration (static — override in subclass) ---------

    @staticmethod
    def enumerate_devices() -> "list[DeviceInfo]":
        """Return a list of all connected devices for this backend."""
        raise NotImplementedError

    @classmethod
    def enumerate_devices_without_opening(cls) -> list[DeviceInfo]:
        """Backends that probe by opening cameras must override this method."""
        return cls.enumerate_devices()

    # ---- open / close -----------------------------------------------

    def open(self, device_index: int = 0,
             exposure_us: float | None = None, gain: float | None = None):
        """Connect to a camera by enumeration index.

        If *exposure_us* / *gain* are None, the camera keeps its current
        hardware values. Pass explicit values to override.
        """
        raise NotImplementedError

    def open_selected(self, device: DeviceInfo, *, exposure_us: float | None = None,
                      gain: float | None = None):
        """Verify the opened handle before applying settings to a selected camera.

        Backends that write during open must override this and check earlier.
        The caller owns cleanup on failure, including a failed identity check.
        """
        if self.is_open:
            raise CameraError("Close the current camera before opening another.")
        self.open(device_index=device.index)
        if device.stable_id and device.stable_id == device.mac_id:
            # CameraStatus has no MAC. The opened handle must supply it.
            actual = self.get_device_info()
            if actual is None:
                raise CameraIdentityError("Cannot verify camera MAC address")
            device.verify_identity(actual.backend, actual.serial, actual.mac)
        elif device.stable_id:
            status = self.get_status()
            device.verify_identity(status.backend or device.backend, status.device_serial)
        if exposure_us is not None:
            self.set_exposure(exposure_us)
        if gain is not None:
            self.set_gain(gain)

    def close(self):
        """Disconnect from the camera and release SDK resources."""
        raise NotImplementedError

    @property
    def is_open(self) -> bool:
        return self._opened

    # ---- streaming --------------------------------------------------

    def start_streaming(self):
        """Begin continuous acquisition in a background thread."""
        raise NotImplementedError

    def stop_streaming(self):
        """Stop background acquisition and join the grab thread."""
        raise NotImplementedError

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def frame_progress(self) -> tuple[int, int, float | None]:
        """Read publication counters without querying the SDK or retaining pixels."""
        with self._lock:
            return self._acquisition_generation, self._publication_sequence, self._last_frame_time

    # ---- frame access (default impls — may override) ----------------

    def get_frame_snapshot(
        self, after_token: tuple[int, int] | None = None,
        timeout: float = 0.0, *, copy: bool = True,
        cancel: threading.Event | None = None,
    ) -> FrameSnapshot | None:
        """Atomically read a new publication; unchanged polls never copy pixels.

        Analysis and background capture wait independently for fresh frames.
        Read-only consumers can share the Python-owned publication. Drivers
        replace it on every frame and never reuse the published array.
        """
        with self._frame_condition:
            def available():
                if cancel is not None and cancel.is_set():
                    return True
                return self._latest_frame is not None and (
                    self._acquisition_generation, self._publication_sequence
                ) != after_token

            if (not self._frame_condition.wait_for(available, timeout=timeout)
                    or (cancel is not None and cancel.is_set())):
                return None
            frame = self._latest_frame
            metadata = dict(self._latest_frame_info or {})
            generation, sequence = self._acquisition_generation, self._publication_sequence
            timestamp = self._last_frame_time
        if copy:
            frame = frame.copy()
        else:
            frame = frame.view()
            frame.setflags(write=False)
        return FrameSnapshot(frame, metadata, generation, sequence, timestamp)

    def cancel_frame_wait(self, cancel: threading.Event) -> None:
        """Interrupt only the matching waiter, including before it starts waiting."""
        with self._frame_condition:
            cancel.set()
            self._frame_condition.notify_all()

    @property
    def stop_error(self) -> str | None:
        """Driver stop is independent of whether the Python worker exited."""
        return self._stop_error

    def _check_start_allowed(self):
        if self._stop_error:
            raise CameraStopError(self._stop_error)
        if self._exit and self._thread is not None:
            raise CameraStopError('Previous acquisition stop is not confirmed; retry stop')

    def _join_acquisition_thread(self, timeout: float = 3.0):
        """Retain the handle and streaming state on failure, including retry."""
        worker = self._thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
            if worker.is_alive():
                message = 'Acquisition thread did not stop; close/restart is blocked'
                self._record_acquisition_error(message)
                raise CameraStopError(message)
        self._thread = None
        self._streaming = False

    def get_latest_frame(self, timeout: Optional[float] = None
                         ) -> Optional[np.ndarray]:
        """Copy the latest frame, or wait for a fresh one with a timeout.

        Each timed read consumes one publication, returning None on timeout.
        Untimed reads just peek. Independent readers should use get_frame_snapshot
        with their own last token to pair pixels with metadata.
        """
        with self._frame_condition:
            if timeout is not None:
                if not self._frame_condition.wait_for(
                        lambda: self._latest_frame is not None
                        and self._publication_sequence != self._last_timed_sequence,
                        timeout=timeout):
                    return None
                self._last_timed_sequence = self._publication_sequence
            frame = self._latest_frame
        # Published arrays are never reused. Large copies must not block the producer.
        return frame.copy() if frame is not None else None

    def get_latest_frame_info(self) -> Optional[dict]:
        """Return metadata dict for the most recent frame."""
        with self._lock:
            if self._latest_frame_info is not None:
                return dict(self._latest_frame_info)
            return None

    def get_acquisition_health(self) -> AcquisitionHealth:
        """Return current acquisition health without querying camera hardware."""
        with self._lock:
            return AcquisitionHealth(
                is_open=self._opened,
                is_streaming=self._streaming,
                thread_alive=self._thread is not None and self._thread.is_alive(),
                stream_started_time=self._stream_started_time,
                last_frame_time=self._last_frame_time,
                last_error=self._last_acquisition_error,
                last_error_time=self._last_acquisition_error_time,
                consecutive_errors=self._consecutive_acquisition_errors,
            )

    def _clear_frame_locked(self):
        self._latest_frame = None
        self._latest_frame_info = None

    def _reset_frame_source(self) -> None:
        """Forget the previous handle's data and constraints on a fresh open."""
        with self._lock:
            self._clear_frame_locked()
            self._frame_count = 0
            self._stream_started_time = self._last_frame_time = None
            self._last_acquisition_error = self._last_acquisition_error_time = None
            self._consecutive_acquisition_errors = 0
            self._expected_frame_shape = None
            self._expected_pixel_type = 0
            self._expected_exposure_us = self._expected_frame_rate = None
            self._roi_aligned = False

    def discard_latest_frame(self):
        """Drop the stopped source's buffer without invalidating existing snapshots."""
        with self._lock:
            self._clear_frame_locked()

    def expect_frame_format(self, width: int, height: int, pixel_type: int = 0,
                            *, exposure_us: float | None = None,
                            frame_rate: float | None = None) -> None:
        """Bind the stopped stream to the readback used for the next acquisition."""
        self._expected_frame_shape = (height, width)
        self._expected_pixel_type = pixel_type & 0xFFFFFFFF
        self._expected_exposure_us = exposure_us
        self._expected_frame_rate = frame_rate

    def _check_frame_size(self, frame: np.ndarray) -> None:
        expected = self._expected_frame_shape
        if expected is not None and frame.shape != expected:
            raise CameraError(f'Discarded frame with shape {frame.shape}, expected ROI shape {expected}')

    def _mark_stream_started(self):
        """Reset frame/error health when a new acquisition starts."""
        with self._lock:
            self._driver_stopped = False
            self._acquisition_generation += 1
            self._stream_started_time = time.monotonic()
            self._last_frame_time = None
            self._last_acquisition_error = None
            self._last_acquisition_error_time = None
            self._consecutive_acquisition_errors = 0
            self._clear_frame_locked()
            self._frame_count = 0

    def _publish_frame(self, frame: np.ndarray, info: dict,
                       frame_count: Optional[int] = None):
        """Publish a frame and mark acquisition healthy in one operation."""
        try:
            self._check_frame_size(frame)
        except CameraError as exc:
            self._record_acquisition_error(exc)
            return
        with self._lock:
            self._latest_frame = frame
            self._latest_frame_info = dict(info)
            self._publication_sequence += 1
            if frame_count is None:
                self._frame_count += 1
            else:
                self._frame_count = frame_count
            self._last_frame_time = time.monotonic()
            self._last_acquisition_error = None
            self._last_acquisition_error_time = None
            self._consecutive_acquisition_errors = 0
            self._frame_condition.notify_all()

    def _record_acquisition_error(self, error):
        """Record an SDK acquisition error for the UI health monitor."""
        message = str(error).strip() or error.__class__.__name__
        with self._lock:
            self._last_acquisition_error = message
            self._last_acquisition_error_time = time.monotonic()
            self._consecutive_acquisition_errors += 1

    def _clear_acquisition_error(self):
        """Clear a transient error without publishing a frame."""
        with self._lock:
            self._last_acquisition_error = None
            self._last_acquisition_error_time = None
            self._consecutive_acquisition_errors = 0

    # ---- exposure / gain --------------------------------------------

    def set_exposure(self, exposure_us: float) -> float:
        """Set exposure time and return the hardware value in microseconds."""
        raise NotImplementedError

    def get_exposure(self) -> Optional[float]:
        """Get current exposure time in microseconds."""
        raise NotImplementedError

    def set_gain(self, value):
        """Set numeric gain in device units or the integer PVCAM gain index."""
        raise NotImplementedError

    def get_gain(self):
        """Get numeric gain in device units or the integer PVCAM gain index."""
        raise NotImplementedError

    def get_exposure_limits(self) -> "tuple[float, float]":
        """Return (min_us, max_us) exposure range.  Default: (10, 1E7)."""
        return (10.0, 10_000_000.0)

    def get_gain_info(self) -> dict:
        """Return gain metadata so the GUI can render the right control.

        Returns a dict with keys:
            value, min, max, step, label, unit
        """
        return {
            "value": 0.0, "min": 0.0, "max": 0.0, "step": 0.1,
            "label": "Gain", "unit": "",
        }

    # ---- frame rate -------------------------------------------------

    def set_frame_rate(self, fps: float) -> bool:
        """Set target frame rate.  Returns True on success."""
        raise NotImplementedError

    def get_frame_rate(self) -> Optional[float]:
        """Get current frame rate in fps."""
        raise NotImplementedError

    # ---- pixel format -----------------------------------------------

    def get_pixel_format(self) -> Optional[dict]:
        """Return current pixel format {value, symbolic}.

        PVCAM backends derive this from bit_depth (e.g. 12 → "Mono12").
        """
        raise NotImplementedError

    def set_pixel_format(self, value_or_name) -> bool:
        """Set pixel format by integer value or symbolic name.

        PVCAM cannot set pixel format directly — raises NotImplementedError.
        """
        raise NotImplementedError

    def get_supported_pixel_formats(self) -> list[dict]:
        """List all supported pixel formats as [{value, symbolic}, …].

        PVCAM returns a single entry derived from bit_depth.
        """
        raise NotImplementedError

    # ---- ROI --------------------------------------------------------

    def get_supported_binning(self) -> tuple[int, ...]:
        """Writable square hardware binning factors for the current mode."""
        return ()

    def get_binning(self) -> tuple[int, int]:
        """Current horizontal and vertical factors."""
        return (1, 1)

    def get_decimation(self) -> tuple[int, int]:
        return (1, 1)

    def _write_binning(self, factors: tuple[int, int]) -> None:
        raise CameraError("Binning is not supported")

    def set_binning(self, factor: int) -> None:
        """Switch to a full frame on the new grid, while acquisition is stopped."""
        self._check_start_allowed()
        if not self.is_open or self.is_streaming or self._thread is not None:
            raise CameraError("Binning requires an open, stopped camera")
        if (type(factor) is not int or factor < 1 or 'binning' not in self.controls
                or self.get_decimation() != (1, 1) or factor not in self.get_supported_binning()):
            raise CameraError(f"Unsupported binning factor: {factor}")
        previous = self.get_binning()
        target = (factor, factor)
        if previous == target:
            return
        roi = self.get_roi()
        try:
            self._write_binning(target)
            full = self.reset_roi()
            actual = self.get_binning()
            if actual != target:
                raise CameraError(f"Binning readback mismatch: requested {target}, got {actual}")
            if full != (0, 0, *self.get_sensor_size()):
                raise CameraError(f"Full ROI readback mismatch after binning: {full}")
        except Exception as exc:
            # An axis may be coupled to the other one, or only the first write
            # may have succeeded. Restore the old grid before its coordinates.
            try:
                if self.get_binning() != previous:
                    self._write_binning(previous)
                if self.get_binning() != previous:
                    raise CameraError("Cannot restore previous binning")
                if self.get_roi() != roi:
                    self.set_roi(roi['offset_x'], roi['offset_y'], roi['width'], roi['height'])
            except Exception as rollback:
                raise CameraError(f"{exc}. Binning rollback failed: {rollback}") from exc
            raise

    def get_roi(self) -> dict:
        """Return current ROI {width, height, offset_x, offset_y}."""
        raise NotImplementedError

    def set_roi(self, x: int, y: int, width: int, height: int
                ) -> "tuple[int, int, int, int]":
        """Set ROI.  Returns (ox, oy, w, h) after hardware alignment."""
        raise NotImplementedError

    def get_sensor_size(self) -> "tuple[int, int]":
        """Return max sensor (width, height) in pixels."""
        raise NotImplementedError

    def get_pixel_pitch_um(self) -> tuple[float | None, float | None] | None:
        """Optional native X/Y centre spacing on the current handle, before sampling."""
        return None

    def reset_roi(self):
        """Reset ROI to full sensor."""
        raise NotImplementedError

    # ---- readout config (sCMOS — primarily PVCAM) -------------------

    def get_readout_config(self) -> dict:
        """Return current readout configuration.

        Keys: port, speed_index, speed_name, gain_index, gain_name,
              bit_depth, pixel_time_ns.

        MVS backends return an empty dict.
        """
        return {}

    def set_readout_config(self, port=None, speed_index=None,
                           gain_index=None):
        """Change readout port / speed / gain.  Order matters for PVCAM.

        MVS backends silently no-op.
        """

    def get_supported_readout_configs(self) -> list[dict]:
        """Return all available (port, speed, gain, bit_depth) combos.

        MVS backends return an empty list.
        """
        return []

    # ---- bit depth --------------------------------------------------

    def get_bit_depth(self) -> int:
        """Return current native bit depth (e.g. 8, 12, 16)."""
        raise NotImplementedError

    # ---- trigger ----------------------------------------------------

    def set_trigger_mode(self, enabled: bool, source=None):
        """Enable / disable trigger and optionally set trigger source."""
        raise NotImplementedError

    def software_trigger(self):
        """Issue a software trigger command."""
        raise NotImplementedError

    # ---- network ----------------------------------------------------

    def get_network_info(self) -> dict:
        """Return GigE network info.  Returns {} if not applicable."""
        raise NotImplementedError

    # ---- device status ----------------------------------------------

    def get_status(self) -> CameraStatus:
        """Query live camera status snapshot."""
        raise NotImplementedError

    def get_profiler_status(self) -> CameraStatus:
        """Read settings and verify backend-specific constraints for live profiling."""
        return self.get_status()

    def get_device_info(self) -> Optional[DeviceInfo]:
        """Return DeviceInfo for the currently connected camera."""
        raise NotImplementedError

    # ---- image save / dark frame (default impls — may override) -----

    def save_image(self, path: str):
        """Save an 8-bit preview, using the file extension to select the encoder."""
        frame = self.get_latest_frame()
        if frame is None:
            return
        # get_latest_frame returns a copy. Sanitize only this preview.
        np.maximum(frame, 0, out=frame)
        fmax = frame.max()
        if not np.isfinite(fmax):
            np.nan_to_num(frame, copy=False, posinf=0.0)
            fmax = frame.max()
        if fmax > 255:
            frame = frame / fmax * 255
        # OpenCV's Windows filename conversion can silently change Unicode paths.
        import cv2
        target = Path(path)
        ok, data = cv2.imencode(target.suffix, frame.astype(np.uint8))
        if not ok:
            raise OSError(f'Could not encode image for {target}')
        with staged_output(target) as temp:
            temp.write_bytes(data)

    def capture_dark_frame(self, n_frames: int = 10, *,
                           cancel: threading.Event | None = None) -> Optional[np.ndarray]:
        """Average distinct new frames; timeout/geometry change rejects the capture."""
        if n_frames < 1:
            raise ValueError('Background frame count must be positive')
        with self._lock:
            if cancel is not None and cancel.is_set():
                return None
            token = (self._acquisition_generation, self._publication_sequence)
        exposure_us = self._expected_exposure_us
        if exposure_us is None:
            exposure_us = self.get_exposure() or 0.0
        timeout = 2.0 * frame_interval_seconds(exposure_us, self._expected_frame_rate) + 1.0
        total = None
        for _ in range(n_frames):
            snapshot = self.get_frame_snapshot(token, timeout=timeout, copy=False, cancel=cancel)
            if snapshot is None or snapshot.acquisition_generation != token[0]:
                return None
            token = snapshot.token
            if total is None:
                total = snapshot.frame.astype(np.float64)
            elif snapshot.frame.shape == total.shape:
                total += snapshot.frame
            else:
                return None
        return (total / n_frames).astype(np.float32)

    # ---- auto-exposure ----------------------------------------------

    def _get_auto_exposure_max_value(self) -> float:
        """Return the raw-frame ADC full-scale value for auto exposure."""
        raise NotImplementedError

    def _get_auto_exposure_step_us(self) -> float | None:
        """Return a known hardware tick, or use continuous exposure requests."""
        return None

    def _grab_single_frame(
        self,
        timeout_ms: int,
        expected_exposure_us: float | None = None,
        *,
        cancel: threading.Event | None = None,
    ) -> np.ndarray:
        """Capture one raw frame while continuous streaming is stopped."""
        raise NotImplementedError

    def auto_exposure(
        self,
        target_pct: float = 0.9,
        max_iters: int = 16,
        *,
        cancel: threading.Event | None = None,
    ) -> AutoExposureResult:
        """Adjust exposure and return a verified, explicit terminal state."""

        was_streaming = self._streaming
        if was_streaming:
            self.stop_streaming()
            time.sleep(0.2)

        def apply_exposure(value):
            # Capture retries and rollback must respect a failed single-frame stop.
            self._check_start_allowed()
            return self.set_exposure(value)

        def capture(expected_exposure_us, timeout_ms):
            frame = self._grab_single_frame(timeout_ms=timeout_ms,
                                            expected_exposure_us=expected_exposure_us, cancel=cancel)
            self._check_frame_size(frame)
            return frame

        try:
            self._check_start_allowed()
            exposure = self.get_exposure()
            if exposure is None:
                return AutoExposureResult(
                    status=AutoExposureStatus.EXPOSURE_WRITE_FAILED,
                    exposure_us=0.0,
                    peak_value=None,
                    max_value=0.0,
                    iterations=0,
                    detail="failed to read the current exposure",
                )
            exposure_limits = self.get_exposure_limits()
            max_value = self._get_auto_exposure_max_value()
            return run_auto_exposure(
                initial_exposure_us=exposure,
                exposure_limits=exposure_limits,
                exposure_step_us=self._get_auto_exposure_step_us(),
                max_value=max_value,
                capture_frame=capture,
                apply_exposure=apply_exposure,
                target_fraction=target_pct,
                success_min_fraction=max(0.0, target_pct - 0.05),
                success_max_fraction=min(0.99, target_pct + 0.05),
                max_iterations=max_iters,
                cancel=cancel,
            )
        finally:
            if not self.stop_error:
                if self._expected_exposure_us is not None:
                    # Trials and rollback can change a prepared stream's
                    # exposure even when acquisition will be resumed later.
                    actual = self.get_exposure()
                    if actual is None or not math.isfinite(actual) or actual <= 0:
                        raise CameraError('Cannot verify the exposure for the next acquisition')
                    self._expected_exposure_us = actual
                if was_streaming:
                    self.start_streaming()

    # ---- context manager --------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ============================================================================
# Backend registry & factory
# ============================================================================


_BACKEND_REGISTRY: dict[str, type] = {}


def register_backend(name: str, cls: type):
    """Register a camera backend class.

    Called at module load time by each backend file, e.g.::

        register_backend("hikvision", HikvisionCamera)
    """
    _BACKEND_REGISTRY[name] = cls


def get_camera_class(backend: str) -> type:
    """Return the camera class for *backend* (``"hikvision"``, …)."""
    if backend not in _BACKEND_REGISTRY:
        raise CameraNotAvailable(
            f"Unknown backend: '{backend}'. "
            f"Available: {list(_BACKEND_REGISTRY)}"
        )
    return _BACKEND_REGISTRY[backend]


def available_backends() -> list[str]:
    """Return names of all registered backends whose SDK is installed."""
    result = []
    for name, cls in _BACKEND_REGISTRY.items():
        try:
            if cls.is_sdk_available():
                result.append(name)
        except Exception:
            pass
    return sorted(result, key=lambda name: name == 'gentl')


def _prefer_native(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    """Fold only one-to-one, verified GenTL aliases into their native entry."""
    def key(device):
        if device.backend == 'usb' or device.identity_hint or not device.stable_id:
            return None
        return device.stable_id.split(':', 1)[1]

    native = [d for d in devices if d.backend != 'gentl']
    generic = [d for d in devices if d.backend == 'gentl']
    native_count = Counter(map(key, native))
    generic_count = Counter(map(key, generic))
    candidates = {key(d): d for d in generic if key(d) and generic_count[key(d)] == 1}
    for index, device in enumerate(native):
        identity = key(device)
        alternate = candidates.get(identity)
        if not alternate or native_count[identity] != 1:
            continue
        if (device.model and alternate.model
                and device.model.strip().casefold() != alternate.model.strip().casefold()):
            continue
        if device.mac_id and alternate.mac_id and not replace(
                alternate, backend=device.backend).matches_identity(device.mac_id):
            continue
        native[index] = replace(device, fallback=alternate)
        generic.remove(alternate)
    return native + generic


def enumerate_all_devices_with_errors(
    *, allow_camera_open: bool = True, drivers: dict[str, type] | None = None,
) -> tuple[list[DeviceInfo], dict[str, str]]:
    """Enumerate the supplied drivers, or all installed backends for standalone callers."""
    all_devices: list[DeviceInfo] = []
    errors: dict[str, str] = {}
    registry = _BACKEND_REGISTRY if drivers is None else drivers
    for backend_name in sorted(registry, key=lambda name: name == 'gentl'):
        cls = registry[backend_name]
        try:
            if not cls.is_sdk_available():
                continue
        except Exception as exc:
            errors[backend_name] = str(exc) or exc.__class__.__name__
            continue
        try:
            devices = (cls.enumerate_devices() if allow_camera_open
                       else cls.enumerate_devices_without_opening())
            for device in devices:
                device.backend = backend_name
                all_devices.append(device)
            warning = getattr(cls, 'scan_warning', '')
            if warning:
                errors[backend_name] = warning
        except CameraProbeCloseError:
            # A remaining handle prohibits opening even a different backend.
            raise
        except Exception as exc:
            errors[backend_name] = str(exc) or exc.__class__.__name__
    if 'gentl' in registry and not getattr(registry['gentl'], 'explicit_producer', False):
        all_devices = _prefer_native(all_devices)
    return all_devices, errors


def enumerate_all_devices() -> list[DeviceInfo]:
    """Enumerate cameras across **all** installed backends.

    Each ``DeviceInfo`` has its ``.backend`` field set so the factory
    can construct the correct class.
    """
    devices, _errors = enumerate_all_devices_with_errors()
    return devices


def create_camera(backend: str, **kwargs):
    """Factory: instantiate a camera for the given backend.

    Args:
        backend: ``"hikvision"``, ``"photometrics"``, …
        **kwargs: forwarded to the camera class constructor.

    Returns:
        A ``BaseCamera`` subclass instance.
    """
    cls = get_camera_class(backend)
    if not cls.is_sdk_available():
        raise CameraNotAvailable(
            f"SDK for backend '{backend}' is not installed."
        )
    return cls(**kwargs)
