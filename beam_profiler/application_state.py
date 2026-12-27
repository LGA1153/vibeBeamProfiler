"""Event-loop owned device state and immutable values shared with workers."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
import math
from numbers import Integral
import threading
from typing import Literal

import numpy as np

from ._camera_base import BaseCamera, DeviceInfo, CameraStatus
from .beam_analysis import BeamResult
from .measurement_statistics import DEFAULT_AVERAGE_WINDOW_SIZE
from .preferences import StartupPreferences, SwitchSettings, valid_pixel_pitch

PIXEL_SIZE_UM = {
    'MV-CS200-10UM': 2.4,
    'MV-CU013-A0UM': 4.8,
    'Prime 95B': 11.0,
    'Prime BSI': 6.5,
}
ROI = tuple[int, int, int, int]
READOUT_INDICES = ('port', 'speed_index', 'gain_index')
COLORMAPS = ['inferno', 'viridis', 'plasma', 'magma', 'gray', 'hot', 'jet']
OVERLAY_MODES = {'position': 'ΔXY', 'size': 'ΔSize', 'theta': 'Δθ'}


@dataclass(frozen=True)
class PixelPitch:
    """Automatic result for one open handle, independent of any manual override."""

    um: float | None = None
    source: str = 'Unknown'

    @classmethod
    def for_model(cls, model: str) -> PixelPitch:
        value = PIXEL_SIZE_UM.get(model.strip()) if isinstance(model, str) else None
        return cls(value, 'Model') if value else cls()


@dataclass(frozen=True)
class CameraConfiguration:
    """One hardware readback. No SDK ownership survives in this snapshot."""

    status: CameraStatus
    formats: tuple[dict, ...]
    readout_configs: tuple[dict, ...]
    readout: dict
    exposure_limits: tuple[float, float]
    gain_info: dict
    binning_factors: tuple[int, ...] = ()

    @property
    def gain_limits(self) -> tuple[float, float]:
        """Keep full device precision and include the readback when limits are incomplete."""
        value = self.status.gain_value
        return min(self.gain_info.get('min', 0), value), max(self.gain_info.get('max', 30), value)

    @property
    def roi(self) -> ROI:
        """SDK coordinates for editing and restoring camera settings."""
        st = self.status
        return st.offset_x, st.offset_y, st.width, st.height

    @property
    def output_roi(self) -> ROI:
        """Position of this frame within a full image at the same orientation."""
        x, y, width, height = self.roi
        reverse_x, reverse_y = self.status.reverse
        if reverse_x:
            x = self.status.sensor_width - x - width
        if reverse_y:
            y = self.status.sensor_height - y - height
        return x, y, width, height

    @property
    def sensor_size(self) -> tuple[int, int]:
        st = self.status
        return st.sensor_width or st.width, st.sensor_height or st.height

    @property
    def sensor_mapping(self) -> tuple[tuple[int, int], tuple[int, int], tuple[bool, bool], tuple[int, int]]:
        st = self.status
        # A changed full-frame extent can move the origin of a reversed axis.
        return st.binning, st.decimation, st.reverse, (st.sensor_width, st.sensor_height)

    @property
    def sampling_factor(self) -> int | None:
        """Native sensor steps per output pixel, if one scale fits both axes."""
        (bx, by), (dx, dy) = self.status.binning, self.status.decimation
        if not all(isinstance(v, Integral) and not isinstance(v, bool) and v > 0
                   for v in (bx, by, dx, dy)):
            return None
        x, y = int(bx) * int(dx), int(by) * int(dy)
        return x if x == y else None

    @property
    def bit_depth(self) -> int:
        return self.status.bit_depth or self.readout.get('bit_depth') or 8


@dataclass(frozen=True)
class Reference:
    centroid_x: float
    centroid_y: float
    gauss_wx: float = 0
    gauss_wy: float = 0
    gauss_theta: float = 0
    gauss_r2: float = 0
    d4sigma_wx: float = 0
    d4sigma_wy: float = 0
    d4sigma_theta: float = 0
    fwhm_x: float = 0
    fwhm_y: float = 0
    peak_fluence: float = 0
    manual: bool = True

    @classmethod
    def measured(cls, result: BeamResult) -> Reference:
        return cls(manual=False, **{f.name: getattr(result, f.name) for f in fields(cls)
                                    if f.name != 'manual'})

    def translated(self, original: ROI, current: ROI) -> Reference | None:
        x, y, width, height = current
        cx = self.centroid_x + original[0] - x
        cy = self.centroid_y + original[1] - y
        if 0 <= cx < width and 0 <= cy < height:
            return replace(self, centroid_x=cx, centroid_y=cy)
        return None


@dataclass(frozen=True, eq=False)
class BackgroundSnapshot:
    """Pixels and their ROI in the full-frame output coordinate system."""

    frame: np.ndarray
    camera_identity: str | None
    roi: ROI
    pixel_format: str
    exposure_us: float
    gain: float
    readout: dict
    mean: float

    @classmethod
    def captured(cls, frame: np.ndarray, identity: str | None,
                 config: CameraConfiguration) -> BackgroundSnapshot:
        status = config.status
        if frame.shape != (status.height, status.width):
            raise ValueError('Background size does not match the current ROI')
        mean = float(frame.mean(dtype=np.float64))
        if not math.isfinite(mean):
            raise ValueError('Background contains non-finite pixels')
        return cls(frame, identity, config.output_roi, status.pixel_format, status.exposure_us,
                   status.gain_value, config.readout.copy(), mean)

    def for_roi(self, camera_identity: str | None, roi: ROI) -> np.ndarray | None:
        if camera_identity != self.camera_identity:
            return None
        x, y, width, height = roi
        bx, by, bw, bh = self.roi
        dx, dy = x - bx, y - by
        if (dx < 0 or dy < 0 or dx + width > bw or dy + height > bh
                or self.frame.shape != (bh, bw)):
            return None
        return self.frame[dy:dy + height, dx:dx + width]

    def changes(self, config: CameraConfiguration) -> list[str]:
        status = config.status
        changes = [name for name, previous, current in (
            ('exposure change', self.exposure_us, status.exposure_us),
            ('gain change', self.gain, status.gain_value),
            ('pixel format change', self.pixel_format, status.pixel_format),
        ) if previous != current]
        # Labels can disappear temporarily without any hardware change.
        keys = (*READOUT_INDICES, 'bit_depth')
        if all(mode.get('pixel_time_ns') is not None for mode in (self.readout, config.readout)):
            keys += ('pixel_time_ns',)
        if any(self.readout.get(key) != config.readout.get(key) for key in keys):
            changes.append('readout change')
        return changes


@dataclass(frozen=True)
class AnalysisProfile:
    """Choices for one source. No pixels, previous samples or absolute threshold."""

    max_width: int = 512
    average: bool = False
    window_size: int = DEFAULT_AVERAGE_WINDOW_SIZE
    adaptive: bool = True


@dataclass
class ImageState:
    """Mutable only on the event loop. Background pixels are never edited in place."""

    manual_pitch_um: float | None = None
    display_unit: str = 'px'
    detected_pitch: PixelPitch = PixelPitch()
    reference: Reference | None = None
    background: BackgroundSnapshot | None = None
    background_version: int = 0
    stale_reasons: tuple[str, ...] = ()
    restored: bool = False
    profile: AnalysisProfile = AnalysisProfile()

    @classmethod
    def for_model(cls, model: str) -> ImageState:
        image = cls()
        image.apply_pitch(PixelPitch.for_model(model))
        return image

    @property
    def pixel_size_um(self) -> float | None:
        return self.manual_pitch_um if self.manual_pitch_um is not None else self.detected_pitch.um

    @property
    def pitch_source(self) -> str:
        return 'Manual' if self.manual_pitch_um is not None else self.detected_pitch.source

    def apply_pitch(self, detected: PixelPitch) -> None:
        """Refresh automatic data on reopen without replacing the operator's choice."""
        was_unknown = self.pixel_size_um is None
        self.detected_pitch = detected
        if self.pixel_size_um is None:
            self.display_unit = 'px'
        elif was_unknown:
            self.display_unit = 'um'

    def set_pitch(self, value) -> None:
        if value is not None and not valid_pixel_pitch(value):
            raise ValueError('Pixel size must be a finite positive value')
        self.manual_pitch_um = float(value) if value is not None else None
        if self.pixel_size_um is None:
            self.display_unit = 'px'

    def set_unit(self, unit: str) -> None:
        if unit not in ('px', 'um', 'mm'):
            raise ValueError('Unknown display unit')
        if unit != 'px' and not valid_pixel_pitch(self.pixel_size_um):
            raise ValueError('Enter a verified pixel size before selecting physical units')
        self.display_unit = unit

    def set_background(self, record: BackgroundSnapshot | None) -> None:
        self.background_version += 1
        self.background = record
        self.stale_reasons = ()
        self.restored = False

    def mark_background_stale(self, *reasons: str) -> bool:
        """Keep reasons until recapture. Return True only on the first warning."""
        if self.background is None or not reasons:
            return False
        first = not self.stale_reasons
        self.stale_reasons = tuple(dict.fromkeys((*self.stale_reasons, *reasons)))
        self.restored = False
        return first


@dataclass(frozen=True)
class SavedCamera:
    config: CameraConfiguration
    image: ImageState


@dataclass(frozen=True)
class PendingConnection:
    """Verified handle whose image state still awaits a successful start or stop."""

    selected: DeviceInfo
    verified_mac: str | None
    saved: SavedCamera | None
    from_cache: bool
    failures: dict[str, str]
    confirmed_readout: dict
    detected_pitch: PixelPitch
    previous_choice: StartupPreferences | None


Phase = Literal['Opening', 'Standby', 'Starting', 'Active', 'Stopping', 'Recovering',
                'Disconnected', 'Stop failed', 'Release failed', 'Readback failed']
CaptureKind = Literal['background', 'auto_exposure']


@dataclass(frozen=True)
class CaptureWait:
    kind: CaptureKind
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass(eq=False)
class CameraSession:
    number: int
    device: DeviceInfo
    manager: BaseCamera | None = None
    config: CameraConfiguration | None = None
    image: ImageState = field(default_factory=ImageState)
    phase: Phase = 'Opening'
    error: str = ''
    desired_active: bool = False
    stop_required: bool = False
    unverified_handle: bool = False
    pending_connection: PendingConnection | None = None
    busy: bool = False
    _capture: CaptureWait | None = None
    revision: int = 0
    recovery: asyncio.Task | None = None
    cancel_recovery: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def identity(self) -> str | None:
        return self.device.stable_id

    @property
    def ready(self) -> bool:
        return self.phase in ('Standby', 'Active') and not self.busy

    @property
    def dark_frame(self) -> np.ndarray | None:
        if self.image.background is None or self.config is None:
            return None
        return self.image.background.for_roi(self.identity, self.config.output_roi)

    def cancel(self) -> None:
        self.desired_active = False
        self.cancel_recovery.set()

    @contextmanager
    def capturing(self, kind: CaptureKind):
        """Register a fresh cancellation event under the camera operation lock."""
        wait = self._capture = CaptureWait(kind)
        try:
            yield wait.cancel
        finally:
            self._capture = None

    @property
    def background_cancel(self) -> threading.Event | None:
        if self._capture and self._capture.kind == 'background':
            return self._capture.cancel
        return None

    def cancel_capture(self, *, background_only: bool = False) -> None:
        """Signal the worker without stopping a driver from a second thread."""
        if self.background_cancel is not None:
            self.manager.cancel_frame_wait(self.background_cancel)
        elif self._capture and not background_only:
            self._capture.cancel.set()
        else:
            return
        self._capture = None


@dataclass(frozen=True)
class AnalysisOptions(AnalysisProfile):
    threshold: float = 0.0
    gaussian: bool = False


@dataclass(frozen=True)
class BeamMarkers(SwitchSettings):
    ellipse: bool = True
    axes: bool = True
    centroid: bool = True
    integration_window: bool = False


@dataclass
class DisplayOptions:
    d4sigma: bool = True
    fwhm: bool = True
    metric: str = 'D4σ'
    cmap: str = 'inferno'
    delta_font: int = 84
    overlay_mode: str = 'position'
    markers: BeamMarkers = BeamMarkers()

    def enabled_metrics(self, gaussian: bool) -> list[str]:
        return [metric for metric, enabled in (
            ('D4σ', self.d4sigma), ('FWHM', self.fwhm), ('1/e²', gaussian)) if enabled]
