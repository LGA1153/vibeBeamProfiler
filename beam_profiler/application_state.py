"""Event-loop owned device state and immutable values shared with workers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, fields, replace
import math
import threading
from typing import Literal

import numpy as np

from ._camera_base import BaseCamera, DeviceInfo, CameraStatus
from .beam_analysis import BeamResult
from .measurement_statistics import DEFAULT_AVERAGE_WINDOW_SIZE

PIXEL_SIZE_UM = {'MV-CS200-10UM': 2.4, 'Prime 95B': 11.0, 'Prime BSI': 6.5}
ROI = tuple[int, int, int, int]


def valid_pixel_pitch(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class CameraConfiguration:
    """One hardware readback. No SDK ownership survives in this snapshot."""

    status: CameraStatus
    formats: tuple[dict, ...]
    readout_configs: tuple[dict, ...]
    readout: dict
    exposure_limits: tuple[float, float]
    gain_info: dict

    @property
    def roi(self) -> ROI:
        st = self.status
        return st.offset_x, st.offset_y, st.width, st.height

    @property
    def sensor_size(self) -> tuple[int, int]:
        st = self.status
        return st.sensor_width or st.width, st.sensor_height or st.height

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
        return cls(frame, identity, config.roi, status.pixel_format, status.exposure_us,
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
        return [name for name, previous, current in (
            ('exposure change', self.exposure_us, status.exposure_us),
            ('gain change', self.gain, status.gain_value),
            ('pixel format change', self.pixel_format, status.pixel_format),
            ('readout change', self.readout, config.readout),
        ) if previous != current]


@dataclass
class ImageState:
    """Mutable only on the event loop. Background pixels are never edited in place."""

    pixel_size_um: float | None = None
    display_unit: str = 'px'
    reference: Reference | None = None
    background: BackgroundSnapshot | None = None
    background_version: int = 0
    stale_reasons: tuple[str, ...] = ()
    restored: bool = False

    @classmethod
    def for_model(cls, model: str) -> ImageState:
        pitch = PIXEL_SIZE_UM.get(model)
        return cls(pitch, 'um' if pitch else 'px')

    def set_pitch(self, value) -> None:
        if value is not None and not valid_pixel_pitch(value):
            raise ValueError('Pixel size must be a finite positive value')
        self.pixel_size_um = float(value) if value is not None else None
        if value is None:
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


@dataclass(frozen=True)
class SavedCamera:
    config: CameraConfiguration
    image: ImageState


Phase = Literal['Opening', 'Standby', 'Starting', 'Active', 'Stopping', 'Recovering',
                'Disconnected', 'Stop failed', 'Release failed', 'Readback failed']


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
    busy: bool = False
    background_cancel: threading.Event | None = None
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
        return self.image.background.for_roi(self.identity, self.config.roi)

    def cancel(self) -> None:
        self.desired_active = False
        self.cancel_recovery.set()

    def cancel_background(self) -> None:
        if self.background_cancel is not None:
            self.manager.cancel_frame_wait(self.background_cancel)
            self.background_cancel = None


@dataclass(frozen=True)
class AnalysisOptions:
    max_width: int = 512
    threshold: float = 0.0
    gaussian: bool = False
    average: bool = False
    window_size: int = DEFAULT_AVERAGE_WINDOW_SIZE
    adaptive: bool = True


@dataclass
class DisplayOptions:
    d4sigma: bool = True
    fwhm: bool = True
    metric: str = 'D4σ'
    cmap: str = 'inferno'
    delta_font: int = 84
    overlay_mode: str = 'position'

    def enabled_metrics(self, gaussian: bool) -> list[str]:
        return [metric for metric, enabled in (
            ('D4σ', self.d4sigma), ('FWHM', self.fwhm), ('1/e²', gaussian)) if enabled]
