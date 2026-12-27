"""One-click captures. The worker sees only immutable snapshots, never a camera handle."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from itertools import count
import json
import math
from pathlib import Path

import numpy as np

from ._file_output import staged_output
from .analysis_service import AnalysisSettings, AnalysisSnapshot, analyze_snapshot
from .application_state import CameraConfiguration, Reference
from .beam_analysis import BeamResult
from .camera_operations import run_io
from .image_rendering import Viewport
from .presentation import Units


def valid_fit(result: BeamResult) -> bool:
    return (result.integration.accepted and result.gauss_r2 > 0
            and result.gauss_wx > 0 and result.gauss_wy > 0
            and all(math.isfinite(v) for v in (result.gauss_r2, result.gauss_wx,
                                               result.gauss_wy, result.gauss_theta)))


@dataclass(frozen=True)
class SaveOptions:
    centroid: bool = True
    d4sigma: bool = True
    fwhm: bool = True
    gaussian: bool = True
    intensity: bool = True
    alignment: bool = True
    plots: bool = True
    raw: bool = False
    metadata: bool = False

    @classmethod
    def read(cls, path: Path) -> SaveOptions:
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict):
            raise ValueError('Invalid Quick Save settings')
        return cls(**{f.name: data[f.name] for f in fields(cls)
                      if isinstance(data.get(f.name), bool)})

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with staged_output(path) as temp:
            temp.write_text(json.dumps(asdict(self), indent=2) + '\n', encoding='utf-8')


@dataclass(frozen=True)
class Capture:
    publication: AnalysisSnapshot
    settings: AnalysisSettings
    config: CameraConfiguration | None
    identity: str | None
    units: Units
    reference: Reference | None
    viewport: Viewport
    cmap: str
    metric: str
    overlay_mode: str
    background: str

    def measurements(self, options: SaveOptions) -> BeamResult:
        # Reuse a live fit. Otherwise fit only this frame, without changing
        # the analysis stream, averaging window or the user's live settings.
        result = self.publication.result
        if options.gaussian and not self.settings.gaussian and result.integration.accepted:
            return analyze_snapshot(self.publication.frame_snapshot, replace(self.settings, gaussian=True))
        return result

    def metadata(self, result: BeamResult, saved: datetime, options: SaveOptions) -> dict:
        pub, settings = self.publication, self.settings
        snapshot = pub.frame_snapshot
        camera = 'Demo'
        if self.config:
            status = self.config.status
            camera = dict(asdict(status), is_streaming=True)
            if not status.exposure_known:
                camera['exposure_us'] = None
            if not status.gain_known:
                camera['gain_db'] = None
        return {
            'saved_at': saved.isoformat(),
            'save_options': asdict(options),
            'camera': camera,
            'identity': self.identity,
            'readout': self.config.readout if self.config else {},
            'frame': dict(sequence=snapshot.sequence, generation=snapshot.acquisition_generation,
                          monotonic_seconds=snapshot.timestamp, shape=snapshot.frame.shape,
                          dtype=str(snapshot.frame.dtype), metadata=snapshot.metadata),
            'analysis': dict(threshold=settings.threshold, max_width=settings.max_width,
                             bit_depth=settings.bit_depth, adaptive=settings.adaptive,
                             live_gaussian=settings.gaussian, background=self.background,
                             background_applied=settings.background is not None),
            'gaussian_requested': settings.gaussian or options.gaussian,
            'gaussian_valid': valid_fit(result),
            'integration': asdict(result.integration),
            'accepted': result.integration.accepted,
            'single_frame_px_rad': {f.name: getattr(result, f.name) for f in fields(result)
                                    if f.name not in ('frame', 'integration') and 'profile' not in f.name},
            'average_px_rad': asdict(pub.statistics) if pub.statistics else None,
            'view': dict(metric=self.metric, colormap=self.cmap, viewport=asdict(self.viewport),
                         unit=self.units.name, effective_pitch_um=self.units.pitch, overlay=self.overlay_mode,
                         reference_px_rad=asdict(self.reference) if self.reference else None),
        }


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@contextmanager
def _capture_path(folder: Path, saved: datetime):
    """Two profiler processes can share a runtime directory and a clock tick."""
    base = saved.strftime('Beam_%Y%m%d_%H%M%S_%f')
    for number in count(1):
        stem = base if number == 1 else f'{base}_{number}'
        lock = folder / (stem + '.lock')
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            if not any(lock.with_suffix(ext).exists() for ext in ('.png', '.npy', '.json')):
                yield lock.with_suffix('.png')
                return
        finally:
            lock.unlink(missing_ok=True)


def save_capture(folder: Path, capture: Capture, options: SaveOptions, saved: datetime) -> Path:
    from .capture_rendering import render_capture

    folder.mkdir(parents=True, exist_ok=True)
    result = capture.measurements(options)
    pixels = capture.publication.frame_snapshot.frame
    # Stage every output first. Publish the PNG last, as the visible completion marker.
    with _capture_path(folder, saved) as image, ExitStack() as stack:
        temp = stack.enter_context(staged_output(image))
        render_capture(temp, capture, result, options, saved)
        if options.raw:
            raw = stack.enter_context(staged_output(image.with_suffix('.npy')))
            with raw.open('wb') as file:
                np.save(file, pixels, allow_pickle=False)
        if options.metadata:
            info = stack.enter_context(staged_output(image.with_suffix('.json')))
            info.write_text(json.dumps(_json_value(capture.metadata(result, saved, options)),
                                       ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                            encoding='utf-8')
    return image


class QuickSave:
    """Serialize writes independently of acquisition and bound the number of pinned frames."""

    def __init__(self, runtime: Path):
        self.folder = runtime / 'captures'
        self.path = runtime / 'quick_save.json'
        self.options = SaveOptions()
        self._settings_lock = asyncio.Lock()
        self._saving = asyncio.Lock()

    @property
    def busy(self) -> bool:
        return self._saving.locked()

    async def configure(self, options: SaveOptions) -> None:
        self.options = options
        async with self._settings_lock:
            await run_io(self.options.write, self.path)

    async def finish(self) -> None:
        async with self._settings_lock, self._saving:
            pass

    async def save(self, capture: Capture) -> Path:
        if self.busy:
            raise ValueError('Quick Save already in progress.')
        async with self._saving:
            return await run_io(save_capture, self.folder, capture, self.options,
                                datetime.now().astimezone())
