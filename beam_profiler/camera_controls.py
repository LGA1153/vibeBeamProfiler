"""Hardware commands for an explicit camera session, independent of its view."""

from __future__ import annotations

from dataclasses import replace
import math
import threading
from typing import TYPE_CHECKING, Callable, Literal

from ._camera_base import BaseCamera, CameraError
from .application_state import READOUT_INDICES, BackgroundSnapshot, CameraConfiguration, CameraSession
from .auto_exposure import AutoExposureResult, AutoExposureStatus
from .camera_operations import check_config_file, load_config, run_io, save_config, set_readout
from .control import Lease

if TYPE_CHECKING:
    from .camera_session import CameraSessionController


_WriteKind = Literal['exposure', 'gain', 'format', 'readout', 'roi', 'auto_exposure', 'save', 'load']


def _auto_expose(manager: BaseCamera, *, cancel: threading.Event):
    # Match the driver's settling delay. The coordinator owns any restart.
    cancel.wait(0.2)
    return manager.auto_exposure(cancel=cancel)


class CameraControls:
    def __init__(self, cameras: CameraSessionController):
        self.cameras = cameras

    async def _write(self, session: CameraSession, operation: Callable, *args,
                     kind: _WriteKind, readout: dict | None = None,
                     lease: Lease | None = None) -> tuple[object, CameraConfiguration]:
        """Keep pause, validation and readback policy independent of callable identity."""
        cameras = self.cameras
        revision = session.revision
        async with cameras.operation('settings', session, lease):
            if revision != session.revision or not session.ready:
                raise CameraError('Camera changed before the requested operation')
            if kind in ('save', 'load') and not session.manager.supports_config_files:
                raise CameraError('This camera does not support SDK configuration files')
            if kind not in ('save', 'load') and kind not in session.manager.controls:
                raise CameraError(f'This camera does not support changing {kind}')
            if kind == 'load':
                check_config_file(self.config_path)
            if kind == 'auto_exposure' and cameras.active is not session:
                raise CameraError('Start the selected camera first')
            async with cameras.paused_for_settings(
                    session, roi_write=kind == 'roi', config_loaded=kind == 'load',
                    readout=readout) as manager:
                if kind == 'auto_exposure':
                    with session.capturing('auto_exposure') as cancel:
                        if cameras.superseded(session):
                            cancel.set()
                        result = await run_io(operation, manager, *args, cancel=cancel)
                else:
                    result = await run_io(operation, manager, *args)
                if result is False:
                    raise CameraError('Camera rejected the requested setting')
            if kind == 'roi':
                x, y, width, height = session.config.roi
                aligned = getattr(manager, '_roi_aligned', False)
                heading = 'ROI aligned to hardware' if aligned else 'ROI'
                cameras.notify(f'{heading}: {width}x{height} center ({x + width//2},{y + height//2})',
                               'warning' if aligned else 'info')
            # Capture this command's readback before releasing the operation lock.
            return result, session.config

    async def set_exposure(self, session, value, *, lease=None):
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError('Exposure must be positive and finite')
        _, config = await self._write(session, lambda cam: cam.set_exposure(float(value)), kind='exposure', lease=lease)
        return config.status.exposure_us

    async def set_gain(self, session, value, *, lease=None):
        if value is None or not math.isfinite(value):
            raise ValueError('Invalid gain')
        _, config = await self._write(session, lambda cam: cam.set_gain(value), kind='gain', lease=lease)
        return config.status.gain_value

    async def auto_expose(self, session, *, lease=None):
        result, config = await self._write(session, _auto_expose, kind='auto_exposure', lease=lease)
        actual = config.status.exposure_us
        # PVCAM returns whole microseconds. A relative tolerance can hide a
        # hardware tick on a long exposure.
        tolerance = 0.0 if config.status.backend == 'photometrics' else 1e-9
        if (isinstance(result, AutoExposureResult)
                and not math.isclose(result.exposure_us, actual, rel_tol=tolerance)):
            # A failed write or rollback leaves only the final readback authoritative.
            return replace(result, exposure_us=actual, peak_value=None,
                           status=AutoExposureStatus.EXPOSURE_WRITE_FAILED,
                           detail=f'{result.detail} Final exposure readback was {actual:.16g} us.'.strip())
        return result

    async def set_roi(self, session, cx, cy, width, height, *, lease=None):
        fields = cx, cy, width, height
        if not all(v is not None and math.isfinite(v) for v in fields):
            raise ValueError('ROI: enter both center coordinates, width and height')
        cx, cy, width, height = map(int, fields)
        x, y = cx - width // 2, cy - height // 2
        sw, sh = session.config.sensor_size
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > sw or y + height > sh:
            raise ValueError(f'ROI out of bounds (sensor {sw}x{sh})')
        _, config = await self._write(session, lambda cam: cam.set_roi(x, y, width, height),
                                      kind='roi', lease=lease)
        return config.roi

    async def reset_roi(self, session, *, lease=None):
        _, config = await self._write(session, lambda cam: cam.reset_roi(), kind='roi', lease=lease)
        return config.roi

    async def set_pixel_format(self, session, value, *, lease=None):
        if session.device.backend == 'photometrics':
            raise CameraError('Use readout settings to change pixel format')
        _, config = await self._write(session, lambda cam: cam.set_pixel_format(value), kind='format', lease=lease)
        if config.status.pixel_format != value:
            raise CameraError(f'Actual pixel format is {config.status.pixel_format}')

    async def set_readout(self, session, config, *, lease=None):
        _, actual = await self._write(session, set_readout, config, kind='readout', readout=config, lease=lease)
        for key in READOUT_INDICES:
            if config.get(key) is not None and actual.readout.get(key) != config[key]:
                raise CameraError(f'Readout mismatch for {key}')

    @property
    def config_path(self):
        return self.cameras.runtime_dir / 'camera_config.cfg'

    async def save_config(self, session, *, lease=None):
        result, _ = await self._write(session, save_config, self.config_path, kind='save', lease=lease)
        return result

    async def load_config(self, session, *, lease=None):
        result, _ = await self._write(session, load_config, self.config_path, kind='load', lease=lease)
        return result

    def clear_background(self, session: CameraSession, *, lease=None) -> None:
        cameras = self.cameras
        cameras._check(lease)
        if cameras.sessions.get(session.number) is not session:
            raise CameraError('Camera session has changed')
        session.cancel_capture(background_only=True)
        session.image.set_background(None)
        if cameras.active is session:
            cameras.measurements.invalidate()

    async def capture_background(self, session: CameraSession, *, lease=None) -> bool:
        cameras = self.cameras
        version, revision = session.image.background_version, session.revision
        async with cameras.operation('background', session, lease):
            if (session is not cameras.active or session.revision != revision
                    or not session.ready or session.image.background_version != version
                    or cameras.superseded(session)):
                return False
            stream = cameras.measurements
            session.busy = True
            stream.pause()
            token = stream.token
            try:
                with session.capturing('background') as cancel:
                    frame = await run_io(session.manager.capture_dark_frame, 10, cancel=cancel)
                    if frame is None or cancel.is_set():
                        return False
                    record = await run_io(BackgroundSnapshot.captured, frame, session.identity, session.config)
                    if (cancel.is_set() or token != stream.token or session.image.background_version != version
                            or cameras.superseded(session)):
                        return False
                    session.image.set_background(record)
                    return True
            finally:
                stream.resume()
                session.busy = False
