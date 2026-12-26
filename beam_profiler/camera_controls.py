"""Hardware commands for an explicit camera session, independent of its view."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from ._camera_base import CameraError, CameraStopError
from .application_state import BackgroundSnapshot, CameraSession
from .camera_operations import (
    apply_readback, camera_log, load_config, read_camera_configuration, run_io,
    save_config, set_readout,
)
from .control import Lease

if TYPE_CHECKING:
    from .camera_session import CameraSessionController


def _auto_expose(manager):
    # Match the driver's settling delay. The coordinator owns any restart.
    time.sleep(0.2)
    return manager.auto_exposure()


class CameraControls:
    def __init__(self, cameras: CameraSessionController):
        self.cameras = cameras

    async def _write(self, session: CameraSession, operation, *args, pause=False,
                     requires_frames=False, lease: Lease | None = None):
        cameras = self.cameras
        revision = session.revision
        async with cameras.operation('settings', session, lease):
            if revision != session.revision or not session.ready:
                raise CameraError('Camera changed before the requested operation')
            active = cameras.active is session
            if requires_frames and not active:
                raise CameraError('Start the selected camera first')
            if active:
                cameras.measurements.pause()
            session.busy = True
            try:
                if pause and active:
                    await cameras._stop_driver(session, temporary=True)
                try:
                    if isinstance(operation, str):
                        result = await run_io(getattr(session.manager, operation), *args)
                    else:
                        result = await run_io(operation, session.manager, *args)
                    if result is False:
                        raise CameraError('Camera rejected the requested setting')
                except Exception:
                    await self._readback(session, operation, success=False)
                    raise
                await self._readback(session, operation, success=True)
                return result
            finally:
                try:
                    if active and cameras.active is session:
                        await self._resume(session, pause)
                finally:
                    session.busy = False

    async def _readback(self, session: CameraSession, operation, *, success: bool) -> None:
        cameras = self.cameras
        manager = session.manager
        if manager.stop_error:
            session.stop_required = True
            session.phase, session.error = 'Stop failed', manager.stop_error
            session.desired_active = False
            if cameras.active is session:
                cameras.measurements.select(None)
            raise CameraStopError(manager.stop_error)
        try:
            config = await run_io(read_camera_configuration, manager)
        except Exception as exc:
            # Without readback do not resume with the previous, possibly false settings.
            session.phase, session.error = 'Readback failed', str(exc)
            session.desired_active = False
            if cameras.active is session:
                cameras.measurements.select(None)
            if session.stop_required:
                await cameras._stop_driver(session)
                session.phase = 'Readback failed'
                session.error = str(exc)
            raise CameraError(f'Camera readback failed. Reconnect. {exc}') from exc
        roi_write = operation in ('set_roi', 'reset_roi')
        warnings = apply_readback(session, config, translate_reference=success and roi_write,
                                  config_loaded=operation is load_config)
        for warning in warnings:
            cameras.notify(warning, 'warning')
        if roi_write and success:
            if cameras.active is session:
                cameras.measurements.configure(max_width=min(512, config.status.width))
            x, y, width, height = config.roi
            aligned = getattr(manager, '_roi_aligned', False)
            heading = 'ROI aligned to hardware' if aligned else 'ROI'
            cameras.notify(f'{heading}: {width}x{height} center ({x + width//2},{y + height//2})',
                           'warning' if aligned else 'info')

    async def _resume(self, session: CameraSession, paused: bool) -> None:
        cameras = self.cameras
        if not paused:
            cameras.notify(cameras.measurements.resume(), 'warning')
            return
        if not session.desired_active or cameras.superseded(session):
            # The queued Stop, switch or release commits the user's intent.
            # Keep it visible to that command, including preference handling.
            cameras.measurements.select(None)
            return
        try:
            await cameras._start(session)
        except Exception as exc:
            session.desired_active = False
            cameras.measurements.select(None)
            camera_log(f'Cannot resume {session.identity}: {exc}')
            raise

    async def set_exposure(self, session, value, *, lease=None):
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError('Exposure must be positive and finite')
        await self._write(session, 'set_exposure', float(value),
                          pause=session.device.backend == 'photometrics', lease=lease)
        return session.config.status.exposure_us

    async def set_gain(self, session, value, *, lease=None):
        if value is None or not math.isfinite(value):
            raise ValueError('Invalid gain')
        await self._write(session, 'set_gain', value,
                          pause=session.device.backend == 'photometrics', lease=lease)
        return session.config.status.gain_value

    async def auto_expose(self, session, *, lease=None):
        return await self._write(session, _auto_expose, pause=True, requires_frames=True, lease=lease)

    async def set_roi(self, session, cx, cy, width, height, *, lease=None):
        fields = cx, cy, width, height
        if not all(v is not None and math.isfinite(v) for v in fields):
            raise ValueError('ROI: enter both center coordinates, width and height')
        cx, cy, width, height = map(int, fields)
        x, y = cx - width // 2, cy - height // 2
        sw, sh = session.config.sensor_size
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > sw or y + height > sh:
            raise ValueError(f'ROI out of bounds (sensor {sw}x{sh})')
        await self._write(session, 'set_roi', x, y, width, height,
                          pause=True, lease=lease)
        return session.config.roi

    async def reset_roi(self, session, *, lease=None):
        await self._write(session, 'reset_roi', pause=True, lease=lease)
        return session.config.roi

    async def set_pixel_format(self, session, value, *, lease=None):
        if session.device.backend == 'photometrics':
            raise CameraError('Use readout settings to change pixel format')
        await self._write(session, 'set_pixel_format', value,
                          pause=True, lease=lease)
        if session.config.status.pixel_format != value:
            raise CameraError(f'Actual pixel format is {session.config.status.pixel_format}')

    async def set_readout(self, session, config, *, lease=None):
        await self._write(session, set_readout, config, pause=True, lease=lease)
        for key in ('port', 'speed_index', 'gain_index'):
            if config.get(key) is not None and session.config.readout.get(key) != config[key]:
                raise CameraError(f'Readout mismatch for {key}')

    @property
    def config_path(self):
        return self.cameras.runtime_dir / 'camera_config.cfg'

    async def save_config(self, session, *, lease=None):
        return await self._write(session, save_config, self.config_path, pause=True, lease=lease)

    async def load_config(self, session, *, lease=None):
        if not self.config_path.is_file():
            raise FileNotFoundError(f'Camera config not found: {self.config_path}')
        return await self._write(session, load_config, self.config_path, pause=True, lease=lease)

    def clear_background(self, session: CameraSession, *, lease=None) -> None:
        cameras = self.cameras
        cameras._check(lease)
        if cameras.sessions.get(session.number) is not session:
            raise CameraError('Camera session has changed')
        session.image.set_background(None)
        if cameras.active is session:
            cameras.measurements.invalidate()

    async def capture_background(self, session: CameraSession, *, lease=None) -> bool:
        cameras = self.cameras
        version, revision = session.image.background_version, session.revision
        async with cameras.operation('background', session, lease):
            if (session is not cameras.active or session.revision != revision
                    or not session.ready or session.image.background_version != version):
                return False
            stream = cameras.measurements
            session.busy = True
            stream.pause()
            token = stream.token
            try:
                frame = await run_io(session.manager.capture_dark_frame, 10)
                if frame is None:
                    return False
                record = await run_io(BackgroundSnapshot.captured, frame, session.identity, session.config)
                if (token != stream.token or session.image.background_version != version
                        or cameras.superseded(session)):
                    return False
                session.image.set_background(record)
                return True
            finally:
                stream.resume()
                session.busy = False
