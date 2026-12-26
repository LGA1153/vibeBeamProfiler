"""Application health monitoring. No page is required to start or recover a camera."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from ._camera_base import AcquisitionHealth, CameraIdentityError
from .application_state import CameraSession
from .camera_operations import camera_log
from .preferences import matching_devices

if TYPE_CHECKING:
    from .camera_session import CameraSessionController


RECONNECT_ATTEMPT_DELAYS = (0.0, 5.0, 15.0, 30.0, 60.0)


def camera_stale_timeout(exposure_us: float) -> float:
    return max(5.0, 2.0 * max(float(exposure_us), 0.0) / 1_000_000.0 + 2.0)


def acquisition_fault_reason(health: AcquisitionHealth, exposure_us: float,
                             now: float | None = None, *,
                             expected_active: bool = True) -> str | None:
    if not expected_active:
        return None
    now = time.monotonic() if now is None else now
    if not health.is_open:
        return 'camera handle is closed'
    if not health.is_streaming:
        return 'acquisition is not running'
    if not health.thread_alive:
        return 'acquisition thread stopped'
    if health.last_error and health.consecutive_errors >= 3:
        return health.last_error
    reference = health.last_frame_time or health.stream_started_time
    if reference is not None and now - reference > camera_stale_timeout(exposure_us):
        return f'no new frame for {now - reference:.1f} s'
    return None


class CameraRecovery:
    def __init__(self, cameras: CameraSessionController):
        self.cameras = cameras
        self.delays = RECONNECT_ATTEMPT_DELAYS
        self.tasks: set[asyncio.Task] = set()

    def check(self) -> None:
        cameras = self.cameras
        source = cameras.active
        if (cameras.shutting_down or source is None or not source.desired_active
                or source.busy or source.recovery or source.phase != 'Active'):
            return
        # This is a snapshot under the camera's frame lock, never an SDK query.
        reason = acquisition_fault_reason(source.manager.get_acquisition_health(),
                                          source.config.status.exposure_us)
        if reason:
            camera_log(f'fault detected: {source.identity} {reason}')
            source.cancel_recovery = asyncio.Event()
            source.recovery = asyncio.create_task(self._recover(source, reason))
            self.tasks.add(source.recovery)
            source.recovery.add_done_callback(self.tasks.discard)

    async def _recover(self, source: CameraSession, reason: str) -> None:
        cameras = self.cameras
        identity = source.identity
        cancelled = source.cancel_recovery
        started = time.monotonic()
        try:
            async with cameras.operation_lock:
                if cancelled.is_set() or cameras.superseded(source):
                    return
                cameras.notify(f'Acquisition fault: {reason}', 'warning')
                await cameras.begin_recovery(source, reason)
            if identity is None:
                raise RuntimeError('No stable serial number or MAC')
            for index, offset in enumerate(self.delays, 1):
                remaining = started + offset - time.monotonic()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(cancelled.wait(), remaining)
                        return
                    except asyncio.TimeoutError:
                        pass
                async with cameras.operation_lock:
                    if cancelled.is_set() or cameras.superseded(source):
                        return
                    source.error = f'Attempt {index}/{len(self.delays)}. {reason}'
                    camera_log(f'recovery {index}/{len(self.delays)} for {identity} at {offset:g}s')
                    await cameras.scan()
                    if cancelled.is_set() or cameras.superseded(source):
                        return
                    matches = matching_devices(cameras.devices, identity)
                    if len(matches) > 1:
                        raise RuntimeError('Ambiguous camera identity')
                    if not matches:
                        if any(d.backend == source.device.backend and d.identity_hint
                               for d in cameras.devices):
                            raise RuntimeError('Passive scan cannot verify the original camera')
                        reason = cameras.scan_errors.get(source.device.backend, 'Camera unavailable')
                        continue
                    try:
                        await cameras.reopen(source, matches[0])
                    except Exception as exc:
                        if isinstance(exc, CameraIdentityError) or source.manager is not None:
                            raise
                        if cancelled.is_set() or cameras.superseded(source):
                            return
                        reason = str(exc)
                        source.phase, source.error = 'Recovering', reason
                        camera_log(f'cannot reopen {identity}: {exc}')
                        continue
                    if source.phase == 'Active':
                        cameras.notify('Camera reconnected automatically', 'positive')
                        camera_log(f'recovered {identity}')
                    return
            raise RuntimeError(f'Retries exhausted. {reason}')
        except Exception as exc:
            if not cancelled.is_set() and source.manager is None:
                source.phase = 'Disconnected'
                source.error = str(exc)
            source.desired_active = False
            if not cancelled.is_set() or source.manager is not None:
                camera_log(f'recovery stopped for {identity}: {exc}')
                cameras.notify(f'Recovery stopped. {exc}. Refresh and reconnect manually.', 'negative')
        finally:
            if source.recovery is asyncio.current_task():
                source.recovery = None

    async def finish(self) -> None:
        if self.tasks:
            await asyncio.gather(*self.tasks)
