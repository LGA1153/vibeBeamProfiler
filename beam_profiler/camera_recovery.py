"""Application health monitoring. No page is required to start or recover a camera."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from ._camera_base import AcquisitionHealth, CameraIdentityError, frame_interval_seconds
from .application_state import CameraSession
from .camera_operations import OpenSuperseded, camera_log
from .preferences import matching_devices

if TYPE_CHECKING:
    from .camera_session import CameraSessionController


RECONNECT_ATTEMPT_DELAYS = (0.0, 5.0, 15.0, 30.0, 60.0)


def camera_stale_timeout(exposure_us: float, frame_rate: float | None = None) -> float:
    return max(5.0, 2.0 * frame_interval_seconds(exposure_us, frame_rate) + 2.0)


def acquisition_fault_reason(health: AcquisitionHealth, exposure_us: float,
                             now: float | None = None, *,
                             expected_active: bool = True, frame_rate: float | None = None) -> str | None:
    if not expected_active:
        return None
    now = time.monotonic() if now is None else now
    if not health.is_open:
        return 'camera handle is closed'
    if not health.is_streaming:
        return 'acquisition is not running'
    if not health.thread_alive:
        return (f'acquisition thread stopped: {health.last_error}' if health.last_error
                else 'acquisition thread stopped')
    if health.last_error and health.consecutive_errors >= 3:
        return health.last_error
    reference = health.last_frame_time or health.stream_started_time
    if reference is not None and now - reference > camera_stale_timeout(exposure_us, frame_rate):
        return f'no new frame for {now - reference:.1f} s'
    return None


class CameraRecovery:
    def __init__(self, cameras: CameraSessionController):
        self.cameras = cameras
        self.delays = RECONNECT_ATTEMPT_DELAYS
        self.tasks: set[asyncio.Task] = set()

    def _current_fault(self, source: CameraSession) -> str | None:
        cameras = self.cameras
        if (cameras.shutting_down or cameras.active is not source or not source.desired_active
                or source.busy or source.phase != 'Active'):
            return None
        # This is a snapshot under the camera's frame lock, never an SDK query.
        status = source.config.status
        return acquisition_fault_reason(source.manager.get_acquisition_health(),
                                        status.exposure_us, frame_rate=status.frame_rate)

    def check(self) -> None:
        source = self.cameras.active
        if source is None or source.recovery:
            return
        reason = self._current_fault(source)
        if reason:
            camera_log(f'fault detected: {source.identity} {reason}')
            source.cancel_recovery = asyncio.Event()
            source.recovery = asyncio.create_task(self._recover(source))
            self.tasks.add(source.recovery)
            source.recovery.add_done_callback(self.tasks.discard)

    async def _recover(self, source: CameraSession) -> None:
        cameras = self.cameras
        identity = source.identity
        cancelled = source.cancel_recovery
        started = time.monotonic()
        try:
            async with cameras.operation_lock:
                if cancelled.is_set() or cameras.superseded(source):
                    return
                # Another SDK operation can hold the lock long enough for a
                # transient timeout or series of errors to clear on its own.
                reason = self._current_fault(source)
                if not reason:
                    return
                cameras.notify(f'Acquisition fault: {reason}', 'warning')
                await cameras.begin_recovery(source, reason)
            if identity is None:
                raise RuntimeError('No stable serial number or MAC')
            index = 0
            while index < len(self.delays):
                offset = self.delays[index]
                remaining = started + offset - time.monotonic()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(cancelled.wait(), remaining)
                        return
                    except asyncio.TimeoutError:
                        pass
                async with cameras.operation_lock:
                    if cancelled.is_set() or cameras.shutting_down:
                        return
                    # Yield the lock to queued commands. An interruption alone
                    # neither cancels recovery nor consumes a retry.
                    if cameras.superseded(source):
                        continue
                    attempt = f'{index + 1}/{len(self.delays)}'
                    source.error = f'Attempt {attempt}. {reason}'
                    camera_log(f'recovery {attempt} for {identity} at {offset:g}s')
                    await cameras.scan()
                    if cancelled.is_set() or cameras.superseded(source):
                        continue
                    matches = matching_devices(cameras.discovery_targets, identity)
                    if len(matches) > 1:
                        raise RuntimeError('Ambiguous camera identity')
                    if not matches:
                        if any(d.backend == source.device.backend and d.identity_hint
                               for d in cameras.devices):
                            raise RuntimeError('Passive scan cannot verify the original camera')
                        reason = cameras.scan_errors.get(source.device.backend, 'Camera unavailable')
                        index += 1
                        continue
                    try:
                        restored = await cameras.reopen(source, matches[0])
                    except OpenSuperseded:
                        continue
                    except Exception as exc:
                        if isinstance(exc, CameraIdentityError) or source.manager is not None:
                            raise
                        if cancelled.is_set() or cameras.superseded(source):
                            continue
                        reason = str(exc)
                        source.phase, source.error = 'Recovering', reason
                        camera_log(f'cannot reopen {identity}: {exc}')
                        index += 1
                        continue
                    if source.phase == 'Active':
                        if restored:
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
