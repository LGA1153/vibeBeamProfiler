"""Coordinate camera ownership, intent, and the one live analysis stream."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
import logging
from pathlib import Path
from typing import Literal

from .camera import DeviceInfo, enumerate_all_devices_with_errors, get_camera_class
from ._camera_base import CameraError, CameraIdentityError, CameraNotAvailable, CameraStopError
from ._gentl_discovery import producer_key
from .application_state import (
    AnalysisProfile, CameraConfiguration, CameraSession, DisplayOptions, ImageState,
    PendingConnection, SavedCamera,
)
from .camera_operations import (
    OpenSuperseded, apply_connection, apply_readback, camera_log, check_restoration,
    complete_operation, detect_pixel_pitch, open_verified, read_camera_configuration,
    restore_configuration, run_io,
)
from .camera_recovery import CameraRecovery
from .control import Control, Lease
from .camera_controls import CameraControls
from .display_preferences import DisplayPreferences
from .measurements import Measurements
from .preferences import StartupPreferences, matching_devices, startup_target


@dataclass(eq=False)
class _Request:
    action: str
    target: CameraSession | None
    lease: Lease | None


class StartAfterConnectError(CameraError):
    """The connection is usable and the operator can retry Start in place."""

    def __init__(self, session: CameraSession):
        self.session = session
        super().__init__(f'Camera #{session.number} connected in standby. '
                         f'Automatic start failed. {session.error}. Retry Start.')


def same_device(a: DeviceInfo, b: DeviceInfo) -> bool:
    """Do not rely on the discovery index, even after a failed release."""
    different_producers = a.backend == b.backend == 'gentl' and producer_key(a) != producer_key(b)
    if a.backend != b.backend or different_producers:
        if 'gentl' not in (a.backend, b.backend) or 'usb' in (a.backend, b.backend):
            return False
        # A selection key is local to its producer. Different routes can
        # only distinguish physical devices with comparable, verified IDs.
        b = replace(b, backend=a.backend)
        if (a.identity_hint or b.identity_hint or not (a.stable_id and b.stable_id)
                or (a.stable_id == a.mac_id) != (b.stable_id == b.mac_id)):
            return True
    if a.camera_name and a.camera_name == b.camera_name:
        return True
    if a.stable_id and a.stable_id == b.stable_id:
        return True
    if a.mac_id and a.mac_id == b.mac_id:
        return True
    # With no stable ID or distinct backend selection key, a second open
    # cannot be proved to target a different physical camera.
    return not (a.stable_id and b.stable_id) and not (a.camera_name and b.camera_name)


class CameraSessionController:
    """All transitions run on the event loop. Native calls are awaited under one lock."""

    def __init__(self, runtime_dir: Path, *, demo: bool = False):
        self.demo = demo
        self.runtime_dir = runtime_dir
        self.preferences = StartupPreferences()
        self._unsaved = False
        self._preference_lock = asyncio.Lock()
        self.control = Control()
        self.measurements = Measurements(demo)
        self.display = DisplayOptions()
        self.demo_image = ImageState()
        self.profiles: dict[str, AnalysisProfile] = {}
        self.display_units: dict[str, str] = {}
        self.operation_lock = asyncio.Lock()
        self._waiting: list[_Request] = []
        self.drivers: dict[str, type] | None = None
        self.initialization_errors: dict[str, str] = {}
        self.devices: list[DeviceInfo] = []
        self.scan_errors: dict[str, str] = {}
        self.sessions: dict[int, CameraSession] = {}
        self._next_number = 1
        self._cache: dict[str, SavedCamera] = {}
        self.recovery = CameraRecovery(self)
        self.controls = CameraControls(self)
        self.notifications = deque(maxlen=100)
        self.startup_error = ''
        self.shutting_down = False

    @property
    def active(self) -> CameraSession | None:
        return self.measurements.active

    @property
    def held_count(self) -> int:
        return sum(s.manager is not None for s in self.sessions.values())

    @property
    def discovery_targets(self) -> list[DeviceInfo]:
        """Retain the original backend for recovery without adding duplicate UI rows."""
        return self.devices + [d.fallback for d in self.devices if d.fallback is not None]

    @property
    def preferences_path(self) -> Path:
        return self.runtime_dir / 'user_settings.json'

    def notify(self, message: str, kind: str = 'info') -> None:
        if message:
            self.notifications.append((message, kind))
            level = {'negative': logging.ERROR, 'warning': logging.WARNING}.get(kind, logging.INFO)
            logging.getLogger(__name__).log(level, message)

    def take_notifications(self, lease: Lease) -> list[tuple[str, str]]:
        self.control.check(lease)
        messages = list(self.notifications)
        self.notifications.clear()
        return messages

    def _check(self, lease: Lease | None) -> None:
        # Only application-owned operations omit the lease.
        if lease is not None:
            self.control.check(lease)
        if self.shutting_down:
            raise CameraError('Application is shutting down')

    def _queued(self, action: str, target: CameraSession | None = None) -> bool:
        return any(r.action == action and (target is None or r.target is target)
                   and (r.lease is None or r.lease is self.control.owner) for r in self._waiting)

    def releasing(self, session: CameraSession | None) -> bool:
        return (self.shutting_down or self._queued('quit') or self._queued('disconnect_all')
                or (session is not None and self._queued('disconnect', session)))

    def superseded(self, session: CameraSession) -> bool:
        """Called on the event loop after each uninterruptible recovery step."""
        if (self.releasing(session) or self._queued('stop', session)
                or self._queued('reconnect', session)):
            return True
        return any(other is not session and other.phase == 'Standby'
                   and self._queued('start', other) and not self.releasing(other)
                   for other in self.sessions.values())

    @asynccontextmanager
    async def operation(self, action: str, session: CameraSession | None, lease: Lease | None):
        self._check(lease)
        request = _Request(action, session, lease)
        self._waiting.append(request)
        try:
            # A frame wait owns the lock but need not delay a
            # requested stop, switch or release through a long exposure.
            active = self.active
            if active and self.superseded(active):
                active.cancel_capture()
            await self.operation_lock.acquire()
        finally:
            self._waiting.remove(request)
        previous = self.preferences
        try:
            self._check(lease)
            if action not in ('quit', 'disconnect', 'disconnect_all', 'stop') and self.releasing(session):
                raise CameraError('Operation superseded by release')
            if session and self.sessions.get(session.number) is not session and action != 'disconnect':
                raise CameraError('Camera session has changed')
            yield
        finally:
            self.operation_lock.release()
            try:
                if (session and action in ('settings', 'reconnect')
                        and session.desired_active and session.phase == 'Standby'):
                    await complete_operation(self._finish_pause(session))
            finally:
                if previous is not self.preferences:
                    await self.flush_preferences()

    async def _finish_pause(self, session: CameraSession) -> None:
        """Let pending commands run first. They can lose their lease or target."""
        while not self.shutting_down:
            async with self.operation_lock:
                if not session.desired_active or session.phase != 'Standby':
                    return
                if not self.superseded(session):
                    await self.resume(session)
                    return

    async def resume(self, session: CameraSession) -> None:
        """Restart the paused source unless a stop, switch or release is pending."""
        if not session.desired_active or self.superseded(session):
            if self.active is session:
                self.measurements.select(None)
            return
        try:
            await self._start(session)
        except Exception as exc:
            session.desired_active = False
            if self.active is session:
                self.measurements.select(None)
            camera_log(f'Cannot resume {session.identity}: {exc}')
            raise

    @asynccontextmanager
    async def paused_for_settings(self, session: CameraSession, *, roi_write=False,
                                  readout: dict | None = None):
        """Always verify a write before restarting, even if the SDK rejected it."""
        active = self.active is session
        session.busy = True
        try:
            if active:
                self.measurements.pause()
                await self._stop_driver(session, temporary=True)
            success = False
            try:
                yield session.manager
                success = True
            finally:
                # A rejected speed or gain write may have changed the port.
                await self._refresh_configuration(
                    session, translate_reference=success and roi_write, readout=readout)
        finally:
            try:
                # A failed stop or readback detaches the source from analysis.
                if active and self.active is session:
                    await self.resume(session)
            finally:
                session.busy = False

    def _acquisition_failed(self, session: CameraSession, phase: Literal['Stop failed', 'Readback failed'],
                            error: str) -> None:
        """A failed stop retains the acquisition guard until an explicit retry."""
        if self.active is session:
            self.measurements.select(None)
        session.phase, session.error = phase, error
        # Even a standby edit must revert to the last verified values on failure.
        session.revision += 1
        session.stop_required = phase == 'Stop failed'
        session.desired_active = False

    async def _refresh_configuration(self, session: CameraSession, *, translate_reference=False,
                                     readout: dict | None = None) -> None:
        """Adopt a verified snapshot after a settings operation or a Stop retry."""
        manager = session.manager
        if manager.stop_error:
            self._acquisition_failed(session, 'Stop failed', manager.stop_error)
            raise CameraStopError(manager.stop_error)
        pending = session.pending_connection
        required = dict(session.config.readout) if session.config else {}
        if pending:
            required.update(pending.confirmed_readout)
        if readout:
            required.update({key: value for key, value in readout.items() if value is not None})
        try:
            config = await run_io(read_camera_configuration, manager, required_readout=required)
        except Exception as exc:
            self._acquisition_failed(session, 'Readback failed', str(exc))
            raise CameraError(f'Camera readback failed. Reconnect. {exc}') from exc
        if pending:
            # Both starting and stopping failed during open. Only this fresh
            # snapshot can now authorize a cached background or reference.
            self._finish_connection(session, config)
            self.startup_error = ''
            choice = pending.previous_choice
            if choice is not None and choice.last_camera == self.preferences.last_camera:
                self._remember(self.preferences.opened(session.device, False))
            return
        warnings = apply_readback(session, config, translate_reference=translate_reference)
        for warning in warnings:
            self.notify(warning, 'warning')

    async def scan(self) -> None:
        self.devices, errors = await run_io(
            enumerate_all_devices_with_errors, allow_camera_open=False, drivers=self.drivers)
        self.scan_errors = {**self.initialization_errors, **errors}
        for backend, detail in errors.items():
            camera_log(f'{backend} scan failed: {detail}')

    async def refresh(self, *, lease: Lease | None = None) -> None:
        async with self.operation('refresh', None, lease):
            if not self.demo:
                await self.scan()

    def _remember(self, preferences: StartupPreferences) -> None:
        if self.demo or (self.preferences == preferences and not self._unsaved):
            return
        self.preferences = preferences
        self._unsaved = True

    async def flush_preferences(self) -> None:
        """Serialize disk writes independently of the SDK. The latest choice wins."""
        async with self._preference_lock:
            while self._unsaved:
                choice = self.preferences
                try:
                    await run_io(choice.write, self.preferences_path)
                except OSError as exc:
                    camera_log(f'Cannot save camera preferences: {exc}')
                    self.notify('Could not save camera preferences. See terminal.', 'warning')
                    return
                self._unsaved = self.preferences != choice

    async def set_restore(self, enabled: bool, *, lease: Lease | None = None) -> None:
        async with self.operation('preference', None, lease):
            self._remember(replace(self.preferences, restore_last_camera=enabled))

    def display_preferences(self) -> DisplayPreferences:
        """Detach mutable event-loop state before sending it to an I/O worker."""
        return DisplayPreferences(replace(self.display), self.measurements.options.gaussian,
                                  self.profiles.copy(), self.display_units.copy())

    def restore_display(self, settings: DisplayPreferences) -> None:
        self.display = replace(settings.display)
        self.profiles = settings.profiles.copy()
        self.display_units = settings.units.copy()
        self.measurements.configure(gaussian=settings.gaussian, **asdict(self.profile_for(None)))

    def _source_key(self, session: CameraSession | None) -> str | None:
        if session is None:
            return 'demo' if self.demo else 'default'
        if (session.unverified_handle or session.device.identity_hint
                or session.device.backend == 'usb' or session.config is None):
            return None
        return session.identity

    def profile_for(self, session: CameraSession | None) -> AnalysisProfile:
        if session is not None:
            return session.image.profile
        return self.profiles.get(self._source_key(None), AnalysisProfile())

    def set_profile(self, session: CameraSession | None, *, lease: Lease, **changes) -> None:
        self._check(lease)
        if self.active is not None and session is not self.active:
            raise CameraError('Camera session has changed')
        profile = replace(self.profile_for(session), **changes)
        self.measurements.configure(**asdict(profile))
        if session is not None:
            session.image.profile = profile
        key = self._source_key(session)
        if key:
            self.profiles[key] = profile

    def set_unit(self, session: CameraSession | None, unit: str, *, lease: Lease) -> None:
        self._check(lease)
        if session is None and not self.demo:
            return
        image = session.image if session else self.demo_image
        image.set_unit(unit)
        key = self._source_key(session)
        if key:
            self.display_units[key] = unit

    def _restore_unit(self, session: CameraSession | None) -> None:
        image = session.image if session else self.demo_image
        unit = self.display_units.get(self._source_key(session))
        if unit and (unit == 'px' or image.pixel_size_um is not None):
            image.set_unit(unit)

    async def set_pixel_pitch(self, session: CameraSession | None, value: float | None, *,
                              lease: Lease | None = None) -> None:
        """Apply a display edit immediately, without locking or writing to the camera."""
        self._check(lease)
        if self.demo:
            self.demo_image.set_pitch(value)
            self._restore_unit(None)
            return
        if (session is None or self.sessions.get(session.number) is not session
                or session.config is None or session.unverified_handle):
            raise CameraError('Camera session has changed')
        session.image.set_pitch(value)
        self._restore_unit(session)
        identity = session.identity
        if identity and session.device.backend != 'usb' and not session.device.identity_hint:
            self._remember(self.preferences.with_pitch(identity, session.image.manual_pitch_um))
            await self.flush_preferences()

    async def startup(self, requested: int | None) -> None:
        if self.demo:
            return
        try:
            self.preferences = await run_io(StartupPreferences.read, self.preferences_path)
        except (OSError, ValueError) as exc:
            self.notify(f'Cannot read startup preferences. {exc}', 'warning')
        try:
            await self.refresh()
            choices = self.devices if requested is not None else self.discovery_targets
            device, active = startup_target(self.preferences, choices, requested)
            if device is not None:
                saved = self.preferences.last_camera if requested is None else None
                await self.connect(device, start=active, initialize=requested is not None,
                                   restore_identity=saved.identity if saved else None)
        except Exception as exc:
            self.startup_error = str(exc)
            self.notify(f'Camera startup failed. {exc}', 'negative')

    def conflicting_session(self, device: DeviceInfo,
                            current: CameraSession | None = None) -> CameraSession | None:
        """A failed identity check can leave a handle for a different physical device."""
        for owner in self.sessions.values():
            if owner is current:
                continue
            pair = {owner.device.backend, device.backend}
            uncertain = owner.unverified_handle and (len(pair) == 1 or 'gentl' in pair and 'usb' not in pair)
            if uncertain or same_device(owner.device, device):
                return owner
        return None

    def _validate(self, device: DeviceInfo, current: CameraSession | None = None) -> None:
        targets = self.discovery_targets
        if self.demo or device not in targets:
            raise CameraError('Camera selection changed. Refresh devices.')
        if device.stable_id and sum(d.matches_identity(device.stable_id) for d in targets) > 1:
            raise CameraIdentityError('Ambiguous camera identity. Refresh devices.')
        owner = self.conflicting_session(device, current)
        if owner is not None:
            if owner.unverified_handle:
                raise CameraError('Release the unverified handle before opening this backend again')
            raise CameraError('Camera already owned or cannot be distinguished from an owned device')

    async def connect(self, device: DeviceInfo, *, start: bool = False,
                      initialize: bool = False, lease: Lease | None = None,
                      restore_identity: str | None = None) -> CameraSession:
        async with self.operation('connect', None, lease):
            if not restore_identity and device not in self.devices:
                raise CameraError('Camera selection changed. Refresh devices.')
            self._validate(device)
            # A manual Connect must verify the new handle before interrupting
            # the live source. Keep the new connection if switching fails.
            switch = start and (lease is not None or bool(self.sessions))
            session = CameraSession(self._next_number, device)
            self._next_number += 1
            self.sessions[session.number] = session
            try:
                await self._open(session, device, initialize=initialize, start=start and not switch,
                                 restore_identity=restore_identity, lease=lease)
            except Exception:
                if session.manager is None:
                    self.sessions.pop(session.number)
                raise
            self.startup_error = ''
            self._remember(self.preferences.opened(session.device, session.desired_active))
            if switch and not self.superseded(session):
                try:
                    await self._switch(session)
                except Exception as exc:
                    if session.phase == 'Standby' and session.error:
                        raise StartAfterConnectError(session) from exc
                    raise
            return session

    async def _identify_camera(self, session: CameraSession, device: DeviceInfo, *,
                               original: str | None, initialize: bool) -> tuple[DeviceInfo, str | None]:
        """Return the live identity and any MAC explicitly verified on the handle."""
        # A newly visible serial must not displace the MAC that authorized a
        # restore. The same rule applies to cached settings on a manual open.
        mac = device.mac_id
        selection = device
        if mac and mac != device.stable_id:
            pitches = self.preferences.manual_pitch_um
            cached = not initialize and mac in self._cache and device.stable_id not in self._cache
            manual = mac in pitches and device.stable_id not in pitches
            display = any(mac in choices and device.stable_id not in choices
                          for choices in (self.profiles, self.display_units))
            use_mac_cache = (not original and (cached or manual or display)
                             and matching_devices(self.discovery_targets, mac) == [device])
            if original == mac or use_mac_cache:
                selection = replace(device, serial='')

        actual = await run_io(open_verified, session.manager, selection, initialize)
        if selection is not device:
            device.verify_identity(actual.backend, actual.serial, actual.mac)
        # A manual PVCAM retry can use a name to locate the candidate, but
        # the original serial must still match before any settings are restored.
        if original and not actual.matches_identity(original):
            raise CameraIdentityError('Camera identity changed or unavailable. Refresh devices.')
        identity = actual.stable_id
        if identity and any(d != device and d.matches_identity(identity) for d in self.discovery_targets):
            raise CameraIdentityError('Ambiguous camera identity. Refresh devices.')
        if self.conflicting_session(actual, session):
            raise CameraError('Camera is already owned')
        return actual, mac if selection.stable_id == mac else None

    async def _open(self, session: CameraSession, device: DeviceInfo, *,
                    initialize: bool = False, start: bool = False,
                    restore_identity: str | None = None,
                    lease: Lease | None = None,
                    retry: Literal['automatic', 'manual'] | None = None) -> bool:
        """Retain handles until confirmed closed. Return whether all settings matched."""
        if session.manager is not None:
            raise CameraError('Previous handle has not been released')
        self._validate(device, session)
        session.phase, session.error = 'Opening', ''

        def check_intent():
            # A manual reconnect may end in standby after Stop. A pending
            # release should prevent further writes on every kind of open.
            interrupted = self.superseded(session) if retry == 'automatic' else self.releasing(session)
            if interrupted:
                raise OpenSuperseded('Open superseded by a newer request')

        try:
            driver = (get_camera_class(device.backend) if self.drivers is None
                      else self.drivers[device.backend])
            manager = driver()
            session.manager = manager
            session.unverified_handle = True
            actual, verified_mac = await self._identify_camera(
                session, device, original=session.identity if retry else restore_identity,
                initialize=initialize)
            identity = actual.stable_id
            saved = None
            from_cache = False
            if identity and not initialize:
                if session.config and actual.matches_identity(session.identity):
                    saved = SavedCamera(session.config, session.image)
                else:
                    saved = self._cache.get(identity)
                    if saved is None and verified_mac:
                        saved = self._cache.get(verified_mac)
                    from_cache = saved is not None
            session.device = actual
            session.unverified_handle = False
            check_intent()
            issues = {}
            if saved:
                issues = await run_io(restore_configuration, manager, saved.config)
            elif initialize and 'roi' in manager.controls:
                await run_io(manager.reset_roi)
            check_intent()
            config = await run_io(read_camera_configuration, manager,
                                  required_readout=saved.config.readout if saved else None)
            check_intent()
            detected_pitch = await run_io(detect_pixel_pitch, manager, config.status, actual.model)
            check_intent()
            # A failed restart must not replace the next retry's target or
            # discard a compatible background or alignment reference.
            session.pending_connection = PendingConnection(
                selected=device, verified_mac=verified_mac, saved=saved, from_cache=from_cache,
                failures=issues, confirmed_readout=config.readout.copy(), detected_pitch=detected_pitch,
                previous_choice=self.preferences if retry != 'automatic' else None)
            # A pending Stop during manual reconnect keeps the handle in standby.
            acquiring = start and not (retry == 'manual' and self.superseded(session))
            if acquiring:
                await self._start_driver(session, config)
                check_intent()
            restored = self._finish_connection(session, config)
            if acquiring:
                self._activate(session)
            else:
                session.phase = 'Standby'
            camera_log(f'Connected #{session.number} {actual.model} ({session.phase}) '
                       f'{identity or "unidentified"}')
            return restored
        except Exception as exc:
            # Limit fallback to the initial handle acquisition. A failure
            # after verification belongs to the selected SDK and its settings.
            unavailable = (isinstance(exc, CameraNotAvailable)
                           and (session.manager is None or session.unverified_handle))
            if session.phase != 'Stop failed':
                await self._release(session)
            if (unavailable and device.fallback and not retry and not restore_identity
                    and session.manager is None and not self.releasing(session)):
                self._check(lease)
                self.notify(f'{device.backend} unavailable. Trying GenTL for {device.model}. {exc}',
                            'warning')
                session.device = device.fallback
                return await self._open(session, device.fallback, initialize=initialize, start=start,
                                        lease=lease)
            raise

    def _finish_connection(self, session: CameraSession, config: CameraConfiguration) -> bool:
        """Adopt image state exactly once, including after a failed Stop is retried."""
        pending = session.pending_connection
        assert pending is not None
        saved, issues = pending.saved, pending.failures
        if saved:
            issues = check_restoration(saved.config, config, issues)
        actual, identity = session.device, session.identity
        manual = None
        if identity and actual.backend != 'usb' and not actual.identity_hint:
            pitches = self.preferences.manual_pitch_um
            manual = pitches.get(identity)
            mac = pending.verified_mac
            if mac and mac != identity and mac in pitches:
                # Move a MAC-only override only after verifying both IDs on this handle.
                if manual is None:
                    manual = pitches[mac]
                self._remember(self.preferences.with_pitch(mac, None).with_pitch(identity, manual))
            if mac and mac != identity:
                for choices in (self.profiles, self.display_units):
                    if mac in choices:
                        choices.setdefault(identity, choices.pop(mac))
        warnings = apply_connection(session, config, saved, issues, from_cache=pending.from_cache,
                                    detected_pitch=pending.detected_pitch, manual_pitch_um=manual)
        if saved is None:
            session.image.profile = self.profiles.get(self._source_key(session), self.profile_for(None))
            self._restore_unit(session)
        session.pending_connection = None
        if actual.backend == 'photometrics' and identity:
            session.manager.remember_device_info(actual)
            self.devices = [actual if d == pending.selected else d for d in self.devices]
        if identity:
            # Release the old cache only once the live session owns the image.
            self._cache.pop(identity, None)
            if pending.verified_mac and pending.verified_mac != identity:
                self._cache.pop(pending.verified_mac, None)
        else:
            warnings.append('No verified camera identity. Automatic recovery and cache disabled.')
        for message in warnings:
            self.notify(message, 'warning')
        return not issues

    async def start(self, session: CameraSession, *, lease: Lease | None = None) -> None:
        async with self.operation('start', session, lease):
            if self.active is session:
                return
            if session.phase != 'Standby' or session.manager is None:
                raise CameraError('Connect the target camera before starting')
            await self._switch(session)

    async def _switch(self, session: CameraSession) -> None:
        """Connect and Start share one serialized stop-before-start transition."""
        for other in self.sessions.values():
            if other is session or not (other.recovery or other.desired_active):
                continue
            other.cancel()
            self._remember(self.preferences.update_target(other.device, False))
            if other.manager is not None:
                await self._stop_driver(other)
            else:
                other.phase, other.error = 'Disconnected', 'Recovery cancelled by switch'
        if self.releasing(session) or self._queued('stop', session):
            return
        await self._start(session)
        self._remember(self.preferences.update_target(session.device, True))

    async def stop(self, session: CameraSession, *, lease: Lease | None = None) -> None:
        async with self.operation('stop', session, lease):
            session.cancel()
            try:
                if session.manager is None:
                    session.phase, session.error = 'Disconnected', 'Recovery cancelled'
                else:
                    retry = session.phase == 'Stop failed'
                    await self._stop_driver(session)
                    if retry:
                        # An interrupted single grab may have changed exposure
                        # before the driver failed to confirm the stop.
                        session.busy = True
                        try:
                            await self._refresh_configuration(session)
                        finally:
                            session.busy = False
            finally:
                self._remember(self.preferences.update_target(session.device, False))

    def _reconnect_target(self, session: CameraSession) -> DeviceInfo:
        """Only manual retries may locate a candidate by its PVCAM name."""
        matches = matching_devices(self.discovery_targets, session.identity)
        if session.device.camera_name and not matches:
            matches = [d for d in self.discovery_targets
                       if d.backend == session.device.backend
                       and (not d.stable_id or d.stable_id == session.identity)
                       and d.camera_name == session.device.camera_name]
        if len(matches) != 1 or not session.identity:
            raise CameraError('Original identity unavailable. Disconnect and select a camera.')
        return matches[0]

    async def reconnect(self, session: CameraSession, *, lease: Lease | None = None) -> None:
        """Explicit retry of a known session, including an unreleased handle."""
        async with self.operation('reconnect', session, lease):
            active = session.desired_active
            session.cancel()
            await self._release(session)
            session.desired_active = active
            try:
                while not self.releasing(session):
                    await self.scan()
                    if self.releasing(session):
                        break
                    try:
                        await self._open(session, self._reconnect_target(session),
                                         start=active, retry='manual')
                    except OpenSuperseded:
                        # A queued release may have lost its lease during the
                        # late handle's cleanup. Recheck before giving up.
                        continue
                    self._remember(self.preferences.opened(session.device, active))
                    return
                session.desired_active = False
            except Exception as exc:
                session.desired_active = False
                if session.manager is None:
                    session.phase, session.error = 'Disconnected', str(exc)
                raise

    async def _start(self, session: CameraSession) -> None:
        await self._start_driver(session, session.config)
        self._activate(session)

    async def _start_driver(self, session: CameraSession, config: CameraConfiguration) -> None:
        """Verify native startup before publishing the new configuration to analysis."""
        if any(s.stop_required for s in self.sessions.values()):
            raise CameraStopError('Confirm the previous camera has stopped before starting')
        session.phase, session.error = 'Starting', ''
        session.stop_required = True
        try:
            status = config.status
            session.manager.expect_frame_format(*config.roi[2:], status.pixel_format_value,
                                                exposure_us=status.exposure_us,
                                                frame_rate=status.frame_rate)
            await run_io(session.manager.start_streaming)
            if not session.manager.is_streaming:
                raise CameraError('Driver did not start acquisition')
        except Exception as exc:
            await self._stop_driver(session)
            session.phase, session.error = 'Standby', str(exc)
            raise

    def _activate(self, session: CameraSession) -> None:
        session.phase, session.desired_active = 'Active', True
        session.revision += 1
        if self.active is not session:
            # The previous stream is stopped. Install the profile before waking analysis.
            self.measurements.configure(**asdict(session.image.profile))
        self.measurements.select(session)
        camera_log(f'Acquisition started on #{session.number} {session.device.model}')

    async def _stop_driver(self, session: CameraSession, *, temporary=False) -> None:
        if self.active is session and not temporary:
            self.measurements.select(None)
        if not session.stop_required:
            return
        session.phase = 'Stopping'
        session.revision += 1
        try:
            await run_io(session.manager.stop_streaming)
            if session.manager.stop_error:
                raise CameraStopError(session.manager.stop_error)
            health = session.manager.get_acquisition_health()
            if health.is_streaming or health.thread_alive:
                raise CameraStopError('Acquisition has not stopped')
            session.manager.discard_latest_frame()
        except Exception as exc:
            self._acquisition_failed(session, 'Stop failed', str(exc))
            raise CameraStopError(f'Camera stop failed. {exc}') from exc
        session.stop_required = False
        session.phase, session.error = 'Standby', ''
        camera_log(f'Acquisition stopped on #{session.number} {session.device.model}')

    async def _release(self, session: CameraSession) -> None:
        if session.manager is not None:
            await self._stop_driver(session)
            session.pending_connection = None
            try:
                await run_io(session.manager.close)
                if session.manager.is_open:
                    raise CameraStopError('Driver still reports an open handle')
            except Exception as exc:
                session.phase = 'Release failed'
                if session.unverified_handle:
                    session.error = f'Handle identity unconfirmed. Retry Disconnect. {exc}'
                    raise CameraStopError(session.error) from exc
                session.error = str(exc)
                raise CameraStopError(f'Handle retained for {session.identity}. {exc}') from exc
            session.manager = None
            session.unverified_handle = False
        session.phase = 'Disconnected'

    async def begin_recovery(self, session: CameraSession, reason: str) -> None:
        await self._release(session)
        session.phase, session.error = 'Recovering', reason

    async def reopen(self, session: CameraSession, device: DeviceInfo) -> bool:
        return await self._open(session, device, start=True, retry='automatic')

    async def _disconnect(self, session: CameraSession) -> None:
        session.cancel()
        await self._release(session)
        if session.identity and session.config:
            if sum(d.matches_identity(session.identity) for d in self.discovery_targets) <= 1:
                self._cache[session.identity] = SavedCamera(session.config, replace(session.image))
            else:
                self._cache.pop(session.identity, None)
        self.sessions.pop(session.number, None)
        camera_log(f'Disconnected #{session.number} {session.device.model}')

    async def disconnect(self, session: CameraSession, *, lease: Lease | None = None) -> None:
        async with self.operation('disconnect', session, lease):
            if self.sessions.get(session.number) is not session:
                return
            try:
                await self._disconnect(session)
            finally:
                self._remember(self.preferences.update_target(session.device, None))

    async def disconnect_all(self, *, lease: Lease | None = None) -> None:
        async with self.operation('disconnect_all', None, lease):
            self._remember(replace(self.preferences, last_camera=None))
            await self.release_all()

    async def release_all(self) -> None:
        """Caller holds the operation lock. Shutdown deliberately preserves preference."""
        for session in self.sessions.values():
            session.cancel()
        failures = []
        for session in list(self.sessions.values()):
            try:
                await self._disconnect(session)
            except CameraStopError as exc:
                failures.append(f'{session.identity}: {exc}')
        if failures:
            raise CameraStopError(' | '.join(failures))
