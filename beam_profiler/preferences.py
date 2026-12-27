"""The only persisted application preference is startup intent, never SDK data."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import tempfile
import time

from ._camera_base import DeviceInfo, _stable_camera_id


@dataclass(frozen=True)
class LastCamera:
    backend: str
    identity: str
    active: bool

    @classmethod
    def parse(cls, value: dict) -> 'LastCamera':
        if not isinstance(value, dict):
            raise ValueError('Invalid camera record')
        backend, identity, active = (value.get(k) for k in ('backend', 'identity', 'active'))
        if (not isinstance(backend, str) or not backend or not isinstance(identity, str)
                or not isinstance(active, bool)):
            raise ValueError('Invalid camera record')
        parts = identity.split(':', 2)
        if len(parts) != 3 or parts[0] != backend or parts[1] not in ('serial', 'mac'):
            raise ValueError('Invalid camera identity')
        serial, mac = (parts[2], '') if parts[1] == 'serial' else ('', parts[2])
        if _stable_camera_id(backend, serial, mac) != identity:
            raise ValueError('Missing or invalid camera identity')
        return cls(backend, identity, active)


@dataclass(frozen=True)
class StartupPreferences:
    restore_last_camera: bool = True
    last_camera: LastCamera | None = None

    @classmethod
    def read(cls, path: Path) -> 'StartupPreferences':
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict) or not isinstance(data.get('restore_last_camera'), bool):
            raise ValueError('Invalid startup preferences')
        last = data.get('last_camera')
        return cls(data['restore_last_camera'], LastCamera.parse(last) if last is not None else None)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.tmp') as handle:
            temp = Path(handle.name)
        try:
            temp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + '\n',
                            encoding='utf-8')
            # Windows readers can briefly deny replacement of the destination.
            # Retry in the I/O worker, never truncate a valid previous choice.
            for delay in (0.01, 0.025, 0.05, 0.1, 0.2, None):
                try:
                    temp.replace(path)
                    break
                except PermissionError:
                    if delay is None:
                        raise
                    time.sleep(delay)
        finally:
            temp.unlink(missing_ok=True)

    def opened(self, device: DeviceInfo, active: bool) -> 'StartupPreferences':
        last = LastCamera(device.backend, device.stable_id, active) if device.stable_id else None
        return replace(self, last_camera=last)

    def update_target(self, device: DeviceInfo, active: bool | None) -> 'StartupPreferences':
        if not self.last_camera or not device.matches_identity(self.last_camera.identity):
            return self
        return self.opened(device, active) if active is not None else replace(self, last_camera=None)


def matching_devices(devices, identity: str | None) -> list[DeviceInfo]:
    """A PVCAM name's cached serial is a hint only, never evidence for automatic open."""
    if not identity:
        return []
    return [device for device in devices
            if not device.identity_hint and device.matches_identity(identity)]


def startup_target(preferences: StartupPreferences, devices: list[DeviceInfo],
                   requested: int | None) -> tuple[DeviceInfo | None, bool]:
    if requested is not None:
        if not 0 <= requested < len(devices):
            raise ValueError(f'Camera {requested} not found ({len(devices)} available)')
        return devices[requested], True
    last = preferences.last_camera
    if not preferences.restore_last_camera or not last:
        return None, False
    matches = matching_devices(devices, last.identity)
    if len(matches) != 1:
        detail = 'ambiguous identity' if matches else 'missing or unverified identity'
        raise ValueError(f'Cannot restore {last.identity} ({detail}). Select a camera manually.')
    return matches[0], last.active
