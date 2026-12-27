"""Persist user preferences separately from camera SDK data."""

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
from numbers import Real
from pathlib import Path

from ._camera_base import DeviceInfo, _stable_camera_id
from ._file_output import staged_output


def write_settings(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Windows readers can briefly deny replacement. Retry in the I/O worker.
    with staged_output(path, retry_delays=(0.01, 0.025, 0.05, 0.1, 0.2)) as temp:
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


@dataclass(frozen=True)
class SwitchSettings:
    """A group of independent checkboxes with defaults for missing or invalid values."""

    @classmethod
    def read(cls, path: Path):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(f'Invalid settings in {path.name}')
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: dict):
        return cls(**{f.name: data[f.name] for f in fields(cls)
                      if isinstance(data.get(f.name), bool)})

    def write(self, path: Path) -> None:
        write_settings(path, asdict(self))


def valid_pixel_pitch(value) -> bool:
    try:
        return (isinstance(value, Real) and not isinstance(value, bool)
                and math.isfinite(value) and float(value) > 0)
    except (TypeError, ValueError, OverflowError):
        return False


def _camera_record(pairs: list[tuple]) -> dict:
    """Reject ambiguous fields instead of silently choosing the last occurrence."""
    record = dict(pairs)
    if len(record) == len(pairs):
        return record
    # Conflicting device records must never override an explicit opt-out.
    if any(key == 'restore_last_camera' and value is False for key, value in pairs):
        return {'restore_last_camera': False}
    return {}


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
    manual_pitch_um: dict[str, float] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path) -> 'StartupPreferences':
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_camera_record)
        except FileNotFoundError:
            return cls()
        except RecursionError as exc:
            raise ValueError('Invalid nesting in startup preferences') from exc
        if not isinstance(data, dict) or not isinstance(data.get('restore_last_camera'), bool):
            raise ValueError('Invalid startup preferences')
        last = data.get('last_camera')
        enabled = data['restore_last_camera']
        # Only a verified handle's canonical backend + serial or MAC can look up a pitch.
        overrides = data.get('manual_pitch_um')
        pitches = {key: float(value) for key, value in overrides.items()
                   if valid_pixel_pitch(value)} if isinstance(overrides, dict) else {}
        try:
            return cls(enabled, LastCamera.parse(last) if last is not None else None, pitches)
        except ValueError:
            # A corrupt device record cannot opt the user back into automatic startup.
            if not enabled:
                return cls(restore_last_camera=False, manual_pitch_um=pitches)
            raise

    def write(self, path: Path) -> None:
        write_settings(path, asdict(self))

    def opened(self, device: DeviceInfo, active: bool) -> 'StartupPreferences':
        last = LastCamera(device.backend, device.stable_id, active) if device.stable_id else None
        return replace(self, last_camera=last)

    def with_pitch(self, identity: str, value: float | None) -> 'StartupPreferences':
        pitches = self.manual_pitch_um.copy()
        if value is None:
            pitches.pop(identity, None)
        else:
            pitches[identity] = value
        return replace(self, manual_pitch_um=pitches)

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
