"""Discover GenTL producers on the standard path, in deterministic order."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from ._camera_base import CameraError, DeviceInfo


SEARCH_PATH = f'GENICAM_GENTL{struct.calcsize("P") * 8}_PATH'
_PROBE = Path(__file__).with_name('_gentl_producer.py')


def producer_key(device: DeviceInfo) -> str:
    """Windows paths cannot contain '|'. The rest of the key is vendor-defined."""
    path, separator, _ = device.camera_name.partition('|')
    return path if separator else ''


def producer_paths() -> list[Path]:
    """Never turn an empty or relative search entry into a DLL search in cwd."""
    paths = {}
    for entry in os.environ.get(SEARCH_PATH, '').split(os.pathsep):
        folder = Path(entry.strip().strip('"'))
        if not folder.is_absolute():
            continue
        try:
            files = sorted(folder.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            continue
        for path in files:
            if path.suffix.lower() != '.cti':
                continue
            try:
                if path.is_file():
                    paths.setdefault(path.resolve(strict=True), None)
            except (OSError, RuntimeError):
                continue
    return list(paths)


def _probe(path: Path) -> list[dict]:
    """A broken vendor library must not crash or stall the acquisition process."""
    try:
        result = subprocess.run(
            [sys.executable, '-I', str(_PROBE), str(path)], capture_output=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise CameraError(f'Probe timed out after {exc.timeout} s') from exc
    if result.returncode:
        detail = result.stderr.decode(errors='replace').strip().splitlines()
        raise CameraError(detail[-1][:250] if detail else f'probe exited with {result.returncode}')
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(b'GENTL_DEVICES='):
            return json.loads(line.split(b'=', 1)[1])
    raise CameraError('No device list returned by the GenTL probe')


class Producers:
    """Only load a discovered CTI in the application when its camera is selected."""

    def __init__(self, path: Path | None):
        from ._gentl_transport import Transport

        self.explicit = path is not None
        self.loaded = {path: Transport(path)} if self.explicit else {}
        self.errors: dict[Path, str] = {}

    def close(self):
        errors = []
        for path in reversed(list(self.loaded)):
            try:
                self.loaded[path].close()
                del self.loaded[path]
            except Exception as exc:
                errors.append(f'{path.name}: {exc}')
        if errors:
            raise CameraError(', '.join(errors))

    def scan(self, selected: DeviceInfo | None = None):
        from ._gentl_transport import Transport, descriptor

        paths = list(self.loaded) if self.explicit else producer_paths()
        selected_path = producer_key(selected) if selected else None
        self.errors.clear()
        found = []
        seen = set()
        # Probe unused libraries in separate processes. Never create a second
        # system for a producer that may already own a live camera.
        with ThreadPoolExecutor(max_workers=4) as pool:
            probes = {p: pool.submit(_probe, p) for p in paths
                      if p not in self.loaded and str(p) != selected_path}
            for path in paths:
                try:
                    if path in probes:
                        entries = [(descriptor(i, d), None)
                                   for i, d in enumerate(probes[path].result())]
                    else:
                        if path not in self.loaded:
                            self.loaded[path] = Transport(path)
                        entries = self.loaded[path].scan()
                except Exception as exc:
                    self.errors[path] = str(exc) or type(exc).__name__
                    if str(path) == selected_path:
                        raise CameraError(f'GenTL producer {path.name}: {self.errors[path]}') from exc
                    continue
                # System and interface IDs belong to the producer. Match
                # repeated cameras by verified serial and device details.
                counts = Counter(d.stable_id for d, _ in entries)
                for info, native in entries:
                    if info.stable_id and info.model and counts[info.stable_id] == 1:
                        key = (info.stable_id, info.manufacturer, info.model, info.transport_name)
                        if key in seen:
                            continue
                        seen.add(key)
                    info = replace(info, index=len(found), camera_name=f'{path}|{info.camera_name}')
                    found.append((info, native))
        if paths and len(self.errors) == len(paths):
            raise CameraError(self.warning)
        return found

    @property
    def warning(self) -> str:
        return ', '.join(f'{path.name}: {error}' for path, error in self.errors.items())
