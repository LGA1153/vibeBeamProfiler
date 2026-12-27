"""Process lifecycle. Importing this module does not initialize a GUI or an SDK."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .application_state import BeamMarkers
from .camera import available_backends, get_camera_class
from .camera_operations import camera_log, run_io
from .control import Lease
from .camera_session import CameraSessionController
from .display_preferences import DisplayPreferences
from .quick_save import QuickSave, SaveOptions


RUNTIME_DIR = Path(__file__).resolve().parents[1] / 'runtime'


class ProfilerApplication:
    def __init__(self, *, camera: int | None = None, demo: bool = False,
                 runtime_dir: Path | None = None, gentl_cti: Path | None = None):
        self.requested_camera = camera
        self.gentl_cti = gentl_cti
        self.cameras = CameraSessionController(runtime_dir or RUNTIME_DIR, demo=demo)
        self.quick_save = QuickSave(self.cameras.runtime_dir)
        self.display_path = self.cameras.runtime_dir / 'display.json'
        self._saved_display = self.cameras.display_preferences()
        self._display_write: asyncio.Task | None = None
        self.drivers: dict[str, type] = {}
        self._monitor: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._shutdown_lock = asyncio.Lock()
        self._started = False
        self.closed = False

    async def startup(self) -> None:
        # Shutdown must see every successful initialization before finalizing SDKs.
        async with self.cameras.operation_lock:
            if self._started or self.cameras.shutting_down:
                return
            self._started = True
            try:
                self._saved_display = await run_io(DisplayPreferences.read, self.display_path)
                self.cameras.restore_display(self._saved_display)
            except (OSError, ValueError, RecursionError) as exc:
                self.cameras.notify(f'Cannot read display settings. {exc}', 'warning')
            try:
                self.quick_save.options = await run_io(SaveOptions.read, self.quick_save.path)
            except (OSError, ValueError, RecursionError) as exc:
                self.cameras.notify(f'Cannot read Quick Save settings. {exc}', 'warning')
            self.cameras.drivers = self.drivers
            if not self.cameras.demo:
                backends = available_backends()
                if self.gentl_cti and 'gentl' not in backends:
                    backends.append('gentl')
                for backend in backends:
                    driver = get_camera_class(backend)
                    try:
                        if backend == 'gentl':
                            await run_io(driver.init_sdk, self.gentl_cti)
                        else:
                            await run_io(driver.init_sdk)
                        self.drivers[backend] = driver
                    except Exception as exc:
                        detail = str(exc) or type(exc).__name__
                        self.cameras.initialization_errors[backend] = f'Initialization failed. {detail}'
                        self.cameras.notify(f'{backend} initialization failed. {detail}', 'warning')
                    if self.cameras.shutting_down:
                        return
        await self.cameras.startup(self.requested_camera)
        if not self.cameras.shutting_down:
            self.cameras.measurements.analysis.start()
            if not self.cameras.demo:
                self._monitor = asyncio.create_task(self._monitor_health(), name='camera-health')

    def set_markers(self, markers: BeamMarkers, *, lease: Lease) -> None:
        """Apply immediately. The application owns the write even if the page leaves."""
        self.cameras._check(lease)
        self.cameras.display.markers = markers
        self.display_changed(lease=lease)

    def display_changed(self, *, lease: Lease) -> None:
        self.cameras._check(lease)
        if self._display_write is None or self._display_write.done():
            self._display_write = asyncio.create_task(self._save_display(), name='display-settings')

    async def _save_display(self) -> None:
        # Coalesce rapid edits, including toggling back while a write is in flight.
        while (settings := self.cameras.display_preferences()) != self._saved_display:
            try:
                await run_io(settings.write, self.display_path)
            except OSError as exc:
                camera_log(f'Cannot save display settings: {exc}')
                self.cameras.notify('Could not save display settings. See terminal.', 'warning')
                if settings == self.cameras.display_preferences():
                    return
            else:
                self._saved_display = settings

    async def _monitor_health(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                try:
                    self.cameras.recovery.check()
                except Exception as exc:
                    camera_log(f'Health check failed: {exc}')

    async def shutdown(self, *, lease: Lease | None = None, console: bool = False) -> bool:
        """Wait for native work, attempt every release, finalize only on full success."""
        cameras = self.cameras
        if lease is not None:
            cameras.control.check(lease)
        async with self._shutdown_lock:
            if self.closed:
                return True
            if lease is None and not console:
                cameras.shutting_down = True
                if cameras.active:
                    cameras.active.cancel_capture()
                operation = cameras.operation_lock
            else:
                # Register a pending Quit so a blocked recovery cannot restart
                # acquisition. A takeover invalidates only a queued page request.
                operation = cameras.operation('quit', None, lease)
            async with operation:
                cameras.shutting_down = True
                try:
                    await cameras.release_all()
                except Exception as exc:
                    camera_log(f'Shutdown incomplete. SDK remains initialized: {exc}')
                    cameras.notify(f'Quit failed. {exc}. Retry Disconnect All or Quit.', 'negative')
                    if lease is not None or console:
                        cameras.shutting_down = False
                    return False
            await cameras.flush_preferences()
            if self._display_write is not None:
                await self._display_write
            await self._save_display()  # Retry failed writes and finish verified identity changes.
            await self.quick_save.finish()
            self._stop.set()
            if self._monitor:
                await self._monitor
            await cameras.recovery.finish()
            await run_io(cameras.measurements.analysis.stop, timeout=None)
            for backend, driver in reversed(self.drivers.items()):
                try:
                    await run_io(driver.finalize_sdk)
                except Exception as exc:
                    logging.getLogger(__name__).warning('%s SDK finalization failed: %s', backend, exc)
            self.drivers.clear()
            self.closed = True
            return True
