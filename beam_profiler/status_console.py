"""Read-only status snapshots and a Windows terminal owned by a separate thread."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable
import webbrowser

if TYPE_CHECKING:
    from .application import ProfilerApplication
    from .runtime_log import RuntimeLog


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Progress:
    count: int
    timestamp: float | None
    fps: float | None = None


@dataclass(frozen=True)
class Status:
    sampled: float
    connected: bool
    stopping: bool
    demo: bool
    backends: str
    cameras: tuple[tuple[str, str], ...]
    source: tuple[int, int] | None
    capture: Progress | None
    analysis: Progress | None
    error: str


def sample(application: ProfilerApplication, previous: Status | None = None) -> Status:
    """Run on the server loop. Never hand a camera, lease or image to the terminal."""
    cameras = application.cameras
    stream = cameras.measurements
    now = time.monotonic()
    active = cameras.active
    source = None
    capture = analysis = None
    error = stream.error
    if cameras.demo:
        source = (0, 0)
        frames, last_frame = stream.analysis.demo_progress
    elif active and active.phase == 'Active' and active.manager is not None:
        _, frames, last_frame = active.manager.frame_progress
        # A replacement driver starts its local generation counter at one.
        # Only the application token distinguishes a fast reconnect in place.
        source = stream.token[:2]
    if source is not None:
        results, last_result = stream.result_progress

        def progress(count, timestamp, prior):
            fps = None
            if (prior and previous and previous.source == source and now > previous.sampled
                    and timestamp is not None and count >= prior.count):
                fps = (count - prior.count) / (now - previous.sampled)
            return Progress(count, timestamp, fps)

        capture = progress(frames, last_frame, previous and previous.capture)
        analysis = progress(results, last_result, previous and previous.analysis)
        if not stream.analysis.is_alive:
            error = 'Worker stopped'

    def backend(name):
        if name in cameras.scan_errors:
            return 'scan error'
        if name not in application.drivers:
            return 'unavailable'
        return str(sum(d.backend == name for d in cameras.devices)) + ' found'

    backends = ('SDKs skipped' if cameras.demo else
                f'MVS {backend("hikvision")}    PVCAM {backend("photometrics")}')
    for key, label in (('gentl', 'GenTL'), ('usb', 'USB')):
        if key in application.drivers or key in cameras.scan_errors:
            backends += f'    {label} {backend(key)}'
    sessions = sorted(cameras.sessions.values(), key=lambda s: (s is not active, not s.error))
    rows = tuple((f'#{s.number}  {s.device.model or s.device.camera_name}', s.phase)
                 for s in sessions)
    return Status(now, cameras.control.owner is not None, cameras.shutting_down, cameras.demo,
                  backends, rows, source, capture, analysis, error)


def _age(timestamp: float | None, now: float) -> str:
    if timestamp is None:
        return 'Waiting'
    age = max(0, now - timestamp)
    return f'{age * 1000:.0f} ms ago' if age < 1 else f'{age:.1f} s ago'


def render(status: Status, *, version: str, started: float, url: str,
           events: tuple[logging.LogRecord, ...], size: os.terminal_size,
           file_error: str = '') -> str:
    """Fit the viewport without wrapping or executing escapes in device or log text."""
    now = time.monotonic()
    width = min(size.columns - 3, 96)
    rows = []

    def line(text='', color=0):
        safe = ''.join(c if ' ' <= c <= '~' else '?' for c in text)
        if len(safe) > width:
            safe = safe[:width-3] + '...'
        rows.append(f'  \033[{color}m{safe}\033[0m\033[K')

    hours, seconds = divmod(int(now - started), 3600)
    uptime = f'UP {hours:02d}:{seconds//60:02d}:{seconds%60:02d}'
    line(f'{"VibeBeamProfiler  v" + version:<{width-len(uptime)}}{uptime}', 96)
    line('-' * width, 90)
    stale = now - status.sampled > 3
    server = 'Stopping' if status.stopping else ('No update' if stale else 'Running')
    line(f'SERVER       {server:<16} {"Demo" if status.demo else "Camera"}',
         93 if status.stopping or stale else 92)
    web = 'Connected' if status.connected else 'Disconnected'
    line(f'Web UI       {web:<16} {url}', 92 if status.connected else 93)
    line()
    line(f'CAMERAS      {status.backends}', 96)
    if status.demo:
        line('  Synthetic source', 92)
    elif not status.cameras:
        line('  No connected cameras', 90)
    capacity = max(1, size.lines - 19)
    for label, phase in status.cameras[:capacity]:
        color = 92 if phase == 'Active' else 90 if phase == 'Standby' else 93
        line(f'  {label[:26]:<27} {phase}', 91 if 'failed' in phase else color)
    hidden = len(status.cameras) - capacity
    if hidden > 0:
        line(f'  + {hidden} more in the browser', 90)
    line()
    line('PIPELINE           Rate       Last update', 96)
    for name, progress in (('Acquisition', status.capture), ('Analysis', status.analysis)):
        if name == 'Analysis' and status.error:
            line(f'  Analysis     Error: {status.error}', 91)
        elif progress is None:
            line(f'  {name:<13}Idle', 90)
        else:
            rate = '--' if progress.fps is None or stale else f'{progress.fps:.1f}'
            line(f'  {name:<13}{rate:>5} fps      {_age(progress.timestamp, now)}')
    line()
    line('RECENT EVENTS' if not file_error else f'FILE LOG UNAVAILABLE   {file_error}',
         91 if file_error else 96)
    count = min(6, max(0, size.lines - len(rows) - 2))
    for event in events[-count:] if count else ():
        stamp = time.strftime('%H:%M:%S', time.localtime(event.created))
        color = 91 if event.levelno >= logging.ERROR else 93 if event.levelno >= logging.WARNING else 0
        message = event.getMessage().partition('\n')[0]
        line(f'  {stamp}   {event.levelname:<7}  {message}', color)
    for _ in range(count - len(events)):
        line()
    line('-' * width, 90)
    line('[O] Open browser     [L] Open logs     [Q] Quit', 96)
    return '\033[H' + '\r\n'.join(rows) + '\033[J'


def interactive() -> bool:
    return bool(os.name == 'nt' and sys.stdin and sys.stdout
                and sys.stdin.isatty() and sys.stdout.isatty())


def _enable_terminal():
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno()))
    mode = wintypes.DWORD()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetConsoleMode(handle, mode.value | 0x0004):  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        raise ctypes.WinError(ctypes.get_last_error())
    return lambda: kernel.SetConsoleMode(handle, mode.value)


class StatusConsole:
    """The server samples state. Slow console I/O cannot hold up the event loop."""

    def __init__(self, application: ProfilerApplication, journal: RuntimeLog,
                 version: str, url: str, stop_server: Callable[[], None]):
        self.application = application
        self.journal = journal
        self.version = version
        self.url = url
        self.stop_server = stop_server
        self.started = time.monotonic()
        self._status: Status | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name='status-console', daemon=True)
        self._quitting: asyncio.Task | None = None

    def start(self):
        self._loop = asyncio.get_running_loop()
        self._tick()
        if not self._done.is_set():
            self._thread.start()

    def close(self):
        self._done.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1)

    def _tick(self):
        if self._done.is_set():
            return
        try:
            self._status = sample(self.application, self._status)
            self._loop.call_later(1, self._tick)
        except Exception:
            self._done.set()
            log.exception('Status sampling failed, continuing without the console')

    def _request_quit(self):
        if not self._quitting or self._quitting.done():
            self._quitting = asyncio.create_task(self._quit(), name='console-quit')

    async def _quit(self):
        log.info('Quit requested from console')
        try:
            if await self.application.shutdown(console=True):
                self.stop_server()
        except Exception:
            log.exception('Quit failed')

    def _handle_key(self, key: str):
        try:
            if key == 'q':
                self._loop.call_soon_threadsafe(self._request_quit)
            elif key == 'o':
                if not webbrowser.open(self.url):
                    log.warning('Open %s in a browser', self.url)
            elif key == 'l':
                os.startfile(self.journal.path.parent)
        except Exception as exc:
            log.warning('Console shortcut failed: %s', exc)

    def _run(self):
        try:
            import msvcrt
            restore = _enable_terminal()
            try:
                self.journal.show_console = False
                sys.stdout.write('\033[?1049h\033[?25l')
                displayed = None
                refresh = 0.0
                while not self._done.is_set():
                    if displayed is not self._status or time.monotonic() >= refresh:
                        displayed = self._status
                        size = os.get_terminal_size(sys.stdout.fileno())
                        if size.columns < 58 or size.lines < 17:
                            raise RuntimeError('Use a terminal of at least 58 columns by 17 lines')
                        sys.stdout.write(render(
                            displayed, version=self.version, started=self.started, url=self.url,
                            events=tuple(self.journal.recent), size=size, file_error=self.journal.file_error))
                        sys.stdout.flush()
                        refresh = time.monotonic() + 1.5
                    if msvcrt.kbhit():
                        key = msvcrt.getwch()
                        if key in ('\0', '\xe0'):
                            msvcrt.getwch()  # Skip the scan code of an extended key.
                        else:
                            self._handle_key(key.lower())
                    self._done.wait(0.08)
            finally:
                try:
                    sys.stdout.write('\033[0m\033[?25h\033[?1049l')
                    sys.stdout.flush()
                finally:
                    restore()
                    self.journal.show_console = True
        except Exception as exc:
            log.warning('Using plain logs. %s. Web UI: %s', exc, self.url)
        finally:
            self._done.set()
