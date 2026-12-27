#!/usr/bin/env python3
"""Laser Beam Profiler. Run with --help for camera, Demo and server options."""

import argparse
import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import socket
import sys

from beam_profiler.runtime_log import RuntimeLog
from beam_profiler.single_instance import InstanceError, single_instance
from beam_profiler.status_console import StatusConsole, interactive


_DEFAULT_WEB_PORT = 8080
_WEB_PORT_SCAN_LIMIT = 100
_ROOT = Path(__file__).resolve().parent
log = logging.getLogger('beam_profiler')


def _version() -> str:
    try:
        import tomllib
    except ImportError:  # Running from source on Python 3.10
        return 'dev'
    with (_ROOT / 'pyproject.toml').open('rb') as file:
        return tomllib.load(file)['project']['version']


VERSION = _version()


class _PortSelectionError(RuntimeError):
    """Raised when no acceptable server port can be selected."""


def _parse_port(value: str) -> int:
    """Parse and validate a TCP port for argparse."""
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('port must be an integer') from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port


def _port_is_available(host: str, port: int) -> bool:
    """Return whether *host:port* can be bound exclusively."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # Windows can allow a loopback bind alongside an existing wildcard
            # listener even with SO_EXCLUSIVEADDRUSE. Probe the whole port
            # conservatively. This socket never listens or handles requests.
            if os.name == 'nt' and hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                probe.setsockopt(
                    socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                host = '0.0.0.0'
            probe.bind((host, port))
    except OSError:
        return False
    return True


def _server_host(allow_lan: bool) -> str:
    # The UI has a control lease but no login. Remote control requires opt-in.
    return '0.0.0.0' if allow_lan else '127.0.0.1'


def _select_server_port(requested_port: int | None, native: bool, *, allow_lan: bool = False) -> int | None:
    """Choose a server port according to the command-line conflict policy."""
    if requested_port is None and native:
        return None  # keep NiceGUI's automatic native-mode port selection

    host = _server_host(allow_lan)
    if requested_port is not None:
        if _port_is_available(host, requested_port):
            return requested_port
        raise _PortSelectionError(
            f'port {requested_port} is already in use; stop the other service '
            'or choose a different --port')

    for port in range(_DEFAULT_WEB_PORT,
                      _DEFAULT_WEB_PORT + _WEB_PORT_SCAN_LIMIT):
        if _port_is_available(host, port):
            return port
    last_port = _DEFAULT_WEB_PORT + _WEB_PORT_SCAN_LIMIT - 1
    raise _PortSelectionError(
        f'no free port found in {_DEFAULT_WEB_PORT}-{last_port}; '
        'choose a port with --port')


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='VibeBeamProfiler - Laser Beam Profiler')
    parser.add_argument('--version', action='version', version=f'VibeBeamProfiler {VERSION}')
    parser.add_argument('--demo', action='store_true', help='Synthetic data (no camera)')
    parser.add_argument('--gentl-cti', type=Path,
                        help='Use only this trusted GenTL producer (.cti) instead of auto-discovery')
    parser.add_argument('--camera', type=int, default=None,
                        help='Start this camera index (default: restore last camera or stay idle)')
    interface = parser.add_mutually_exclusive_group()
    interface.add_argument('--native', action='store_true', help='Desktop window mode')
    interface.add_argument('--allow-lan', action='store_true',
                           help='Allow unauthenticated camera control on all IPv4 interfaces '
                                '(default: this computer only)')
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser automatically')
    parser.add_argument('--no-tui', action='store_true', help='Use plain logs instead of the Windows dashboard')
    parser.add_argument(
        '--port', type=_parse_port, default=None,
        help='Server port (default: first available port from 8080 to 8179)')
    return parser


def main(argv=None, *, runtime_dir: Path | None = None):
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    if args.gentl_cti is not None:
        args.gentl_cti = args.gentl_cti.resolve()

    if args.native and importlib.util.find_spec('webview') is None:
        parser.error('--native requires optional pywebview. Omit --native to use the browser.')
    runtime = (runtime_dir or _ROOT / 'runtime').resolve()
    try:
        with single_instance(runtime):
            server_port = _select_server_port(args.port, args.native, allow_lan=args.allow_lan)
            _serve(args, server_port, runtime, sys.argv[1:] if argv is None else argv)
    except InstanceError as exc:
        parser.exit(1, f'{exc}\n')
    except _PortSelectionError as exc:
        parser.error(str(exc))


def _serve(args, server_port, runtime, argv):
    with RuntimeLog(runtime / 'logs', server_port) as journal:
        flags = ' '.join(argv)
        log.info('VibeBeamProfiler %s | Python %s | %s', VERSION, sys.version.split()[0],
                 flags or 'Default startup')
        if not args.native and args.port is None and server_port != _DEFAULT_WEB_PORT:
            log.info('Port %s is in use; using %s instead.', _DEFAULT_WEB_PORT, server_port)
        original_directory = Path.cwd()
        try:
            _run(args, server_port, runtime, journal)
        except Exception:
            log.exception('Profiler failed')
            raise
        finally:
            os.chdir(original_directory)


def _run(args, server_port, runtime, journal):
    # Keep relative SDK output (including MvSDKLog) with the other runtime data.
    try:
        runtime.mkdir(parents=True, exist_ok=True)
        os.chdir(runtime)
    except OSError as exc:
        log.warning('Cannot use runtime directory %s: %s', runtime, exc)

    from nicegui import app, ui
    from beam_profiler.application import ProfilerApplication
    from beam_profiler.server_shutdown import configure_websocket_shutdown
    from beam_profiler.web_ui import ProfilerSite

    profiler = ProfilerApplication(camera=args.camera, demo=args.demo, runtime_dir=runtime,
                                   gentl_cti=args.gentl_cti)
    site = ProfilerSite(profiler)
    console = None
    started = False
    app.on_startup(configure_websocket_shutdown)

    @app.on_startup
    async def startup():
        nonlocal console, started
        port = server_port or int(os.environ['NICEGUI_PORT'])
        url = f'http://127.0.0.1:{port}'
        log.info('Web UI: %s', url)
        if args.allow_lan:
            log.warning('LAN access enabled. Anyone who can reach port %s can take control.', port)
        started = True
        await profiler.startup()
        if profiler.cameras.shutting_down:
            return
        if args.demo:
            log.info('Demo started. Camera discovery skipped.')
        else:
            log.info('Initialized backends: %s. Found %d cameras.',
                     ', '.join(profiler.drivers) or 'none', len(profiler.cameras.devices))
        if not args.no_tui and interactive():
            console = StatusConsole(profiler, journal, VERSION, url, app.shutdown)
            console.start()

    @app.on_shutdown
    async def shutdown():
        await profiler.shutdown()

    @ui.page('/')
    def index():
        site.index()

    try:
        ui.run(
            title='Laser Beam Profiler',
            native=args.native,
            host=_server_host(args.allow_lan),
            port=server_port,
            # Avoid Windows Proactor socket resets during rapid page reloads.
            loop='asyncio:SelectorEventLoop' if os.name == 'nt' and not args.native else 'auto',
            dark=False,
            reload=False,
            show=not args.no_browser,
            show_welcome_message=False,
            log_config=None,
        )
    finally:
        if console:
            console.close()
        # If the server failed outside its normal lifespan, clean up while the
        # thread pool and logging are still available, before interpreter exit.
        if started and not profiler.closed and not profiler.cameras.operation_lock.locked():
            asyncio.run(profiler.shutdown())
        if profiler.closed:
            log.info('Profiler stopped')


if __name__ == '__main__':
    main()
