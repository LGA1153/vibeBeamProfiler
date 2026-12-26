#!/usr/bin/env python3
"""Laser Beam Profiler. Run with --help for camera, Demo and server options."""

import argparse
import atexit
import asyncio
import os
import socket

from beam_profiler.application import ProfilerApplication


_DEFAULT_WEB_PORT = 8080
_WEB_PORT_SCAN_LIMIT = 100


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
            # On Windows a wildcard bind can otherwise coexist with a listener
            # bound specifically to 127.0.0.1, causing the browser to open the
            # other service even though Uvicorn appears to start successfully.
            if os.name == 'nt' and hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                probe.setsockopt(
                    socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind((host, port))
    except OSError:
        return False
    return True


def _select_server_port(requested_port: int | None, native: bool) -> int | None:
    """Choose a server port according to the command-line conflict policy."""
    if requested_port is None and native:
        return None  # keep NiceGUI's automatic native-mode port selection

    host = '127.0.0.1' if native else '0.0.0.0'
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
    parser = argparse.ArgumentParser(description='Laser Beam Profiler — NiceGUI')
    parser.add_argument('--demo', action='store_true', help='Synthetic data (no camera)')
    parser.add_argument('--camera', type=int, default=None,
                        help='Start this camera index (default: restore last camera or stay idle)')
    parser.add_argument('--native', action='store_true', help='Desktop window mode')
    parser.add_argument(
        '--port', type=_parse_port, default=None,
        help='Server port (default: first available port from 8080 to 8179)')
    return parser


def main():
    parser = _build_argument_parser()
    args = parser.parse_args()

    try:
        server_port = _select_server_port(args.port, args.native)
    except _PortSelectionError as exc:
        parser.error(str(exc))
    if (not args.native and args.port is None
            and server_port != _DEFAULT_WEB_PORT):
        print(f'Port {_DEFAULT_WEB_PORT} is in use; using {server_port} instead.')

    from nicegui import app, ui
    from beam_profiler.server_shutdown import configure_websocket_shutdown
    from beam_profiler.web_ui import ProfilerSite

    profiler = ProfilerApplication(camera=args.camera, demo=args.demo)
    site = ProfilerSite(profiler)
    app.on_startup(configure_websocket_shutdown)
    app.on_startup(profiler.startup)

    @app.on_shutdown
    async def shutdown():
        await profiler.shutdown()

    def cleanup():
        if not profiler.closed and not profiler.cameras.operation_lock.locked():
            asyncio.run(profiler.shutdown())

    atexit.register(cleanup)

    @ui.page('/')
    def index():
        site.index()

    ui.run(
        title='Laser Beam Profiler',
        native=args.native,
        port=server_port,
        # On Windows 3.12 a rapid page reload can reset a Proactor socket
        # during shutdown, before its transport closes and detaches. Use the
        # socket selector for this web server only. Keep native mode unchanged.
        loop='asyncio:SelectorEventLoop' if os.name == 'nt' and not args.native else 'auto',
        dark=False,
        reload=False,
        show=True,
    )


if __name__ in {'__main__', '__mp_main__'}:
    main()
