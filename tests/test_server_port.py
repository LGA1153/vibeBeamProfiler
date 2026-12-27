import contextlib
import io
import socket
import sys
import unittest
from unittest.mock import patch

import live_profiler_web
from live_profiler_web import (
    _DEFAULT_WEB_PORT,
    _PortSelectionError,
    _WEB_PORT_SCAN_LIMIT,
    _build_argument_parser,
    _port_is_available,
    _select_server_port,
)


class TestPortAvailability(unittest.TestCase):
    def test_wildcard_listener_is_reported_as_unavailable(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(('0.0.0.0', 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertFalse(_port_is_available('0.0.0.0', port))
            self.assertFalse(_port_is_available('127.0.0.1', port))

    def test_loopback_listener_blocks_wildcard_probe(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertFalse(_port_is_available('0.0.0.0', port))


class TestPortSelection(unittest.TestCase):
    @patch('live_profiler_web._port_is_available', return_value=True)
    def test_default_browser_port_remains_8080_when_available(self, available):
        self.assertEqual(_select_server_port(None, native=False), _DEFAULT_WEB_PORT)
        available.assert_called_once_with('127.0.0.1', _DEFAULT_WEB_PORT)

    @patch('live_profiler_web._port_is_available', return_value=True)
    def test_explicit_lan_access_checks_all_interfaces(self, available):
        self.assertEqual(_select_server_port(9000, native=False, allow_lan=True), 9000)
        available.assert_called_once_with('0.0.0.0', 9000)

    @patch('live_profiler_web._port_is_available')
    def test_default_browser_mode_uses_first_following_free_port(self, available):
        available.side_effect = lambda host, port: port == _DEFAULT_WEB_PORT + 2
        self.assertEqual(
            _select_server_port(None, native=False), _DEFAULT_WEB_PORT + 2)

    @patch('live_profiler_web._port_is_available', return_value=False)
    def test_explicit_occupied_port_is_rejected(self, available):
        with self.assertRaisesRegex(_PortSelectionError, 'already in use'):
            _select_server_port(9000, native=False)
        available.assert_called_once_with('127.0.0.1', 9000)

    @patch('live_profiler_web._port_is_available', return_value=False)
    def test_exhausted_default_range_is_rejected(self, available):
        with self.assertRaisesRegex(_PortSelectionError, '8080-8179'):
            _select_server_port(None, native=False)
        self.assertEqual(available.call_count, _WEB_PORT_SCAN_LIMIT)

    @patch('live_profiler_web._port_is_available')
    def test_native_mode_without_explicit_port_stays_automatic(self, available):
        self.assertIsNone(_select_server_port(None, native=True))
        available.assert_not_called()

    @patch('live_profiler_web._port_is_available', return_value=True)
    def test_explicit_native_port_checks_loopback(self, available):
        self.assertEqual(_select_server_port(9000, native=True), 9000)
        available.assert_called_once_with('127.0.0.1', 9000)


class TestPortCommandLine(unittest.TestCase):
    def test_automatic_start_and_independent_console_flags(self):
        parser = _build_argument_parser()
        defaults = parser.parse_args([])
        self.assertFalse(defaults.no_browser or defaults.no_tui or defaults.native or defaults.allow_lan)
        self.assertIsNone(defaults.port)
        args = parser.parse_args(['--no-tui', '--no-browser', '--demo',
                                  '--port', '8140', '--camera', '0'])
        self.assertTrue(args.no_browser and args.no_tui and args.demo)
        self.assertEqual((args.port, args.camera), (8140, 0))

    def test_remote_control_requires_explicit_browser_mode_opt_in(self):
        parser = _build_argument_parser()
        self.assertTrue(parser.parse_args(['--allow-lan']).allow_lan)
        self.assertFalse(parser.parse_args(['--no-browser']).allow_lan)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(['--allow-lan', '--native'])

    def test_help_and_version_do_not_start_the_app(self):
        for arg in ('--help', '--version'):
            output = io.StringIO()
            with self.subTest(arg=arg), contextlib.redirect_stdout(output), \
                    patch('live_profiler_web._run') as run, self.assertRaises(SystemExit) as exc:
                live_profiler_web.main([arg])
            self.assertEqual(exc.exception.code, 0)
            self.assertIn('VibeBeamProfiler', output.getvalue())
            run.assert_not_called()

    def test_missing_native_window_support_is_reported_before_startup(self):
        error = io.StringIO()
        with patch('live_profiler_web.importlib.util.find_spec', return_value=None), \
                patch('live_profiler_web._run') as run, contextlib.redirect_stderr(error), \
                self.assertRaises(SystemExit):
            live_profiler_web.main(['--native'])
        self.assertIn('pywebview', error.getvalue())
        run.assert_not_called()

    def test_invalid_ports_are_rejected(self):
        parser = _build_argument_parser()
        for value in ('0', '65536', 'not-a-port'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    parser.parse_args(['--port', value])
                self.assertEqual(exc.exception.code, 2)

    @patch('live_profiler_web._port_is_available', return_value=False)
    def test_explicit_conflict_exits_before_ui_or_camera_startup(self, available):
        with patch.object(sys, 'argv', ['live_profiler_web.py', '--port', '9000']), \
                patch('live_profiler_web.single_instance', return_value=contextlib.nullcontext()), \
                patch('nicegui.ui.run') as run_ui, \
                patch('beam_profiler.camera_session.enumerate_all_devices_with_errors') as enumerate_devices, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                live_profiler_web.main()
        self.assertEqual(exc.exception.code, 2)
        run_ui.assert_not_called()
        enumerate_devices.assert_not_called()


if __name__ == '__main__':
    unittest.main()
