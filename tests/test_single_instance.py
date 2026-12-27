"""The command-line entry point must reject a second owner before any SDK work."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import live_profiler_web
from beam_profiler import single_instance as guard


class TestSingleInstance(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.name = guard._MUTEX_NAME + '.test.' + uuid4().hex
        self.enterContext(patch.object(guard, '_MUTEX_NAME', self.name))

    def test_duplicate_exits_before_port_selection_or_logging(self):
        with guard.single_instance(self.folder), patch('live_profiler_web._select_server_port') as ports, \
                patch('live_profiler_web.RuntimeLog') as journal, patch('live_profiler_web._run') as run:
            for args in ([], ['--demo', '--port', '8099'], ['--camera', '0', '--no-browser']):
                output = io.StringIO()
                with self.subTest(args=args), redirect_stderr(output), self.assertRaises(SystemExit) as exit:
                    live_profiler_web.main(args, runtime_dir=self.folder)
                self.assertNotEqual(exit.exception.code, 0)
                self.assertIn('already running', output.getvalue())
            for option in ('--version', '--help'):
                with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exit:
                    live_profiler_web.main([option], runtime_dir=self.folder)
                self.assertEqual(exit.exception.code, 0)
            ports.assert_not_called()
            journal.assert_not_called()
            run.assert_not_called()

    def test_guard_covers_the_server_and_is_released_on_startup_error(self):
        def run(*_):
            with self.assertRaises(guard.InstanceError), guard.single_instance(self.folder):
                self.fail('Second server entered')
            raise OSError('startup failed')

        with patch('live_profiler_web._select_server_port', return_value=8099), \
                patch('live_profiler_web.RuntimeLog'), \
                patch('live_profiler_web._run', side_effect=run), \
                self.assertLogs('beam_profiler', 'INFO') as logs, \
                self.assertRaisesRegex(OSError, 'startup failed'):
            live_profiler_web.main(['--demo'], runtime_dir=self.folder)
        self.assertIn('--demo', logs.output[0])
        with guard.single_instance(self.folder):
            pass

    def test_second_process_and_abrupt_exit(self):
        # Use distinct installation paths on Windows. A crash skips Python cleanup.
        folder = self.folder / 'other' if os.name == 'nt' else self.folder
        code = """
import os, sys
from pathlib import Path
from beam_profiler import single_instance as guard
guard._MUTEX_NAME = sys.argv[1]
try:
    with guard.single_instance(Path(sys.argv[2])):
        os._exit(0)
except guard.InstanceError as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
"""

        def child():
            return subprocess.run([sys.executable, '-c', code, self.name, str(folder)],
                                  cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, timeout=15)

        with guard.single_instance(self.folder):
            blocked = child()
            self.assertEqual(blocked.returncode, 1)
            self.assertIn('already running', blocked.stderr)
        fresh = child()
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        with guard.single_instance(self.folder):
            pass
