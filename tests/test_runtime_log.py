import contextlib
import io
import logging
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from beam_profiler.runtime_log import RuntimeLog, _LogFile


class TestRuntimeLog(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = logging.getLogger('beam_profiler.test')

    def test_six_recent_events_and_complete_log_even_with_dashboard(self):
        handlers = list(logging.getLogger().handlers)
        with RuntimeLog(self.folder / 'logs', 8092) as journal:
            journal.show_console = False
            for i in range(9):
                self.log.info('Event %s', i)
        self.assertEqual([r.getMessage() for r in journal.recent], [f'Event {i}' for i in range(3, 9)])
        self.assertEqual(journal.path.read_text(encoding='utf-8').count('Event '), 9)
        self.assertEqual(logging.getLogger().handlers, handlers)
        self.assertFalse(journal._writer.is_alive())

    def test_unwritable_directory_falls_back_to_plain_output(self):
        occupied = self.folder / 'occupied'
        occupied.write_text('unrelated')
        output = io.StringIO()
        with contextlib.redirect_stdout(output), RuntimeLog(occupied, 8080) as journal:
            self.log.info('still running')
        self.assertIn('File logging unavailable', output.getvalue())
        self.assertIn('still running', output.getvalue())
        self.assertTrue(journal.file_error)
        self.assertEqual(occupied.read_text(), 'unrelated')

    def test_rolling_file_retains_history(self):
        log = self.folder / 'profiler-8081.log'
        with log.open('wb') as file:
            file.write(b'previous run')
            file.truncate(10 * 1024 * 1024)
        with RuntimeLog(self.folder, 8081) as journal:
            journal.show_console = False
            self.log.warning('a new session')
        self.assertIn('a new session', log.read_text(encoding='utf-8'))
        self.assertTrue((self.folder / 'profiler-8081.log.1').exists())

    def test_slow_disk_does_not_block_log_producers(self):
        started, release = threading.Event(), threading.Event()

        def write(_record):
            started.set()
            release.wait(3)

        with patch.object(_LogFile, 'emit', side_effect=write), RuntimeLog(self.folder, 8080) as journal:
            journal.show_console = False
            self.log.info('first')
            try:
                self.assertTrue(started.wait(1))
                for i in range(journal.queue.maxsize + 2):
                    self.log.info('event %d', i)
                self.assertEqual(journal._dropped, 2)
            finally:
                release.set()
        self.assertIn('skipped 2 records', journal.recent[-1].getMessage())
