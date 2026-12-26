"""Bounded application logging. Only the writer thread touches the log file."""

from __future__ import annotations

from collections import deque
import logging
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path
import queue
import sys
import threading


class _LogFile(RotatingFileHandler):
    def handleError(self, record):
        # Let the writer disable a broken file once, without recursive logging.
        raise


class RuntimeLog(QueueHandler):
    """Send records to disk and, when there is no dashboard, to stdout."""

    def __init__(self, directory: Path, port: int | None):
        super().__init__(queue.Queue(maxsize=1024))
        self.path = directory / (f'profiler-{port}.log' if port else 'profiler-native.log')
        self.recent: deque[logging.LogRecord] = deque(maxlen=6)
        self.show_console = True
        self.file_error = ''
        self._done = threading.Event()
        self._writer = threading.Thread(target=self._write, name='profiler-log', daemon=True)
        self._logger = logging.getLogger('beam_profiler')
        self._previous_level = self._logger.level
        self._dropped = 0

    def __enter__(self):
        self._writer.start()
        self._logger.setLevel(logging.INFO)
        logging.getLogger().addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger().removeHandler(self)
        self._logger.setLevel(self._previous_level)
        self._done.set()
        self._writer.join(timeout=2)
        self.close()

    def enqueue(self, record):
        self.recent.append(record)
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self._dropped += 1

    def _warning(self, message):
        # A warning about a full queue must not go back into that same queue.
        record = self._logger.makeRecord(self._logger.name, logging.WARNING, '', 0, message, (), None)
        self.recent.append(record)
        return record

    def _pending(self):
        dropped = 0
        while not self._done.is_set() or not self.queue.empty():
            try:
                yield self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if dropped != self._dropped:
                dropped = self._dropped
                yield self._warning(f'Log queue full, skipped {dropped} records so far')

    def _write(self):
        output = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s %(levelname)s [%(name)s] %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        output.setFormatter(formatter)
        sink = _LogFile(self.path, maxBytes=10 * 1024 * 1024, backupCount=5,
                        delay=True, encoding='utf-8', errors='backslashreplace')
        sink.setFormatter(formatter)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.file_error = str(exc)
        reported = False
        try:
            for record in self._pending():
                if not self.file_error:
                    try:
                        sink.handle(record)
                    except OSError as exc:
                        self.file_error = str(exc)
                if self.file_error and not reported:
                    warning = self._warning(f'File logging unavailable: {self.file_error}')
                    if self.show_console:
                        output.handle(warning)
                    reported = True
                if self.show_console:
                    output.handle(record)
        finally:
            sink.close()
