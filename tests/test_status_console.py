import asyncio
from dataclasses import replace
import logging
import os
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler.application import ProfilerApplication
from beam_profiler.preferences import StartupPreferences
from beam_profiler.runtime_log import RuntimeLog
from beam_profiler.status_console import StatusConsole, render, sample
from tests.fake_camera import FakeBus


class TestStatusConsole(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bus = FakeBus('A', 'B')
        self.bus.install(self)
        self.app = ProfilerApplication(runtime_dir=self.folder)
        self.cameras = self.app.cameras
        self.addAsyncCleanup(self.app.shutdown)
        self.addCleanup(self.bus.failures.clear)
        self.stop = Mock()
        self.console = StatusConsole(self.app, RuntimeLog(self.folder, 8099), '1.2',
                                     'http://127.0.0.1:8099', self.stop)

    async def test_idle_and_control_changes_are_passive(self):
        await self.app.startup()
        initial = sample(self.app)
        self.assertFalse(initial.connected)
        self.assertIsNone(initial.capture)
        self.assertFalse(initial.cameras)
        first = self.cameras.control.enter('first')
        self.cameras.notify('pending')
        self.assertTrue(sample(self.app).connected)
        second = self.cameras.control.take_over('second')
        self.cameras.control.release(first)
        self.assertTrue(sample(self.app).connected)
        self.assertEqual(self.cameras.take_notifications(second), [('pending', 'info')])
        self.cameras.control.release(second)
        self.assertFalse(sample(self.app).connected)
        self.assertEqual(self.bus.events, [('', 'init')])
        self.assertEqual(self.bus.scans, 1)

    async def test_independent_rates_and_reset_on_camera_switch(self):
        # Drive the analysis iterations explicitly so that one frame is skipped.
        stream = self.cameras.measurements
        with patch.object(stream.analysis, 'start'):
            await self.app.startup()
        a, b = self.cameras.devices
        first = await self.cameras.connect(a, start=True)
        second = await self.cameras.connect(b)
        first.manager.publish()
        self.assertTrue(stream.analysis.process_next())
        initial = sample(self.app)
        self.assertEqual([p for _, p in initial.cameras], ['Active', 'Standby'])
        self.assertIsNone(initial.capture.fps)
        first.manager.publish()
        first.manager.publish()
        self.assertTrue(stream.analysis.process_next())
        calls = list(self.bus.events)
        current = sample(self.app, replace(initial, sampled=time.monotonic() - 1))
        self.assertEqual(self.bus.events, calls)
        self.assertAlmostEqual(current.capture.fps, 2 * current.analysis.fps)
        self.assertGreaterEqual(current.analysis.timestamp, current.capture.timestamp)
        stream.invalidate()
        self.assertIsNone(sample(self.app).analysis.timestamp)
        await self.cameras.start(second)
        second.manager.publish()
        changed = sample(self.app, current)
        self.assertIsNone(changed.capture.fps)
        self.assertIsNone(changed.analysis.timestamp)
        self.assertTrue(changed.cameras[0][0].startswith('#2'))
        await self.cameras.stop(second)
        self.assertIsNone(sample(self.app, changed).analysis)

    async def test_demo_progress_without_camera_or_page(self):
        app = ProfilerApplication(demo=True, runtime_dir=self.folder)
        self.addAsyncCleanup(app.shutdown)
        with patch('beam_profiler.analysis_service.make_demo_frame', return_value=np.ones((16, 16))):
            await app.startup()
            for _ in range(100):
                current = sample(app)
                if current.analysis.timestamp is not None:
                    break
                await asyncio.sleep(0.01)
            self.assertFalse(current.connected)
            self.assertIsNotNone(current.capture.timestamp)
            self.assertIsNotNone(current.analysis.timestamp)
            self.assertEqual(current.backends, 'SDKs skipped')
            self.assertFalse(self.bus.events)
            self.assertEqual(self.bus.scans, 0)

    async def test_fast_reconnect_to_same_session_resets_both_rates(self):
        stream = self.cameras.measurements
        with patch.object(stream.analysis, 'start'):
            await self.app.startup()
        session = await self.cameras.connect(self.cameras.devices[0], start=True)
        session.manager.publish()
        self.assertTrue(stream.analysis.process_next())
        previous = sample(self.app)
        old = session.manager
        await self.cameras.reconnect(session)
        self.assertIsNot(old, session.manager)
        self.assertEqual(old.frame_progress[0], session.manager.frame_progress[0])
        session.manager.publish()
        self.assertTrue(stream.analysis.process_next())
        new = sample(self.app, replace(previous, sampled=time.monotonic() - 1))
        self.assertNotEqual(new.source, previous.source)
        self.assertIsNone(new.capture.fps)
        self.assertIsNone(new.analysis.fps)

    async def test_shortcuts_reuse_url_and_log_directory(self):
        with patch('beam_profiler.status_console.webbrowser.open') as browser, \
                patch('beam_profiler.status_console.os.startfile', create=True) as folder:
            self.console._handle_key('o')
            browser.assert_called_once_with('http://127.0.0.1:8099')
            self.console._handle_key('l')
            folder.assert_called_once_with(self.folder)
        self.assertFalse(self.bus.events)

    async def test_quit_failure_allows_retry_and_preserves_preference(self):
        await self.app.startup()
        target = await self.cameras.connect(self.cameras.devices[0], start=True)
        before = StartupPreferences.read(self.cameras.preferences_path)
        self.bus.failures.add(('A', 'close'))
        await self.console._quit()
        self.stop.assert_not_called()
        self.assertFalse(self.cameras.shutting_down)
        self.assertIsNotNone(target.manager)
        self.assertNotIn(('', 'finalize'), self.bus.events)
        self.bus.failures.clear()
        self.console._request_quit()
        self.console._request_quit()
        await self.console._quitting
        self.stop.assert_called_once_with()
        self.assertTrue(self.app.closed)
        self.assertFalse(self.bus.opened)
        self.assertEqual(StartupPreferences.read(self.cameras.preferences_path), before)

    async def test_panel_bounds_and_sanitization(self):
        status = replace(sample(self.app), cameras=tuple(
            ('A\033[2J' + 'x' * 100, 'Standby') for _ in range(20)))
        events = tuple(logging.LogRecord('test', logging.WARNING, '', 0, f'event {i}\nextra', (), None)
                       for i in range(10))
        for width, height in ((58, 17), (80, 24), (120, 40)):
            with self.subTest(size=(width, height)):
                panel = render(status, version='1.2', started=status.sampled, url=self.console.url,
                               events=events, size=os.terminal_size((width, height)))
                self.assertNotIn('\033[2J', panel)
                self.assertNotIn('extra', panel)
                self.assertIn('[Q] Quit', panel)
                self.assertIn('event 9', panel)
                self.assertNotIn('event 3', panel)
                lines = re.sub(r'\033\[[0-9]*[A-Zm]', '', panel).splitlines()
                self.assertLessEqual(len(lines), height)
                self.assertTrue(all(len(line) < width for line in lines))
