import asyncio
from pathlib import Path
import tempfile
import unittest

from beam_profiler.application import ProfilerApplication
from beam_profiler.auto_exposure import AutoExposureStatus
from beam_profiler.control import Control, ControlLost
from tests.fake_camera import FakeBus, Gate


class TestPageControl(unittest.TestCase):
    def test_first_page_and_manual_takeover(self):
        control = Control()
        first = control.enter('a')
        self.assertIsNotNone(first)
        self.assertIsNone(control.enter('b'))
        owner = control.take_over('b')
        control.release(first)
        self.assertIs(control.enter('b'), owner)
        self.assertIsNone(control.enter('a'))
        with self.assertRaises(ControlLost):
            control.check(first)

    def test_returning_to_original_page_cannot_revalidate_old_requests(self):
        control = Control()
        old = control.enter('a')
        control.take_over('b')
        new = control.take_over('a')
        control.release(old)
        with self.assertRaises(ControlLost):
            control.check(old)
        control.check(new)


class TestPendingOperations(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus = FakeBus('A', 'B')
        self.bus.install(self)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.app = ProfilerApplication(camera=0, runtime_dir=self.folder)
        await self.app.startup()
        self.addAsyncCleanup(self.app.shutdown)
        self.c = self.app.cameras
        self.s = self.c.active
        self.owner = self.c.control.enter('first')
        self.assertIsNone(self.c.control.enter('second'))

    async def test_waiting_writes_and_quit_recheck_after_takeover(self):
        gate = self.bus.gates['A', 'exposure'] = Gate()
        pending = asyncio.create_task(self.c.controls.set_exposure(self.s, 6200, lease=self.owner))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            old = [asyncio.create_task(coro) for coro in (
                self.c.controls.set_gain(self.s, 4, lease=self.owner),
                self.c.stop(self.s, lease=self.owner),
                self.c.disconnect_all(lease=self.owner),
                self.app.shutdown(lease=self.owner))]
            await asyncio.sleep(0)
            new = self.c.control.take_over('second')
            self.c.control.release(self.owner)
        finally:
            gate.release.set()
        self.assertEqual(await pending, 6200)
        for result in await asyncio.gather(*old, return_exceptions=True):
            self.assertIsInstance(result, ControlLost)
        self.assertFalse(self.app.closed)
        self.assertIs(self.s, self.c.active)
        self.assertEqual(self.s.config.status.exposure_us, 6200)
        self.assertEqual(self.s.config.status.gain_value, 0)
        self.assertIs(self.c.control.owner, new)
        # The in-flight exposure write owns one pause and one restart.
        self.assertEqual([action for _, action in self.bus.events if action in ('start', 'stop')],
                         ['start', 'stop', 'start'])

    async def test_old_owner_cannot_modify_or_consume_operation_results(self):
        current = self.c.control.take_over('second')
        self.c.notify('exposure complete', 'positive')
        with self.assertRaises(ControlLost):
            self.c.take_notifications(self.owner)
        for operation in (
                self.app.shutdown(lease=self.owner),
                self.c.controls.set_exposure(self.s, 4200, lease=self.owner),
                self.c.refresh(lease=self.owner),
                self.c.disconnect(self.s, lease=self.owner),
                self.c.set_restore(False, lease=self.owner)):
            with self.assertRaises(ControlLost):
                await operation
        self.assertEqual(self.c.take_notifications(current), [('exposure complete', 'positive')])
        self.assertEqual(self.c.take_notifications(current), [])
        self.assertTrue(self.c.preferences.restore_last_camera)
        self.assertEqual(self.s.config.status.exposure_us, 10000)

    async def test_shutdown_waits_for_blocked_open_and_releases_late_handle(self):
        gate = self.bus.gates['B', 'open'] = Gate()
        pending = asyncio.create_task(self.c.connect(self.c.devices[1]))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            closing = asyncio.create_task(self.app.shutdown())
            await asyncio.sleep(0)
            self.assertNotIn(('', 'finalize'), self.bus.events)
        finally:
            gate.release.set()
        with self.assertRaisesRegex(Exception, 'superseded'):
            await pending
        self.assertTrue(await closing)
        self.assertFalse(self.bus.opened)
        self.assertEqual(self.bus.events.count(('B', 'close')), 1)
        self.assertEqual(self.bus.events[-1], ('', 'finalize'))

    async def test_takeover_keeps_background_wait_until_server_shutdown(self):
        self.s.manager.exposure = 800_000
        capture = asyncio.create_task(self.c.controls.capture_background(self.s, lease=self.owner))
        await asyncio.sleep(0)
        cancel = self.s.background_cancel
        self.assertIsNotNone(cancel)
        self.c.control.take_over('second')
        with self.assertRaises(ControlLost):
            self.c.controls.clear_background(self.s, lease=self.owner)
        with self.assertRaises(ControlLost):
            await self.c.stop(self.s, lease=self.owner)
        self.assertFalse(cancel.is_set())
        self.assertTrue(await asyncio.wait_for(self.app.shutdown(), 2))
        self.assertTrue(cancel.is_set())
        self.assertFalse(await capture)
        self.assertFalse(self.bus.opened)
        self.assertEqual(self.bus.events[-1], ('', 'finalize'))

    async def test_only_shutdown_interrupts_a_trial_after_takeover_and_background_clear(self):
        gate = Gate()
        self.s.manager._get_auto_exposure_max_value = lambda: 255
        trial = []

        def capture(*, cancel, **kwargs):
            trial.append(cancel)
            gate.entered.set()
            cancel.wait(3)
            raise TimeoutError('Trial interrupted')

        self.s.manager._grab_single_frame = capture
        pending = asyncio.create_task(self.c.controls.auto_expose(self.s, lease=self.owner))
        self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
        current = self.c.control.take_over('second')
        self.c.controls.clear_background(self.s, lease=current)
        with self.assertRaises(ControlLost):
            await self.c.stop(self.s, lease=self.owner)
        self.assertFalse(trial[0].is_set())
        self.assertTrue(await asyncio.wait_for(self.app.shutdown(), 2))
        self.assertEqual((await pending).status, AutoExposureStatus.CANCELLED)
        self.assertEqual(len(trial), 1)
        self.assertTrue(trial[0].is_set())
        self.assertFalse(self.bus.opened)
        self.assertEqual(self.bus.events[-1], ('', 'finalize'))

    async def test_quit_from_current_owner_prevents_late_recovery_start(self):
        gate = self.bus.gates['A', 'open'] = Gate()
        self.s.manager.worker_alive = False
        self.c.recovery.check()
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            closing = asyncio.create_task(self.app.shutdown(lease=self.owner))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        self.assertTrue(await closing)
        self.assertFalse(self.bus.opened)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        self.assertEqual(self.bus.events.count(('A', 'close')), 2)
        self.assertEqual(self.bus.events[-1], ('', 'finalize'))
