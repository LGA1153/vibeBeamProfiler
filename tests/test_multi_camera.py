import asyncio
from unittest.mock import patch

from beam_profiler._camera_base import CameraError, CameraStopError
from beam_profiler.application_state import Reference
from beam_profiler.control import ControlLost
from beam_profiler.camera_session import CameraSessionController
from beam_profiler.preferences import StartupPreferences
from tests.fake_camera import Gate, device
from tests.test_camera_commands import SessionTest


class TestMultiCamera(SessionTest):
    async def test_slow_disconnect_save_does_not_block_next_open_or_overwrite_it(self):
        a = await self.cameras.connect(self.a, start=True)
        gate, opened = Gate(), Gate()
        write = StartupPreferences.write

        def slow_first_write(choice, path):
            if choice.last_camera is None:
                gate.wait()
            write(choice, path)

        self.bus.gates['B', 'open'] = opened
        with patch.object(StartupPreferences, 'write', slow_first_write):
            closing = asyncio.create_task(self.cameras.disconnect(a))
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            opening = asyncio.create_task(self.cameras.connect(self.b))
            try:
                self.assertTrue(await asyncio.to_thread(opened.entered.wait, 2))
                self.assertFalse(a.manager)
            finally:
                opened.release.set()
                gate.release.set()
                await asyncio.gather(closing, opening)
        self.assertEqual(StartupPreferences.read(self.cameras.preferences_path).last_camera.identity,
                         self.b.stable_id)

    async def test_slow_preference_write_does_not_block_first_frame_after_switch(self):
        a = await self.cameras.connect(self.a)
        b = await self.cameras.connect(self.b)
        await self.cameras.start(b)
        gate = Gate()
        with patch.object(StartupPreferences, 'write', side_effect=lambda path: gate.wait()):
            switching = asyncio.create_task(self.cameras.start(a))
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
                self.assertIs(self.stream.active, a)
                a.manager.publish(123)
                self.assertTrue(self.stream.analysis.process_next())
                self.assertEqual(self.stream.latest_analysis().result.peak_fluence, 123)
            finally:
                gate.release.set()
                await switching
        self.assertFalse(self.cameras.preferences.last_camera.active)

    async def test_two_standby_sessions_have_no_source_and_switch_without_opening_again(self):
        a = await self.cameras.connect(self.a)
        b = await self.cameras.connect(self.b)
        self.assertFalse(self.bus.streaming)
        self.assertIsNone(self.stream.analysis_job())
        for s in (a, b, a, b, a):
            await self.cameras.start(s)
            self.assertEqual(len(self.bus.streaming), 1)
            self.assertIs(self.stream.active, s)
            self.assertIsNone(self.stream.latest_analysis())
            self.assertFalse(self.stream.analysis.process_next())
            s.manager.publish()
            self.assertTrue(self.stream.analysis.process_next())
        await self.cameras.disconnect_all()
        events = [event for event in self.bus.events if event[1] != 'read']
        self.assertEqual(events[:7], [('A', 'open'), ('B', 'open'), ('A', 'start'),
                                      ('A', 'stop'), ('B', 'start'), ('B', 'stop'), ('A', 'start')])
        self.assertEqual(self.bus.peak_streams, 1)
        self.assertEqual(self.bus.peak_handles, 2)
        for serial in ('A', 'B'):
            self.assertEqual(events.count((serial, 'open')), 1)
            self.assertEqual(events.count((serial, 'close')), 1)
        c = await self.cameras.connect(self.a)
        self.assertTrue(c.manager.is_open)

    async def test_standby_lifecycle_does_not_invalidate_active_measurements(self):
        a = await self.cameras.connect(self.a, start=True)
        self.stream.configure(average=True, adaptive=False)  # Uniform fake frames
        a.manager.publish(4)
        self.stream.analysis.process_next()
        snapshot = self.stream.latest_analysis()
        b = await self.cameras.connect(self.b)
        await self.controls.set_exposure(b, 12000)
        await self.controls.set_roi(b, 16, 16, 16, 16)
        await self.cameras.refresh()
        self.assertIs(self.stream.latest_analysis(), snapshot)
        b.manager.worker_alive = False
        self.cameras.recovery.check()
        self.assertFalse(self.cameras.recovery.tasks)
        await self.cameras.disconnect(b)
        self.assertIs(self.stream.latest_analysis(), snapshot)
        a.manager.publish(15)
        self.stream.analysis.process_next()
        self.assertEqual(self.stream.latest_analysis().statistics.sample_count, 2)

    async def test_delayed_old_results_cannot_cross_identical_frame_numbers_or_return_switch(self):
        a = await self.cameras.connect(self.a)
        b = await self.cameras.connect(self.b)
        lease = self.cameras.control.enter('test')
        for session in (a, b):
            self.cameras.set_profile(session, lease=lease, average=True, adaptive=False)
        await self.cameras.start(a)
        a.manager.publish(2)
        self.stream.analysis.process_next()
        old = self.stream.latest_analysis()
        for target in (b, a):
            await self.cameras.start(target)
            self.assertIsNone(self.stream.latest_analysis())
            self.assertFalse(self.stream.publish(old.configuration_token, old.frame_snapshot, old.result))
            target.manager.publish(5)
            self.assertTrue(self.stream.analysis.process_next())
            new = self.stream.latest_analysis()
            self.assertEqual(new.statistics.sample_count, 1)
            self.assertEqual(new.result.peak_fluence, 5)
            self.assertIsNot(new.result.frame, old.result.frame)
            self.assertFalse(self.stream.publish(old.configuration_token, old.frame_snapshot, old.result))
            self.assertIs(self.stream.latest_analysis(), new)

    async def test_isolated_camera_memory_restored_after_standby_and_release(self):
        a = await self.cameras.connect(self.a, start=True)
        await self.controls.set_exposure(a, 3100)
        await self.controls.set_roi(a, 28, 24, 32, 24)
        await self.capture(a, 3)
        a.image.reference = Reference(3, 7)
        a.image.set_pitch(3.456)
        a.image.set_unit('mm')
        b = await self.cameras.connect(self.b)
        await self.cameras.start(b)
        self.assertIsNone(b.image.reference)
        self.assertIsNone(b.dark_frame)
        self.assertIsNone(b.image.pixel_size_um)
        await self.capture(b, 7)
        b.image.reference = Reference(15, 20)
        await self.cameras.start(a)
        self.assertEqual(a.image.reference, Reference(3, 7))
        self.assertEqual(a.dark_frame.mean(), 3)
        self.assertEqual(a.image.display_unit, 'mm')
        await self.cameras.disconnect(a)
        self.assertIsNone(self.cameras.active)
        self.assertEqual(b.phase, 'Standby')
        a2 = await self.cameras.connect(self.a)
        self.assertEqual(a2.config.status.exposure_us, 3100)
        self.assertEqual(a2.config.roi, (12, 12, 32, 24))
        self.assertTrue(a2.image.restored)
        self.assertEqual(a2.image.pixel_size_um, 3.456)
        self.assertEqual(a2.image.reference, Reference(3, 7))
        self.assertEqual(a2.dark_frame.mean(), 3)
        self.assertEqual(b.image.reference, Reference(15, 20))
        self.assertEqual(b.dark_frame.mean(), 7)

    async def test_already_owned_or_reordered_camera_cannot_be_opened_twice(self):
        a = await self.cameras.connect(self.a)
        self.bus.devices = [device('B'), device('A', 1)]
        await self.cameras.refresh()
        for d in (self.a, self.cameras.devices[1]):
            with self.assertRaises(CameraError):
                await self.cameras.connect(d)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)
        await self.cameras.disconnect(a)
        self.bus.devices = [device('A'), device('A', 1)]
        await self.cameras.refresh()
        with self.assertRaises(CameraError):
            await self.cameras.connect(self.cameras.devices[0])
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)

    async def test_ambiguous_or_missing_identity_never_restores_image_state(self):
        self.bus.devices = [device('')]
        await self.cameras.refresh()
        d = self.cameras.devices[0]
        s = await self.cameras.connect(d)
        s.image.reference = Reference(2, 2)
        await self.cameras.disconnect(s)
        other = await self.cameras.connect(d)
        self.assertIsNone(other.image.reference)
        self.assertIsNone(self.cameras.preferences.last_camera)
        self.assertFalse(self.cameras._cache)

    async def test_unverified_retained_handle_cannot_be_reopened_under_another_label(self):
        # The bus reordered after discovery. Opening index 0 returned B, and
        # closing B failed before the controller could adopt the handle.
        self.bus.devices = [device('B'), device('A', 1)]
        self.bus.failures.add(('B', 'close'))
        with self.assertRaises(CameraStopError):
            await self.cameras.connect(self.a)
        retained, = self.cameras.sessions.values()
        self.assertEqual(retained.manager.device.serial, 'B')
        await self.cameras.refresh()
        actual = self.cameras.devices[0]
        self.assertIn('identity unconfirmed', retained.error)
        self.assertIsNone(self.cameras.conflicting_session(device('C', backend='other')))
        with self.assertRaisesRegex(CameraError, 'unverified handle'):
            await self.cameras.connect(actual)
        self.assertEqual(self.bus.events.count(('B', 'open')), 1)
        self.bus.failures.clear()
        await self.cameras.disconnect(retained)
        confirmed = await self.cameras.connect(actual)
        self.assertEqual(confirmed.device.serial, 'B')

    async def test_confirmed_retained_handle_does_not_block_unrelated_camera(self):
        a = await self.cameras.connect(self.a)
        self.bus.failures.add(('A', 'close'))
        with self.assertRaises(CameraStopError):
            await self.cameras.disconnect(a)
        b = await self.cameras.connect(self.b)
        self.assertEqual(b.phase, 'Standby')
        self.assertEqual(self.cameras.held_count, 2)

    async def test_stop_failure_blocks_start_of_another_until_retry(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        self.bus.failures.add(('A', 'stop'))
        for _ in range(2):
            with self.assertRaises(CameraStopError):
                await self.cameras.start(b)
        self.assertIsNone(self.stream.analysis_job())
        self.assertNotIn(('B', 'start'), self.bus.events)
        self.assertTrue(a.manager.is_open)
        self.bus.failures.clear()
        await self.cameras.stop(a)
        await self.cameras.start(b)
        self.assertEqual(self.bus.peak_streams, 1)

    async def test_failed_start_leaves_original_in_standby(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        self.bus.failures.add(('B', 'start'))
        with self.assertRaisesRegex(CameraError, 'start'):
            await self.cameras.start(b)
        self.assertFalse(self.bus.streaming)
        self.assertEqual(a.phase, 'Standby')
        self.assertEqual(b.phase, 'Standby')
        self.assertTrue(b.error)
        self.assertIsNone(self.stream.analysis_job())
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_disconnect_all_retains_each_failure_and_retries_only_failed_handles(self):
        self.bus.devices.append(device('C', 2))
        await self.cameras.refresh()
        sessions = [await self.cameras.connect(d) for d in self.cameras.devices]
        await self.cameras.start(sessions[1])
        self.bus.failures = {('A', 'close'), ('B', 'stop')}
        with self.assertRaises(CameraStopError):
            await self.cameras.disconnect_all()
        self.assertEqual(self.cameras.held_count, 2)
        self.assertEqual([s.phase for s in self.cameras.sessions.values()], ['Release failed', 'Stop failed'])
        self.assertTrue(all(s.error for s in self.cameras.sessions.values()))
        self.assertIsNone(StartupPreferences.read(self.cameras.preferences_path).last_camera)
        with self.assertRaises(CameraError):
            await self.cameras.connect(self.a)
        self.bus.failures.clear()
        await self.cameras.disconnect_all()
        self.assertEqual(self.bus.events.count(('C', 'close')), 1)
        self.assertEqual(self.bus.events.count(('B', 'close')), 1)
        self.assertFalse(self.cameras.sessions)

    async def test_old_page_queued_start_cannot_override_new_page(self):
        a = await self.cameras.connect(self.a)
        b = await self.cameras.connect(self.b)
        old = self.cameras.control.enter('first')
        async with self.cameras.operation_lock:
            first = asyncio.create_task(self.cameras.start(a, lease=old))
            await asyncio.sleep(0)
            new = self.cameras.control.take_over('second')
            second = asyncio.create_task(self.cameras.start(b, lease=new))
        with self.assertRaises(ControlLost):
            await first
        await second
        self.assertIs(self.cameras.active, b)
        self.assertNotIn(('A', 'start'), self.bus.events)
        await asyncio.gather(self.cameras.start(a, lease=new), self.cameras.start(b, lease=new))
        self.assertEqual(self.bus.peak_streams, 1)
        self.assertIs(self.cameras.active, b)

    async def test_queued_write_cannot_follow_source_switch(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        async with self.cameras.operation_lock:
            switch = asyncio.create_task(self.cameras.start(b))
            write = asyncio.create_task(self.controls.set_exposure(a, 7777))
            await asyncio.sleep(0)
        await switch
        with self.assertRaises(CameraError):
            await write
        self.assertNotIn(('B', 'exposure'), self.bus.events)
        self.assertNotIn(('A', 'exposure'), self.bus.events)

    async def test_switch_during_temporary_stop_updates_last_opened_camera(self):
        b = await self.cameras.connect(self.b)
        a = await self.cameras.connect(self.a)
        await self.cameras.start(a)
        gate = self.bus.gates['A', 'format'] = Gate()
        change = asyncio.create_task(self.controls.set_pixel_format(a, 'Mono12'))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            switch = asyncio.create_task(self.cameras.start(b))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        await asyncio.gather(change, switch)
        self.assertIs(self.cameras.active, b)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        target = StartupPreferences.read(self.cameras.preferences_path).last_camera
        self.assertEqual(target.identity, a.identity)
        self.assertFalse(target.active)

    async def test_invalidated_switch_target_does_not_strand_a_paused_source(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        self.bus.failures.add(('B', 'read'))
        async with self.cameras.operation_lock:
            change = asyncio.create_task(self.controls.set_exposure(a, 7000))
            update = asyncio.create_task(self.controls.set_gain(b, 2))
            switch = asyncio.create_task(self.cameras.start(b))
            await asyncio.sleep(0)
        with self.assertRaisesRegex(CameraError, 'readback'):
            await update
        with self.assertRaisesRegex(CameraError, 'Connect the target'):
            await switch
        self.assertEqual(await change, 7000)
        self.assertIs(self.cameras.active, a)
        self.assertEqual(self.bus.streaming, {a.manager})
        self.assertNotIn(('B', 'start'), self.bus.events)

    async def test_expired_queued_stop_cannot_cancel_resume_after_settings(self):
        await self._check_expired_stop('settings')

    async def test_cancelling_the_page_handler_does_not_abandon_a_pending_restart(self):
        await self._check_expired_stop('settings', cancel_handler=True)

    async def test_expired_queued_stop_cannot_cancel_automatic_recovery(self):
        await self._check_expired_stop('automatic')

    async def test_expired_queued_stop_cannot_cancel_manual_reconnect(self):
        await self._check_expired_stop('manual')

    async def _check_expired_stop(self, action, *, cancel_handler=False):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        old = self.cameras.control.take_over('first')
        block = self.bus.gates['B', 'gain'] = Gate()
        first = self.bus.gates['A', 'exposure' if action == 'settings' else 'open'] = Gate()
        if action == 'automatic':
            self.cameras.recovery.delays = (0.,)
            a.manager.worker_alive = False
            self.cameras.recovery.check()
            work = a.recovery
        elif action == 'manual':
            work = asyncio.create_task(self.cameras.reconnect(a, lease=old))
        else:
            work = asyncio.create_task(self.controls.set_exposure(a, 7000, lease=old))
        try:
            self.assertTrue(await asyncio.to_thread(first.entered.wait, 3))
            update = asyncio.create_task(self.controls.set_gain(b, 2, lease=old))
            stop = asyncio.create_task(self.cameras.stop(a, lease=old))
            await asyncio.sleep(0)
            first.release.set()
            self.assertTrue(await asyncio.to_thread(block.entered.wait, 3))
            self.cameras.control.take_over('second')
            if cancel_handler:
                work.cancel()
                await asyncio.sleep(0)
        finally:
            first.release.set()
            block.release.set()
        with self.assertRaises(ControlLost):
            await stop
        await asyncio.gather(work, update)
        self.assertIs(self.cameras.active, a)
        self.assertEqual(self.bus.streaming, {a.manager})
        self.assertIs(self.stream.analysis_job()[0], a.manager)
        self.assertEqual(self.bus.peak_streams, 1)

    async def test_takeover_during_cleanup_of_late_open_preserves_last_retry(self):
        a = await self.cameras.connect(self.a, start=True)
        old = self.cameras.control.enter('first')
        self.cameras.recovery.delays = (0.,)
        opening = self.bus.gates['A', 'open'] = Gate()
        closing = Gate()
        a.manager.worker_alive = False
        self.cameras.recovery.check()
        try:
            self.assertTrue(await asyncio.to_thread(opening.entered.wait, 3))
            self.bus.gates['A', 'close'] = closing
            stop = asyncio.create_task(self.cameras.stop(a, lease=old))
            await asyncio.sleep(0)
            opening.release.set()
            self.assertTrue(await asyncio.to_thread(closing.entered.wait, 3))
            self.cameras.control.take_over('second')
        finally:
            opening.release.set()
            closing.release.set()
        with self.assertRaises(ControlLost):
            await stop
        await self.cameras.recovery.finish()
        self.assertIs(self.cameras.active, a)
        self.assertEqual(self.bus.peak_handles, 1)
        self.assertEqual(self.bus.events.count(('A', 'start')), 2)

    async def test_stop_during_manual_reconnect_preserves_standby_without_restart(self):
        a = await self.cameras.connect(self.a, start=True)
        opening = self.bus.gates['A', 'open'] = Gate()
        reconnect = asyncio.create_task(self.cameras.reconnect(a))
        try:
            self.assertTrue(await asyncio.to_thread(opening.entered.wait, 3))
            stop = asyncio.create_task(self.cameras.stop(a))
            await asyncio.sleep(0)
        finally:
            opening.release.set()
        await asyncio.gather(reconnect, stop)
        self.assertEqual(a.phase, 'Standby')
        self.assertFalse(a.desired_active)
        self.assertFalse(self.cameras.preferences.last_camera.active)
        self.assertTrue(a.manager.is_open)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_disconnect_while_reconnect_is_closing_skips_the_next_open(self):
        a = await self.cameras.connect(self.a, start=True)
        closing = self.bus.gates['A', 'close'] = Gate()
        scans = self.bus.scans
        reconnect = asyncio.create_task(self.cameras.reconnect(a))
        try:
            self.assertTrue(await asyncio.to_thread(closing.entered.wait, 3))
            release = asyncio.create_task(self.cameras.disconnect(a))
            await asyncio.sleep(0)
        finally:
            closing.release.set()
        await asyncio.gather(reconnect, release)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)
        self.assertEqual(self.bus.events.count(('A', 'close')), 1)
        self.assertEqual(self.bus.scans, scans)
        self.assertFalse(self.cameras.sessions or self.bus.opened)
        self.assertIsNone(self.cameras.preferences.last_camera)

    async def test_disconnect_all_during_manual_reopen_skips_restoration_writes(self):
        a = await self.cameras.connect(self.a, start=True)
        opening = self.bus.gates['A', 'open'] = Gate()
        reconnect = asyncio.create_task(self.cameras.reconnect(a))
        try:
            self.assertTrue(await asyncio.to_thread(opening.entered.wait, 3))
            release = asyncio.create_task(self.cameras.disconnect_all())
            await asyncio.sleep(0)
        finally:
            opening.release.set()
        await asyncio.gather(reconnect, release)
        self.assertFalse(self.cameras.sessions or self.bus.opened)
        self.assertEqual(self.bus.events.count(('A', 'close')), 2)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        self.assertNotIn(('A', 'format'), self.bus.events)
        self.assertNotIn(('A', 'exposure'), self.bus.events)

    async def test_takeover_invalidates_release_during_manual_reconnect_cleanup(self):
        a = await self.cameras.connect(self.a, start=True)
        old = self.cameras.control.enter('first')
        opening = self.bus.gates['A', 'open'] = Gate()
        closing = Gate()
        reconnect = asyncio.create_task(self.cameras.reconnect(a, lease=old))
        try:
            self.assertTrue(await asyncio.to_thread(opening.entered.wait, 3))
            self.bus.gates['A', 'close'] = closing
            release = asyncio.create_task(self.cameras.disconnect(a, lease=old))
            await asyncio.sleep(0)
            opening.release.set()
            self.assertTrue(await asyncio.to_thread(closing.entered.wait, 3))
            self.cameras.control.take_over('second')
        finally:
            opening.release.set()
            closing.release.set()
        with self.assertRaises(ControlLost):
            await release
        await reconnect
        self.assertIs(self.cameras.active, a)
        self.assertEqual(self.bus.streaming, {a.manager})
        self.assertEqual(self.bus.peak_handles, 1)
        self.assertEqual(self.bus.events.count(('A', 'exposure')), 1)
        self.assertTrue(self.cameras.preferences.last_camera.active)

    async def test_disconnect_all_discards_late_and_queued_opens(self):
        gate = self.bus.gates['A', 'open'] = Gate()
        opening = asyncio.create_task(self.cameras.connect(self.a))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            queued = asyncio.create_task(self.cameras.connect(self.b))
            closing = asyncio.create_task(self.cameras.disconnect_all())
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        for op in (opening, queued):
            with self.assertRaises(CameraError):
                await op
        await closing
        self.assertNotIn(('B', 'open'), self.bus.events)
        self.assertEqual(self.bus.events.count(('A', 'close')), 1)
        self.assertFalse(self.cameras.sessions)

    async def test_switch_during_recovery_closes_late_handle_before_start(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        gate = self.bus.gates['A', 'open'] = Gate()
        a.manager.worker_alive = False
        self.cameras.recovery.check()
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            switch = asyncio.create_task(self.cameras.start(b))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        await switch
        async with asyncio.timeout(1):
            await self.cameras.recovery.finish()
        self.assertIs(self.cameras.active, b)
        self.assertEqual(self.bus.events[-2:], [('A', 'close'), ('B', 'start')])
        self.assertEqual(self.bus.peak_streams, 1)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_restart_opens_only_last_connected_and_respects_its_latest_state(self):
        a = await self.cameras.connect(self.a, start=True)
        b = await self.cameras.connect(self.b)
        for desired in (False, True):
            if desired:
                await self.cameras.start(b)
            async with self.cameras.operation_lock:
                await self.cameras.release_all()
            next_run = CameraSessionController(self.folder)
            await next_run.startup(None)
            self.assertEqual(next_run.held_count, 1)
            restored, = next_run.sessions.values()
            self.assertEqual(restored.device.serial, 'B')
            self.assertEqual(restored.desired_active, desired)
            async with next_run.operation_lock:
                await next_run.release_all()
            a = await self.cameras.connect(self.a)
            b = await self.cameras.connect(self.b)
        await self.cameras.start(a)
        self.assertFalse(self.cameras.preferences.last_camera.active)
        await self.cameras.disconnect(b)
        self.assertTrue(a.manager.is_open)
        self.assertIsNone(self.cameras.preferences.last_camera)
