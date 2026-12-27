import asyncio
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from beam_profiler import _camera_base
from beam_profiler.application import ProfilerApplication
from beam_profiler.application_state import AnalysisProfile, BeamMarkers
from beam_profiler.control import ControlLost
from beam_profiler.display_preferences import DisplayPreferences
from beam_profiler.preferences import StartupPreferences
from live_profiler_web import _build_argument_parser
from tests.fake_camera import FakeBus, Gate, device


class TestStartup(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bus = FakeBus('A', 'B')
        self.driver = self.bus.install(self)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / 'user_settings.json'
        self.choice = StartupPreferences().opened(self.bus.devices[1], True)

    async def start(self, **kwargs):
        app = ProfilerApplication(runtime_dir=self.folder, **kwargs)
        self.addAsyncCleanup(app.shutdown)
        await app.startup()
        return app

    def test_cli_zero_is_not_an_omitted_index(self):
        parser = _build_argument_parser()
        self.assertIsNone(parser.parse_args([]).camera)
        self.assertEqual(parser.parse_args(['--camera', '0']).camera, 0)

    async def test_first_use_scan_and_rescan_do_not_open_handles(self):
        app = await self.start()
        self.assertIsNone(app.cameras.active)
        self.assertEqual(len(app.cameras.devices), 2)
        for _ in range(4):
            await app.cameras.refresh()
        self.bus.devices.clear()
        await app.cameras.refresh()
        self.assertFalse(app.cameras.devices)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.bus.events, [('', 'init')])
        self.assertEqual(self.bus.scans, 6)

    async def test_demo_does_not_even_initialize_an_sdk_or_change_preferences(self):
        self.choice.write(self.path)
        before = self.path.read_bytes()
        app = await self.start(demo=True, camera=0)
        await app.cameras.refresh()
        await app.cameras.set_restore(False)
        await app.shutdown()
        self.assertEqual(self.bus.scans, 0)
        self.assertFalse(self.bus.events)
        self.assertEqual(self.path.read_bytes(), before)

    async def test_display_preferences_survive_demo_and_camera_restarts_independently(self):
        self.choice.with_pitch(self.choice.last_camera.identity, 2.4).write(self.path)
        camera_data = self.path.read_bytes()
        quick = self.folder / 'quick_save.json'
        quick.write_text('{"centroid": true, "alignment": false}', encoding='utf-8')
        quick_data = quick.read_bytes()
        app = await self.start(demo=True)
        self.assertFalse(app.display_path.exists())
        selection = BeamMarkers(axes=False, centroid=False, integration_window=True)
        app.set_markers(selection, lease=app.cameras.control.enter('demo'))
        await app.shutdown()
        self.assertEqual(self.path.read_bytes(), camera_data)
        self.assertEqual(quick.read_bytes(), quick_data)
        second = await self.start()
        self.assertEqual(second.cameras.active.device.serial, 'B')
        self.assertEqual(second.cameras.display.markers, selection)
        self.assertTrue(second.quick_save.options.centroid)
        self.assertFalse(second.quick_save.options.alignment)
        changed = replace(selection, ellipse=False)
        second.set_markers(changed, lease=second.cameras.control.enter('camera'))
        await second.shutdown()
        third = await self.start(demo=True)
        self.assertEqual(third.cameras.display.markers, changed)
        self.assertEqual(self.path.read_bytes(), camera_data)
        self.assertEqual(quick.read_bytes(), quick_data)

    async def test_display_preferences_validate_each_switch_and_isolate_damaged_json(self):
        path = self.folder / 'display.json'
        path.write_text('{"axes": false, "centroid": 0, "ellipse": "false", '
                        '"integration_window": true, "other": true}', encoding='utf-8-sig')
        app = await self.start(demo=True)
        self.assertEqual(app.cameras.display.markers, BeamMarkers(axes=False, integration_window=True))
        await app.shutdown()
        path.write_text('{', encoding='utf-8')
        self.choice.write(self.path)
        app = await self.start()
        self.assertEqual(app.cameras.active.device.serial, 'B')
        self.assertEqual(app.cameras.display.markers, BeamMarkers())
        self.assertTrue(any('display settings' in msg and kind == 'warning'
                            for msg, kind in app.cameras.notifications))
        await app.shutdown()
        self.assertEqual(path.read_text(encoding='utf-8'), '{')

    async def test_idle_defaults_anonymous_camera_and_demo_are_separate(self):
        app = await self.start()
        c = app.cameras
        lease = c.control.enter('preferences')
        c.set_profile(None, lease=lease, adaptive=False, max_width=768)
        app.display_changed(lease=lease)
        self.bus.devices = [device('')]
        await c.refresh()
        session = await c.connect(c.devices[0], start=True)
        self.assertEqual(c.measurements.options.max_width, 768)
        c.set_profile(session, lease=lease, max_width=1280, window_size=32)
        await c.set_pixel_pitch(session, 2.4)
        c.set_unit(session, 'mm', lease=lease)
        app.display_changed(lease=lease)
        self.assertEqual(c.measurements.options.max_width, 1280)
        await app.shutdown()
        settings = DisplayPreferences.read(app.display_path)
        self.assertEqual(settings.profiles, {'default': AnalysisProfile(adaptive=False, max_width=768)})
        self.assertFalse(settings.units)
        demo = await self.start(demo=True)
        c = demo.cameras
        self.assertTrue(c.measurements.options.adaptive)
        lease = c.control.enter('demo')
        c.set_profile(None, lease=lease, average=True, window_size=55)
        c.set_profile(None, lease=lease, average=False)
        demo.display_changed(lease=lease)
        await demo.shutdown()
        self.bus.devices = [device('B')]
        real = await self.start(camera=0)
        self.assertEqual(real.cameras.active.image.profile, settings.profiles['default'])
        await real.shutdown()
        demo = await self.start(demo=True)
        self.assertFalse(demo.cameras.measurements.options.average)
        self.assertEqual(demo.cameras.measurements.options.window_size, 55)

    async def test_verified_mac_choices_follow_new_serial_and_legacy_file_is_untouched(self):
        original = device('', mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [replace(original, serial='A', model='MV-CS200-10UM')]
        profile = AnalysisProfile(adaptive=False, average=True, window_size=25)
        path = self.folder / 'display.json'
        DisplayPreferences(profiles={original.mac_id: profile}, units={original.mac_id: 'mm'}).write(path)
        legacy = self.folder / 'camera_config.cfg'
        legacy.write_bytes(b'previous SDK file')
        app = await self.start(camera=0)
        camera = app.cameras.active
        self.assertEqual(camera.image.display_unit, 'mm')
        self.assertEqual(camera.image.profile, profile)
        await app.shutdown()
        settings = DisplayPreferences.read(path)
        self.assertEqual(settings.profiles, {camera.identity: profile})
        self.assertEqual(settings.units, {camera.identity: 'mm'})
        self.assertEqual(legacy.read_bytes(), b'previous SDK file')

    async def test_display_write_keeps_latest_choice_through_takeover_and_quit(self):
        app = await self.start(demo=True)
        first = app.cameras.control.enter('first')
        gate = Gate()
        write = DisplayPreferences.write

        def slow_write(markers, path):
            gate.wait()
            write(markers, path)

        with patch.object(DisplayPreferences, 'write', slow_write):
            app.set_markers(BeamMarkers(axes=False), lease=first)
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
                owner = app.cameras.control.take_over('second')
                app.set_markers(BeamMarkers(axes=False, centroid=False), lease=owner)
                app.set_markers(BeamMarkers(), lease=owner)
                with self.assertRaises(ControlLost):
                    app.set_markers(BeamMarkers(ellipse=False), lease=first)
                self.assertEqual(app.cameras.display.markers, BeamMarkers())
                closing = asyncio.create_task(app.shutdown(lease=owner))
                await asyncio.wait({closing}, timeout=.05)
                self.assertFalse(closing.done())
            finally:
                gate.release.set()
            self.assertTrue(await closing)
        self.assertTrue(app.display_path.exists())
        self.assertEqual(BeamMarkers.read(app.display_path), BeamMarkers())

    async def test_failed_display_write_warns_keeps_live_choice_and_retries_on_exit(self):
        app = await self.start(demo=True)
        selection = BeamMarkers(centroid=False)
        with patch.object(DisplayPreferences, 'write', side_effect=PermissionError('busy')):
            app.set_markers(selection, lease=app.cameras.control.enter('test'))
            await app._display_write
        self.assertEqual(app.cameras.display.markers, selection)
        self.assertEqual(app.cameras.notifications[-1][1], 'warning')
        await app.shutdown()
        self.assertEqual(BeamMarkers.read(app.display_path), selection)

    async def test_failed_sdk_is_never_scanned_opened_or_finalized(self):
        self.choice.write(self.path)
        with patch.object(self.driver, 'init_sdk', side_effect=RuntimeError('driver unavailable')):
            app = await self.start()
            await app.cameras.refresh()
            self.assertFalse(app.cameras.devices)
            self.assertIsNone(app.cameras.active)
            self.assertIn('driver unavailable', app.cameras.scan_errors['fake'])
            self.assertTrue(await app.shutdown())
        self.assertEqual(self.bus.scans, 0)
        self.assertFalse(self.bus.events)
        self.assertEqual(StartupPreferences.read(self.path), self.choice)

    async def test_failed_sdk_does_not_prevent_using_another_backend(self):
        failed = Mock()
        failed.init_sdk.side_effect = RuntimeError('driver unavailable')
        failed.enumerate_devices_without_opening.return_value = []
        with patch.dict(_camera_base._BACKEND_REGISTRY, {'broken': failed}):
            app = await self.start(camera=0)
            self.assertEqual(app.cameras.active.device.serial, 'A')
            await app.cameras.refresh()
            self.assertTrue(await app.shutdown())
        failed.enumerate_devices_without_opening.assert_not_called()
        failed.finalize_sdk.assert_not_called()
        self.assertEqual(self.bus.events.count(('', 'finalize')), 1)

    async def test_shutdown_during_initialization_finalizes_the_driver(self):
        app = ProfilerApplication(runtime_dir=self.folder)
        self.addAsyncCleanup(app.shutdown)
        gate = Gate()
        with patch.object(self.driver, 'init_sdk', side_effect=gate.wait):
            starting = asyncio.create_task(app.startup())
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
                stopping = asyncio.create_task(app.shutdown())
                await asyncio.wait({stopping}, timeout=.1)
                self.assertFalse(stopping.done())
            finally:
                gate.release.set()
            await starting
            self.assertTrue(await stopping)
        self.assertFalse(app.drivers)
        self.assertEqual(self.bus.events, [('', 'finalize')])

    async def test_explicit_camera_wins_and_shutdown_preserves_active_target(self):
        replace(self.choice, restore_last_camera=False).write(self.path)
        app = await self.start(camera=0)
        self.assertEqual(app.cameras.active.device.serial, 'A')
        self.assertEqual(app.cameras.active.config.status.exposure_us, 10000)
        self.assertTrue(await app.shutdown())
        self.assertTrue(await app.shutdown())
        self.assertEqual(self.bus.events.count(('A', 'close')), 1)
        self.assertEqual(self.bus.events.count(('', 'finalize')), 1)
        prefs = StartupPreferences.read(self.path)
        self.assertFalse(prefs.restore_last_camera)
        self.assertTrue(prefs.last_camera.active)
        self.assertEqual(prefs.last_camera.identity, 'fake:serial:A')
        app = await self.start()
        self.assertEqual(app.cameras.held_count, 0)

    async def test_damaged_device_record_cannot_reenable_disabled_startup_restore(self):
        self.path.write_text('{"restore_last_camera":false,"last_camera":42}', encoding='utf-8')
        app = await self.start()
        self.assertFalse(app.cameras.sessions)
        self.assertFalse(app.cameras.preferences.restore_last_camera)
        await app.cameras.connect(app.cameras.devices[0], start=True)
        self.assertTrue(await app.shutdown())
        self.assertFalse(StartupPreferences.read(self.path).restore_last_camera)
        next_run = await self.start()
        self.assertFalse(next_run.cameras.sessions)
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)

    async def test_windows_utf8_bom_preserves_disabled_preference_after_manual_open(self):
        disabled = replace(self.choice, restore_last_camera=False)
        disabled.write(self.path)
        self.path.write_bytes(b'\xef\xbb\xbf' + self.path.read_bytes())
        app = await self.start()
        self.assertFalse(app.cameras.preferences.restore_last_camera)
        await app.cameras.connect(app.cameras.devices[0], start=True)
        await app.shutdown()
        second = await self.start()
        self.assertFalse(second.cameras.sessions)
        self.assertFalse(second.cameras.preferences.restore_last_camera)

    async def test_invalid_nesting_in_preferences_does_not_break_startup(self):
        self.path.write_text('[' * 3000 + ']' * 3000, encoding='utf-8')
        app = await self.start()
        self.assertFalse(app.cameras.sessions)
        self.assertEqual(len(app.cameras.devices), 2)
        self.assertTrue(app.cameras.measurements.analysis.is_alive)

    async def test_duplicate_top_level_camera_records_preserve_an_explicit_opt_out(self):
        self.path.write_text('{"restore_last_camera":false,"last_camera":null,'
                             '"last_camera":{"backend":"fake","identity":"fake:serial:A","active":true}}',
                             encoding='utf-8')
        app = await self.start()
        self.assertFalse(app.cameras.sessions)
        self.assertFalse(app.cameras.preferences.restore_last_camera)
        await app.cameras.connect(app.cameras.devices[0], start=True)
        await app.shutdown()
        self.assertFalse(StartupPreferences.read(self.path).restore_last_camera)

    async def test_sdk_finalization_error_identifies_the_backend_after_release(self):
        app = await self.start(camera=0)
        self.driver.finalize_sdk = Mock(side_effect=OSError('driver cleanup failed'))
        with self.assertLogs('beam_profiler', 'WARNING') as messages:
            self.assertTrue(await app.shutdown())
        self.assertFalse(self.bus.opened)
        self.assertTrue(any('fake' in message and 'driver cleanup failed' in message
                            for message in messages.output))
        self.driver.finalize_sdk.assert_called_once()

    async def test_conflicting_device_fields_never_choose_a_camera_by_file_order(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                text = ('{"restore_last_camera":' + str(enabled).lower() + ','
                        '"last_camera":{"backend":"fake","identity":"fake:serial:A",'
                        '"identity":"fake:serial:B","active":true}}')
                self.path.write_text(text, encoding='utf-8')
                app = await self.start()
                self.assertFalse(app.cameras.sessions)
                if not enabled:
                    self.assertFalse(app.cameras.preferences.restore_last_camera)
                await app.shutdown()
                self.assertEqual(self.path.read_text(encoding='utf-8'), text)
        self.assertEqual(self.bus.peak_handles, 0)

    async def test_invalid_explicit_camera_stays_idle_without_falling_back(self):
        self.choice.write(self.path)
        for index in (5, -1):
            app = await self.start(camera=index)
            self.assertIn('not found', app.cameras.startup_error)
            self.assertEqual(app.cameras.held_count, 0)
            await app.shutdown()
        self.assertEqual(self.bus.peak_handles, 0)
        self.assertEqual(StartupPreferences.read(self.path), self.choice)

    async def test_damaged_incomplete_or_invalid_records_are_idle(self):
        for data in ('', '{', '[]', '{"restore_last_camera":1}', '{"restore_last_camera":true,'
                     '"last_camera":{"backend":"fake","identity":"fake:index:1","active":true}}',
                     '{"restore_last_camera":true,"last_camera":42}'):
            with self.subTest(data=data):
                self.path.write_text(data)
                app = await self.start()
                self.assertFalse(app.cameras.sessions)
                self.assertTrue(app.cameras.notifications)
                await app.shutdown()
                self.assertEqual(self.path.read_text(), data)
        self.assertEqual(self.bus.peak_handles, 0)

    async def test_automatic_restore_never_uses_missing_duplicated_or_cached_identity(self):
        self.choice.write(self.path)
        for devices in ([], [device('A')], [device('')], [device('B'), device('B', 1)],
                        [replace(device('B'), identity_hint=True)]):
            self.bus.devices = devices
            app = await self.start()
            self.assertTrue(app.cameras.startup_error)
            self.assertFalse(app.cameras.sessions)
            await app.shutdown()
        self.assertEqual(self.bus.peak_handles, 0)

    async def test_saved_mac_matches_the_address_even_when_a_serial_appears(self):
        saved = device('', mac='A0-B1-C2-D3-E4-F5')
        current = device('B', 1, mac='a0:b1:c2:d3:e4:f5')
        StartupPreferences().opened(saved, True).write(self.path)
        self.bus.devices = [device('A'), current]
        app = await self.start()
        self.assertIsNotNone(app.cameras.active)
        self.assertEqual(app.cameras.active.identity, current.stable_id)
        self.assertNotIn(('A', 'open'), self.bus.events)
        await app.cameras.stop(app.cameras.active)
        self.assertFalse(StartupPreferences.read(self.path).last_camera.active)

    async def test_a_new_serial_does_not_hide_an_ambiguous_saved_mac(self):
        saved = device('', mac='A0-B1-C2-D3-E4-F5')
        StartupPreferences().opened(saved, True).write(self.path)
        self.bus.devices = [saved, device('B', 1, mac='a0:b1:c2:d3:e4:f5')]
        app = await self.start()
        self.assertIn('ambiguous', app.cameras.startup_error.lower())
        self.assertEqual(self.bus.peak_handles, 0)

    async def test_saved_mac_must_still_match_the_open_handle(self):
        saved = device('', mac='A0-B1-C2-D3-E4-F5')
        choice = StartupPreferences().opened(saved, True)
        choice.write(self.path)
        self.bus.devices = [device('B', mac=saved.mac)]
        open_device = self.driver.open

        def changed(manager, *args, **kwargs):
            self.bus.devices = [device('B', mac='A0-B1-C2-D3-E4-F6')]
            open_device(manager, *args, **kwargs)

        with patch.object(self.driver, 'open', changed):
            app = await self.start()
        self.assertIn('identity', app.cameras.startup_error.lower())
        self.assertEqual(app.cameras.held_count, 0)
        self.assertNotIn(('B', 'start'), self.bus.events)
        self.assertEqual(StartupPreferences.read(self.path), choice)

    async def test_failed_open_readback_or_start_is_cleaned_up_and_not_replaced(self):
        self.choice.write(self.path)
        for action in ('open', 'read', 'start'):
            self.bus.failures = {('B', action)}
            app = await self.start()
            self.assertIn(action, app.cameras.startup_error)
            self.assertFalse(self.bus.opened)
            self.assertFalse(app.cameras.sessions)
            await app.shutdown()
        self.assertNotIn(('A', 'open'), self.bus.events)
        self.assertEqual(StartupPreferences.read(self.path), self.choice)

    async def test_close_failure_retains_ownership_and_blocks_sdk_cleanup_until_retry(self):
        self.bus.failures = {('A', 'start'), ('A', 'close')}
        app = await self.start(camera=0)
        self.assertEqual(app.cameras.held_count, 1)
        self.assertIn('retained', app.cameras.startup_error)
        self.assertFalse(await app.shutdown())
        self.assertNotIn(('', 'finalize'), self.bus.events)
        self.bus.failures.clear()
        self.assertTrue(await app.shutdown())
        self.assertFalse(self.bus.opened)

    async def test_restore_standby_and_active_after_reorder(self):
        self.bus.devices = [device('B'), device('A', 1)]
        for active in (False, True):
            StartupPreferences().opened(self.bus.devices[0], active).write(self.path)
            app = await self.start()
            self.assertEqual(app.cameras.held_count, 1)
            self.assertEqual(len(self.bus.streaming), int(active))
            self.assertEqual(self.bus.events.count(('B', 'start')), int(active))
            self.assertEqual(self.bus.events.count(('A', 'open')), 0)
            self.assertEqual(app.cameras.active is not None, active)
            await app.shutdown()
            self.assertEqual(StartupPreferences.read(self.path).last_camera.active, active)

    async def test_manual_disconnect_and_disconnect_all_clear_target(self):
        for all_devices in (False, True):
            app = await self.start(camera=1)
            if all_devices:
                await app.cameras.disconnect_all()
            else:
                await app.cameras.disconnect(app.cameras.active)
            self.assertIsNone(StartupPreferences.read(self.path).last_camera)
            await app.shutdown()
            app = await self.start()
            self.assertFalse(app.cameras.sessions)
            await app.shutdown()

    async def test_monitor_recovers_before_first_page_and_ignores_standby(self):
        app = await self.start(camera=0)
        source = app.cameras.active
        previous = source.manager
        previous.worker_alive = False
        self.bus.devices = [device('B'), device('A', 1)]
        async with asyncio.timeout(5):
            while source.manager is previous or app.cameras.active is None:
                await asyncio.sleep(.025)
        self.assertFalse(previous.is_open)
        self.assertEqual(source.device.index, 1)
        self.assertEqual(self.bus.peak_handles, 1)
        self.assertEqual(self.bus.events.count(('A', 'open')), 2)
        await app.shutdown()
        self.choice.opened(self.bus.devices[1], False).write(self.path)
        app = await self.start()
        for _ in range(3):
            app.cameras.recovery.check()
        self.assertFalse(app.cameras.recovery.tasks)
        self.assertIsNone(app.cameras.measurements.analysis_job())

    async def test_disconnect_invalidates_a_blocked_recovery_open(self):
        app = await self.start(camera=0)
        source = app.cameras.active
        source.manager.worker_alive = False
        gate = self.bus.gates['A', 'open'] = Gate()
        app.cameras.recovery.check()
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            disconnect = asyncio.create_task(app.cameras.disconnect(source))
            await asyncio.sleep(0)
        finally:
            gate.release.set()
        await disconnect
        await app.cameras.recovery.finish()
        self.assertFalse(self.bus.opened)
        self.assertFalse(app.cameras.sessions)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        self.assertEqual(self.bus.events.count(('A', 'close')), 2)

    async def test_disconnect_during_retry_wait_does_not_open_again(self):
        app = await self.start(camera=0)
        source = app.cameras.active
        source.manager.worker_alive = False
        self.bus.devices = []
        app.cameras.recovery.check()
        async with asyncio.timeout(2):
            while self.bus.scans < 2:
                await asyncio.sleep(.005)
        await app.cameras.disconnect_all()
        self.bus.devices = [device('A')]
        async with asyncio.timeout(1):
            await app.cameras.recovery.finish()
        self.assertEqual(self.bus.events.count(('A', 'open')), 1)
        self.assertFalse(self.bus.opened)


    async def test_transient_windows_replace_denial_cannot_resurrect_disconnected_camera(self):
        app = await self.start(camera=1)
        replace_file = Path.replace
        calls = []

        def deny_once(source, target):
            calls.append(target)
            if len(calls) == 1:
                raise PermissionError('sharing violation')
            return replace_file(source, target)

        with patch.object(Path, 'replace', deny_once):
            await app.cameras.disconnect_all()
        self.assertEqual(calls, [self.path, self.path])
        self.assertIsNone(StartupPreferences.read(self.path).last_camera)
        self.assertFalse(list(self.folder.glob('*.tmp')))

    async def test_persistent_save_failure_warns_and_is_retried_before_shutdown(self):
        app = await self.start(camera=1)
        with patch.object(StartupPreferences, 'write', side_effect=PermissionError('busy')):
            await app.cameras.stop(app.cameras.active)
        self.assertEqual(app.cameras.notifications[-1][1], 'warning')
        await app.shutdown()
        self.assertFalse(StartupPreferences.read(self.path).last_camera.active)
