"""The toolbar and the takeover prompt issue explicit, leased requests."""

import asyncio
from dataclasses import replace
from unittest.mock import patch

from nicegui import ui
from nicegui.elements.button import Button

from beam_profiler.application_state import Reference
from beam_profiler.auto_exposure import AutoExposureResult, AutoExposureStatus
from beam_profiler.profiler_view import device_label
from tests.fake_camera import Gate, device
from tests.web_fixture import WebTest


class TestCameraSelection(WebTest):
    async def test_status_keeps_sampling_and_flip_visible_until_native_mode_returns(self):
        session = await self.cameras.connect(self.a, start=True)
        session.image.set_pitch(2.4)
        session.image.set_unit('um')
        browser = self.build_page()
        status = session.manager.get_status
        for change, expected in ((dict(binning=(2, 2), reverse=(True, False)), 'Binning 2×2'),
                                 (dict(decimation=(4, 1)), 'Decimation 4×1'), ({}, '')):
            with self.subTest(change=change):
                session.manager.get_status = lambda: replace(status(), **change)
                await self.controls.set_exposure(session, 7000)
                self.publish()
                await self.tick(browser)
                message = browser.view.live.status.text
                self.assertIn(expected, message)
                self.assertEqual('4.8 µm/px' in message, 'binning' in change)
                self.assertEqual('px only' in message, 'decimation' in change)
                self.assertEqual('Reverse X' in message, 'reverse' in change)

    def test_mac_only_device_does_not_display_a_placeholder_serial(self):
        d = device('N/A', mac='A0-B1-C2-D3-E4-F5')
        self.assertEqual(device_label(d, 2), '#2 [fake] Test · a0:b1:c2:d3:e4:f5')

    async def test_refresh_preserves_only_a_unique_match_for_the_selected_identity(self):
        known = device('A', name='PVC-0')
        mac = device('', 1, mac='A0-B1-C2-D3-E4-F5')
        self.bus.devices = [known, mac]
        await self.cameras.refresh()
        browser = self.build_page()
        bar = browser.view.bar
        bar.available.value = 0
        self.bus.devices = [replace(known, serial='B'), mac]
        await self.click(browser, 'refresh')
        self.assertIsNone(bar.available.value)
        self.assertFalse(bar.connect.enabled)
        bar.available.value = 1
        self.bus.devices = [replace(mac, index=0, serial='C'), replace(known, index=1)]
        await self.click(browser, 'refresh')
        self.assertEqual(bar.available.value, 0)
        self.assertTrue(bar.connect.enabled)
        self.bus.devices = [replace(mac, index=0, serial='C'), replace(mac, serial='C')]
        await self.click(browser, 'refresh')
        self.assertIsNone(bar.available.value)
        self.assertFalse(bar.connect.enabled)
        self.assertFalse(self.bus.events)

    async def test_idle_buttons_use_the_selected_device_and_keep_standby_open(self):
        browser = self.build_page()
        view = browser.view
        bar = view.bar
        self.assertIsNone(bar.available.value)
        self.assertFalse(any(widget.enabled for widget in (
            bar.start, bar.stop, bar.connect, bar.retry, bar.disconnect, bar.release,
            view.live.exposure, view.live.capture, view.live.auto, *view.settings.hardware)))
        bar.available.value = 1
        await self.tick(browser)
        self.assertTrue(bar.connect.enabled)
        self.assertFalse(self.bus.events)
        await self.click(browser, 'Connect')
        self.assertEqual(view.selected.identity, self.b.stable_id)
        self.assertEqual(bar.connected.label, 'Connected (1)')
        self.assertFalse(bar.connect.enabled)
        self.assertEqual(self.bus.streaming, {view.selected.manager})
        self.assertFalse(bar.start.enabled)
        self.assertTrue(bar.stop.enabled)
        self.assertTrue(view.live.exposure.enabled)
        self.assertTrue(view.live.auto.enabled)
        self.assertIs(self.cameras.active, view.selected)
        self.assertIsNone(self.stream.latest_analysis())
        self.publish()
        await self.tick(browser)
        self.assertTrue(view.live.image.visible)
        view.state.started -= 1
        self.publish()
        await self.tick(browser)
        self.assertIn('fps', view.live.fps.text)
        await self.click(browser, 'Stop')
        await self.tick(browser)
        self.assertFalse(view.live.image.visible)
        self.assertFalse(view.live.image.source)
        self.assertEqual(view.live.fps.text, 'Cam: --')
        self.assertEqual(view.live.plot_fps.text, 'Plot: --')
        self.assertIn('No live measurements', view.live.status.text)
        self.assertEqual(bar.status.text, 'Standby')
        self.assertEqual(self.cameras.held_count, 1)
        await self.click(browser, 'Disconnect')
        self.assertEqual(self.cameras.held_count, 0)
        self.assertTrue(bar.connect.enabled)
        self.assertEqual(bar.status.text, 'Idle')

    async def test_connected_selection_changes_the_command_target_only(self):
        first = await self.cameras.connect(self.a, start=True)
        browser = self.build_page()
        view = browser.view
        view.bar.available.value = 1
        await self.click(browser, 'Connect')
        second = view.selected
        self.assertIs(view.bound, second)
        self.assertEqual(first.phase, 'Standby')
        self.assertEqual(self.bus.streaming, {second.manager})
        self.assertLess(self.bus.events.index(('B', 'read')), self.bus.events.index(('A', 'stop')))
        self.assertLess(self.bus.events.index(('A', 'stop')), self.bus.events.index(('B', 'start')))
        self.assertTrue(self.cameras.preferences.last_camera.active)
        self.assertEqual(self.cameras.preferences.last_camera.identity, second.identity)
        self.assertIsNot(first, second)
        view.bar.connected.value = first.number
        await self.tick(browser)
        self.assertTrue(view.bar.start.enabled)
        self.assertFalse(view.bar.stop.enabled)
        await self.blur(view.live.exposure, 7000)
        self.assertEqual(first.manager.exposure, 5000)
        self.assertEqual(second.manager.exposure, 7000)
        await self.click(browser, 'Start')
        self.assertIs(view.bound, first)
        self.assertEqual(view.live.exposure.value, 5000)
        self.assertEqual(second.phase, 'Standby')
        self.assertEqual(len(self.bus.opened), 2)
        await self.click(browser, 'Disconnect All')
        self.assertIsNone(view.bound)
        self.assertEqual(self.bus.peak_streams, 1)

    async def test_connect_failure_preserves_live_source_and_failed_stop_blocks_switch(self):
        first = await self.cameras.connect(self.a, start=True)
        browser = self.build_page()
        browser.view.bar.available.value = 1
        self.bus.failures.add(('B', 'read'))
        await self.click(browser, 'Connect')
        self.assertIs(self.cameras.active, first)
        self.assertEqual(self.bus.streaming, {first.manager})
        self.assertEqual(self.cameras.held_count, 1)
        self.bus.failures = {('A', 'stop')}
        await self.click(browser, 'Connect')
        self.assertEqual(first.phase, 'Stop failed')
        self.assertEqual(self.cameras.held_count, 2)
        self.assertNotIn(('B', 'start'), self.bus.events)
        self.assertFalse(self.cameras.preferences.last_camera.active)

    async def test_failed_auto_start_keeps_target_selected_for_retry_without_another_open(self):
        a = await self.cameras.connect(self.a, start=True)
        browser = self.build_page()
        browser.view.bar.available.value = 1
        self.bus.failures.add(('B', 'start'))
        await self.click(browser, 'Connect')
        b = browser.view.selected
        self.assertEqual(b.identity, self.b.stable_id)
        self.assertEqual((a.phase, b.phase), ('Standby', 'Standby'))
        self.assertTrue(browser.view.bar.start.enabled)
        self.assertFalse(self.bus.streaming)
        self.assertFalse(self.cameras.preferences.last_camera.active)
        self.assertIn('Retry Start', self.cameras.notifications[-1][0])
        self.bus.failures.clear()
        await self.click(browser, 'Start')
        self.assertIs(self.cameras.active, b)
        self.assertEqual(self.bus.events.count(('B', 'open')), 1)
        self.assertTrue(self.cameras.preferences.last_camera.active)

    async def test_refresh_preserves_unique_selection_and_drops_missing_one(self):
        browser = self.build_page()
        selector = browser.view.bar.available
        selector.value = 1
        self.bus.devices = [device('B'), device('A', 1)]
        await self.click(browser, 'refresh')
        self.assertEqual(selector.value, 0)
        self.bus.devices = [device('A')]
        await self.click(browser, 'refresh')
        self.assertIsNone(selector.value)
        self.assertEqual(self.bus.scans, 3)
        self.assertFalse(self.bus.events)

    async def test_incomplete_readback_closes_manager_before_adoption(self):
        browser = self.build_page()
        browser.view.bar.available.value = 1
        get_status = self.driver.get_status

        def missing_width(manager):
            return replace(get_status(manager), width=0)

        with patch.object(self.driver, 'get_status', missing_width):
            await self.click(browser, 'Connect')
        self.assertFalse(self.bus.opened)
        self.assertFalse(self.cameras.sessions)
        self.assertEqual(self.cameras.notifications[-1][1], 'negative')
        self.assertIn('readback is incomplete', self.cameras.notifications[-1][0])
        self.assertEqual(self.bus.events[-1], ('B', 'close'))

    async def test_unreleased_handle_is_visible_and_retryable(self):
        browser = self.build_page()
        view = browser.view
        view.bar.available.value = 0
        await self.click(browser, 'Connect')
        self.bus.failures.add(('A', 'close'))
        await self.click(browser, 'Disconnect All')
        await self.tick(browser)
        self.assertEqual(view.bar.connected.label, 'Connected (1)')
        self.assertIn('Release failed', view.live.status.text)
        self.assertFalse(view.bar.connect.enabled)
        self.assertTrue(view.bar.release.enabled)
        self.bus.failures.clear()
        await self.click(browser, 'Disconnect All')
        self.assertEqual(view.bar.connected.label, 'Connected (0)')

    async def test_unverified_open_failure_disables_connect_until_handle_released(self):
        browser = self.build_page()
        bar = browser.view.bar
        bar.available.value = 0
        self.bus.devices = [device('B'), device('A', 1)]
        self.bus.failures.add(('B', 'close'))
        await self.click(browser, 'Connect')
        await self.click(browser, 'refresh')
        bar.available.value = 0
        await self.tick(browser)
        self.assertEqual(bar.connected.label, 'Connected (1)')
        self.assertIn('Unverified', bar.connected.options[bar.connected.value])
        self.assertIn('Requested A', browser.view.live.status.text)
        self.assertIn('identity unconfirmed', browser.view.live.status.text)
        self.assertFalse(bar.connect.enabled)
        self.bus.failures.clear()
        await self.click(browser, 'Disconnect')
        self.assertTrue(bar.connect.enabled)
        self.assertEqual(bar.connected.label, 'Connected (0)')

    async def test_only_owner_has_live_timers_and_old_buttons_cannot_be_replayed(self):
        camera = await self.cameras.connect(self.a, start=True)
        first = self.build_page()
        stale_quit = self.button(first, 'Quit')
        stale_stop = self.button(first, 'Stop')
        second = self.build_page()

        def is_prompt(browser):
            elements = list(browser.client.elements.values())
            self.assertIsNone(browser.view)
            self.assertEqual([e.text for e in elements if isinstance(e, Button)], ['Take over'])
            self.assertFalse(any(isinstance(e, ui.timer) for e in elements))

        is_prompt(second)
        await self.click(second, 'Take over')
        is_prompt(first)
        self.assertIsNone(stale_quit())
        self.assertIsNone(stale_stop())
        await self.click(first, 'Take over')
        is_prompt(second)
        self.assertIsNone(stale_stop())
        second.leave()
        self.assertTrue(first.view.authorized)
        self.assertIs(self.cameras.active, camera)
        self.assertFalse(self.application.closed)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_reconnect_and_late_close_do_not_change_acquisition(self):
        await self.cameras.connect(self.a, start=True)
        published = self.publish()
        first = self.build_page()
        first.leave()
        self.assertIsNone(self.site.main)
        first.enter()
        self.assertTrue(first.view.authorized)
        first.leave()
        second = self.build_page()
        first.leave()
        self.assertIs(self.site.main, second)
        self.assertTrue(second.view.authorized)
        self.assertIs(self.stream.latest_analysis(), published)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_overlap_of_socket_disconnect_and_new_handshake_keeps_owner(self):
        browser = self.build_page()
        first_view = browser.view
        browser.enter()
        browser.leave()
        self.assertIs(browser.view, first_view)
        self.assertTrue(first_view.authorized)
        self.assertIsNone(self.build_page().view)
        browser.leave()
        self.assertIsNone(self.site.main)
        self.assertFalse(first_view.authorized)

    async def test_clear_during_manual_reconnect_keeps_live_edits(self):
        s = await self.cameras.connect(self.a, start=True)
        s.image.reference = Reference(1, 2)
        first = self.build_page()
        gate = self.bus.gates['A', 'open'] = Gate()
        reconnect = asyncio.create_task(self.click(first, 'sync'))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            first.view.sync()
            await self.click(first, 'Clear')
        finally:
            gate.release.set()
            await reconnect
        self.assertIsNone(s.image.reference)
        self.assertIs(self.cameras.active, s)

    async def test_takeover_during_sdk_call_completes_readback_and_notifies_owner_once(self):
        s = await self.cameras.connect(self.a, start=True)
        first, second = self.build_page(), self.build_page()
        gate = self.bus.gates['A', 'exposure'] = Gate()
        pending = asyncio.create_task(self.blur(first.view.live.exposure, 8000))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            await self.click(second, 'Take over')
        finally:
            gate.release.set()
            await pending
        self.cameras.notify('One operation result')
        with patch.object(ui, 'notify') as notify:
            await self.tick(second)
            await self.tick(second)
        notify.assert_called_once_with('One operation result', type='info')
        self.assertEqual(second.view.live.exposure.value, 8000)
        self.assertEqual(s.manager.exposure, 8000)
        self.assertIs(self.cameras.active, s)

    async def test_auto_exposure_completes_after_original_page_leaves(self):
        s = await self.cameras.connect(self.a, start=True)
        first, second = self.build_page(), self.build_page()
        gate = self.bus.gates['A', 'exposure'] = Gate()

        def auto_expose(*, cancel):
            s.manager.set_exposure(6200)
            self.assertFalse(cancel.is_set())
            return AutoExposureResult(AutoExposureStatus.CONVERGED, 6200, 204, 255, 3)

        s.manager.auto_exposure = auto_expose
        pending = asyncio.create_task(self.click(first, 'Auto Exp'))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
            await self.click(second, 'Take over')
            first.leave()
        finally:
            gate.release.set()
            await pending
        with patch.object(ui, 'notify') as notify:
            await self.tick(second)
            await self.tick(second)
        notify.assert_called_once_with('Auto exposure: 6200 us, peak 80.0%', type='positive')
        self.assertEqual(second.view.live.exposure.value, 6200)
        self.assertIs(self.cameras.active, s)
        self.assertEqual(self.bus.events.count(('A', 'start')), 2)
