"""NiceGUI integration fixture. No real sockets, SDK calls or automatic worker ticks."""

import inspect
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nicegui import Client, context, ui
from nicegui.page import page

from beam_profiler.application import ProfilerApplication
from beam_profiler.web_ui import BrowserPage, ProfilerSite
from tests.fake_camera import FakeBus


class WebTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus = FakeBus('A', 'B')
        self.driver = self.bus.install(self)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.application = ProfilerApplication(runtime_dir=folder)
        self.cameras = self.application.cameras
        self.stream = self.cameras.measurements
        self.controls = self.cameras.controls
        self.site = ProfilerSite(self.application)
        self.addAsyncCleanup(self.cleanup_cameras)
        await self.cameras.refresh()
        self.a, self.b = self.cameras.devices
        # NiceGUI catches exceptions in synchronous model-value events.
        errors = self.enterContext(patch('nicegui.core.app.handle_exception'))
        self.addCleanup(errors.assert_not_called)
        self.buttons = {}
        button = ui.button

        def capture(text='', **kwargs):
            name = text or kwargs.get('icon')
            self.buttons.setdefault(context.client.id, {})[name] = kwargs.get('on_click')
            return button(text, **kwargs)

        self.enterContext(patch.object(ui, 'button', capture))

    async def cleanup_cameras(self):
        self.bus.failures.clear()
        for gate in self.bus.gates.values():
            gate.release.set()
        self.assertTrue(await self.application.shutdown())
        self.assertFalse(self.bus.opened)

    def build_page(self):
        client = Client(page('/web-test'), request=None)
        self.addCleanup(client.delete)
        with client:
            browser = BrowserPage(self.site, client)
            browser.enter()
        return browser

    def button(self, browser, name):
        return self.buttons[browser.client.id][name]

    async def click(self, browser, name):
        with browser.client:
            if name == 'Set Ref':
                # The real browser sends the ID of the last decoded frame.
                live = browser.view.live
                frame = live.image.props.get('frame') or {}
                listener, = (e for e in live.reference._event_listeners.values() if e.type == 'click')
                return listener.handler(SimpleNamespace(args=frame.get('reference')))
            result = self.button(browser, name)()
            if inspect.isawaitable(result):
                await result

    @staticmethod
    async def blur(field, value):
        field.value = value
        for event in list(field._event_listeners.values()):
            if event.type == 'blur':
                result = event.handler()
                if inspect.isawaitable(result):
                    await result

    @staticmethod
    async def tick(browser):
        with browser.client:
            await browser.view.update_loop()

    def publish(self, value=11):
        self.cameras.active.manager.publish(value)
        self.assertTrue(self.stream.analysis.process_next())
        return self.stream.latest_analysis()
