import unittest
from unittest.mock import patch

import numpy as np
from nicegui import ui
from nicegui.client import Client
from nicegui.page import page

from beam_profiler._camera_base import BaseCamera, CameraStatus
from beam_profiler.camera_session import get_camera_session
from beam_profiler.measurement_statistics import (
    MAX_AVERAGE_WINDOW_SIZE, MIN_AVERAGE_WINDOW_SIZE,
)
from live_profiler_web import build_app


class TestMetricControls(unittest.TestCase):
    def setUp(self):
        self.state = {'demo': False, 'mgr': None, 'camera_index': -1}
        self.session = get_camera_session(self.state)
        self.addCleanup(self.session.analysis.stop)
        # NiceGUI handles callback exceptions internally.
        errors = patch('nicegui.core.app.handle_exception')
        self.addCleanup(errors.stop)
        self.addCleanup(errors.start().assert_not_called)

    def build_page(self):
        client = Client(page('/metric-test'), request=None)
        self.addCleanup(client.delete)
        with client:
            build_app(shared=self.state)
        return client

    @staticmethod
    def metric(client):
        return next(e for e in client.elements.values()
                    if isinstance(e, ui.select) and e.value in ('D4σ', 'FWHM', '1/e²'))

    @staticmethod
    def checkbox(client, text):
        return next(e for e in client.elements.values()
                    if isinstance(e, ui.checkbox) and e.text == text)

    @staticmethod
    def refresh_controls(client):
        timer = next(e for e in client.elements.values()
                     if isinstance(e, ui.timer) and e.callback.__name__ == 'update_loop')
        with client:
            timer.callback()

    @staticmethod
    def blur(control):
        for listener in control._event_listeners.values():
            if listener.type == 'blur':
                listener.handler()

    def test_settings_button_only_toggles_its_own_page(self):
        first, second = self.build_page(), self.build_page()
        button = next(e for e in first.elements.values()
                      if isinstance(e, ui.button) and e.icon == 'settings')
        click = next(event for event in button._event_listeners.values()
                     if event.type == 'click')
        click.handler(None)
        self.assertTrue(next(e for e in first.elements.values() if isinstance(e, ui.card)).visible)
        self.assertFalse(next(e for e in second.elements.values() if isinstance(e, ui.card)).visible)


if __name__ == '__main__':
    unittest.main()
