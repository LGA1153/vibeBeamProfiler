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

    def test_refresh_preserves_gaussian_and_disabled_options(self):
        first = self.build_page()
        self.checkbox(first, 'Gauss').value = True
        self.metric(first).value = '1/e²'
        self.checkbox(first, 'FWHM').value = False
        generation = self.session.measurement_generation
        refreshed = self.build_page()
        self.assertEqual(self.metric(refreshed).options, ['D4σ', '1/e²'])
        self.assertEqual(self.metric(refreshed).value, '1/e²')
        self.assertEqual(self.session.measurement_generation, generation)

    def test_stale_page_cannot_select_disabled_metric(self):
        first, second = self.build_page(), self.build_page()
        self.checkbox(first, 'FWHM').value = False
        # A selection arrives before the second page's next refresh.
        self.metric(second).value = 'FWHM'
        self.assertEqual(self.metric(second).options, ['D4σ'])
        self.assertEqual(self.metric(second).value, 'D4σ')
        self.assertFalse(self.checkbox(second, 'FWHM').value)
        self.assertEqual(self.state['display_metric'], 'D4σ')

    def test_last_metric_stays_checked_without_invalidating_results(self):
        client = self.build_page()
        for name, label in [('D4σ', 'D4σ'), ('FWHM', 'FWHM'), ('Gauss', '1/e²')]:
            with self.subTest(last=name):
                self.checkbox(client, name).value = True
                for other in ('D4σ', 'FWHM', 'Gauss'):
                    if other != name:
                        self.checkbox(client, other).value = False
                generation = self.session.measurement_generation
                with patch.object(ui, 'notify') as notify:
                    self.checkbox(client, name).value = False
                    notify.assert_called_once()
                self.assertTrue(self.checkbox(client, name).value)
                self.assertEqual(self.metric(client).options, [label])
                self.assertEqual(self.metric(client).value, label)
                self.assertEqual(self.state['display_metric'], label)
                self.assertEqual(self.session.measurement_generation, generation)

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
