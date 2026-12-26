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

    def test_shared_numeric_settings_resist_stale_blur_and_sync_on_tick(self):
        first, second = self.build_page(), self.build_page()
        for key, minimum, value in (
            ('max_analysis_width', 128, 1024),
            ('delta_font', 12, 120),
            ('average_window_size', MIN_AVERAGE_WINDOW_SIZE, 25),
        ):
            with self.subTest(setting=key):
                a, b = [next(e for e in client.elements.values()
                             if isinstance(e, ui.number) and e.min == minimum)
                        for client in (first, second)]
                original = a.value
                a.value = value
                self.refresh_controls(first)
                self.assertEqual(a.value, value)
                self.blur(a)
                generation = self.session.measurement_generation
                self.blur(b)  # The old value loses focus before the next update.
                self.assertEqual(self.state[key], value)
                self.assertEqual(b.value, value)
                self.blur(b)
                self.assertEqual(self.session.measurement_generation, generation)
                b.value = original
                self.blur(b)
                self.refresh_controls(first)
                self.assertEqual(a.value, original)
                self.assertEqual(self.state[key], original)

    def test_max_display_width_remains_page_local(self):
        first, second = self.build_page(), self.build_page()
        a, b = [next(e for e in client.elements.values()
                     if isinstance(e, ui.number) and e.min == 200 and e.max == 4000)
                for client in (first, second)]
        original = b.value
        a.value = 1200
        self.blur(a)
        self.refresh_controls(second)
        self.assertEqual(a.value, 1200)
        self.assertEqual(b.value, original)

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

    def test_two_pages_show_fallback_and_share_the_same_average(self):
        first, second = self.build_page(), self.build_page()
        self.checkbox(first, 'Gauss').value = True
        self.metric(first).value = '1/e²'
        self.refresh_controls(second)
        self.assertTrue(self.checkbox(second, 'Gauss').value)
        self.assertEqual(self.metric(second).value, '1/e²')
        self.checkbox(first, 'Gauss').value = False
        self.checkbox(first, 'Average').value = True
        window = next(e for e in first.elements.values()
                      if isinstance(e, ui.number) and e.min == MIN_AVERAGE_WINDOW_SIZE
                      and e.max == MAX_AVERAGE_WINDOW_SIZE)
        window.value = 25
        self.blur(window)
        self.session.analysis.stop()
        camera = BaseCamera()
        self.state.update(mgr=camera, connection_state='connected')
        camera._publish_frame(np.ones((8, 8), dtype=np.float32), {})
        self.assertTrue(self.session.analysis.process_next())
        published = self.session.latest_analysis()
        self.checkbox(first, 'D4σ').value = False
        for client in (first, second):
            self.refresh_controls(client)
            self.assertFalse(self.checkbox(client, 'D4σ').value)
            self.assertFalse(self.checkbox(client, 'Gauss').value)
            self.assertTrue(self.checkbox(client, 'Average').value)
            self.assertEqual(self.metric(client).value, 'FWHM')
            labels = [e.text for e in client.elements.values() if isinstance(e, ui.label)]
            self.assertIn('FWHM X', labels)
            self.assertIn('FWHM Y', labels)
            self.assertTrue(any(isinstance(e, ui.number) and e.value == 25
                                for e in client.elements.values()))
            self.assertIs(self.session.latest_analysis(), published)
            self.assertEqual(published.statistics.sample_count, 1)

    def apply_bit_depth(self, depth):
        pixel_format = f'Mono{depth}'
        self.session.apply_readback({
            'status': CameraStatus(width=8, height=8, pixel_format=pixel_format,
                                   bit_depth=depth, exposure_us=5000.0, gain_db=0.0),
            'current_readout': {}, 'readout_configs': [],
            'formats': [{'symbolic': pixel_format}],
            'exposure_limits': (10, 500000), 'gain_info': {},
        })

    def test_lower_bit_depth_clamps_worker_and_two_pages_with_one_warning(self):
        clients = [self.build_page(), self.build_page()]
        self.session.analysis.stop()
        camera = BaseCamera()
        self.state.update(mgr=camera, connection_state='connected', average_enabled=True)
        controls = [next(e for e in client.elements.values()
                         if isinstance(e, ui.number) and e.label == 'Thr:')
                    for client in clients]
        self.apply_bit_depth(12)
        for client in clients:
            self.refresh_controls(client)
        controls[0].value = 1500
        self.refresh_controls(clients[0])
        self.assertEqual(controls[0].value, 1500)
        self.blur(controls[0])
        self.refresh_controls(clients[1])
        self.assertEqual(controls[1].value, 1500)
        self.assertEqual(self.session.analysis_job()[2].threshold, 1500)
        camera._publish_frame(np.full((8, 8), 2000, dtype=np.float32), {})
        self.assertTrue(self.session.analysis.process_next())

        self.apply_bit_depth(8)
        self.apply_bit_depth(8)
        self.assertIsNone(self.session.latest_analysis())
        self.assertIsNone(self.session.statistics.snapshot())
        self.assertEqual(self.session.analysis_job()[2].threshold, 255)
        self.assertEqual(len(self.session.notifications), 1)
        _, message, kind = self.session.notifications[0]
        self.assertEqual(kind, 'warning')
        self.assertIn('1500', message)
        self.assertIn('255', message)
        for client, control in zip(clients, controls):
            self.refresh_controls(client)
            self.assertEqual((control.max, control.value), (255, 255))
        frame = np.zeros((8, 8), dtype=np.float32)
        frame[2:4, 5:7] = 255
        camera._publish_frame(frame, {})
        self.assertTrue(self.session.analysis.process_next())
        result = self.session.latest_analysis().result
        self.assertEqual((result.centroid_x, result.centroid_y), (5.5, 2.5))

    def test_threshold_stays_absolute_when_in_range_and_on_empty_edit(self):
        client = self.build_page()
        threshold = next(e for e in client.elements.values()
                         if isinstance(e, ui.number) and e.label == 'Thr:')
        self.session.set_threshold(42.5)
        for depth in (16, 8, 12):
            self.apply_bit_depth(depth)
            self.refresh_controls(client)
            self.assertEqual((threshold.max, threshold.value), (2**depth - 1, 42.5))
        threshold.value = None
        self.blur(threshold)
        self.assertEqual(threshold.value, 42.5)
        self.assertEqual(self.state['threshold'], 42.5)
        self.assertFalse(self.session.notifications)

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
