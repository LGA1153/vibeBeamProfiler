import unittest
from unittest.mock import Mock, patch

from nicegui import ui
from nicegui.client import Client
from nicegui.page import page

from beam_profiler.camera_session import read_camera_configuration
from live_profiler_web import build_app
from tests.test_camera_session import make_session


class TestNumericControls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.camera, self.session, _ = make_session()
        self.state = self.session.state
        self.state['_initialized'] = True
        self.camera.get_exposure_limits = Mock(return_value=(44.0, 830000.0))
        self.session.apply_readback(read_camera_configuration(self.camera))
        self.client = Client(page('/numeric-controls'), request=None)
        self.addCleanup(self.client.delete)
        self.addCleanup(self.session.analysis.stop)
        button = ui.button
        self.click = {}

        def capture(text='', **kwargs):
            self.click[text] = kwargs.get('on_click')
            return button(text, **kwargs)

        with self.client, patch.object(ui, 'button', capture):
            build_app(shared=self.state)
        self.elements = list(self.client.elements.values())

    def field(self, label):
        for index, element in enumerate(self.elements):
            if isinstance(element, ui.number) and element.label == label:
                return element
            if isinstance(element, ui.label) and element.text == label:
                return self.elements[index + 1]
        self.fail(f'Missing {label}')

    async def blur(self, field, value):
        field.value = value
        for event in field._event_listeners.values():
            if event.type == 'blur':
                result = event.handler()
                if result is not None:
                    await result

    async def test_pixel_pitch_validation_precedes_clamping_and_rounding(self):
        field = self.field('Pixel size (µm):')
        for invalid in (-2, 0):
            await self.blur(field, invalid)
            self.assertIsNone(self.state['pixel_size_um'])
            self.assertIsNone(field.value)
        await self.blur(field, 2.3456)
        self.assertEqual(self.state['pixel_size_um'], 2.3456)
        self.session.set_display_unit('um')
        await self.blur(field, -1)
        self.assertEqual(field.value, 2.3456)
        self.assertEqual(self.state['_pixel_pitches_by_identity']['fake:serial:A'], 2.3456)
        self.assertEqual(self.state['display_unit'], 'um')
        await self.blur(field, None)
        self.assertIsNone(self.state['pixel_size_um'])
        self.assertEqual(self.state['display_unit'], 'px')

    async def test_empty_numeric_inputs_restore_current_values_without_writes(self):
        self.camera.set_exposure = Mock()
        self.camera.set_gain = Mock()
        for label, value in [('Delta font:', 84), ('Analysis px:', 512),
                             ('Max px:', 900), ('Exp (us)', 5000), ('Gain', 0)]:
            with self.subTest(label=label):
                field = self.field(label)
                await self.blur(field, None)
                self.assertEqual(field.value, value)
        self.camera.set_exposure.assert_not_called()
        self.camera.set_gain.assert_not_called()

    async def test_incomplete_roi_never_contacts_camera(self):
        self.camera.get_sensor_size = Mock(return_value=(64, 48))
        self.camera.set_roi = Mock()
        for label in ('CX (px)', 'CY (px)', 'W (px)', 'H (px)'):
            field = self.field(label)
            original = field.value
            field.value = None
            await self.click['Set ROI']()
            self.assertIn('ROI', self.session.notifications[-1][1])
            field.value = original
        self.camera.get_sensor_size.assert_not_called()
        self.camera.set_roi.assert_not_called()
        self.assertEqual(self.state['_roi'], (0, 0, 64, 48))

    async def test_stale_blur_does_not_revert_settings_from_another_page(self):
        self.session.set_threshold(42)
        self.session.set_pixel_pitch(2.3456)
        self.camera.exposure = 7000
        configuration = read_camera_configuration(self.camera)
        configuration['status'].gain_db = 3.8
        self.session.apply_readback(configuration)
        self.camera.set_exposure = Mock()
        self.camera.set_gain = Mock()
        for label, expected in [('Thr:', 42), ('Pixel size (µm):', 2.3456),
                                ('Exp (us)', 7000), ('Gain', 3.8)]:
            with self.subTest(label=label):
                field = self.field(label)
                await self.blur(field, field.value)
                self.assertEqual(field.value, expected)
        self.camera.set_exposure.assert_not_called()
        self.camera.set_gain.assert_not_called()

    def test_settings_exposure_limits_follow_hardware(self):
        labels = [e.text for e in self.elements if isinstance(e, ui.label)]
        self.assertIn('44 – 830000 us', labels)
        self.assertIn('44–830000', labels)

    def test_switch_from_gain_index_preserves_fractional_db(self):
        gain = self.field('Gain')
        update = next(e.callback for e in self.elements
                      if isinstance(e, ui.timer) and e.callback.__name__ == 'update_loop')
        for backend, step, expected in [('photometrics', 1, 2), ('hikvision', 0.1, 3.8)]:
            configuration = read_camera_configuration(self.camera)
            status = configuration['status']
            status.backend, status.gain_index, status.gain_db = backend, 2, 3.8
            configuration['gain_info']['step'] = step
            self.session.apply_readback(configuration)
            with self.client:
                update()
            self.assertEqual(gain.value, expected)
            self.assertEqual(float(gain.props['model-value']), expected)
