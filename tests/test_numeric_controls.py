"""Input drafts, hardware readbacks and display units on the live page."""

import asyncio
from dataclasses import replace
import threading
from types import SimpleNamespace
from unittest.mock import Mock

from beam_profiler.application_state import Reference
from beam_profiler.camera_operations import apply_readback, read_camera_configuration
from tests.web_fixture import WebTest


class TestNumericControls(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a, start=True)
        self.camera = self.session.manager
        self.browser = self.build_page()
        self.view = self.browser.view
        self.settings = self.view.settings
        self.live = self.view.live

    async def test_reversed_crop_distinguishes_sensor_edges_from_roi_edges(self):
        status = self.camera.get_status
        self.camera.get_status = lambda: replace(status(), reverse=(True, True))
        await self.controls.set_roi(self.session, 16, 12, 32, 24)
        self.view.sync()
        self.assertEqual(self.session.config.roi, (0, 0, 32, 24))
        sample = self.publish()
        result = replace(sample.result, clipped_edges=('left', 'top', 'right', 'bottom'))
        self.view._warnings(replace(sample, result=result))
        detail = self.live.tips[1].text
        for part in ('left ROI', 'top ROI', 'right sensor', 'bottom sensor'):
            self.assertIn(part + ' edge', detail)

    async def test_first_background_capture_can_be_cleared_while_waiting_for_frames(self):
        waiting = threading.Event()
        self.camera.exposure = 800_000
        read = self.camera.get_frame_snapshot

        def read_frame(*args, **kwargs):
            waiting.set()
            return read(*args, **kwargs)

        self.camera.get_frame_snapshot = read_frame
        self.assertFalse(self.live.clear_bg.enabled)
        capture = asyncio.create_task(self.click(self.browser, 'Bg'))
        try:
            self.assertTrue(await asyncio.to_thread(waiting.wait, 2))
            await self.tick(self.browser)
            self.assertTrue(self.live.clear_bg.enabled)
            self.assertEqual(self.live.background.text, 'Bg: Capturing')
        finally:
            await self.click(self.browser, 'Clr')
            await asyncio.wait_for(asyncio.shield(capture), 2)
        self.assertFalse(self.live.clear_bg.enabled)
        self.assertEqual(self.live.background.text, 'Bg: OFF')
        self.assertTrue(self.session.ready)
        self.assertIsNone(self.session.image.background)
        self.publish()

    async def test_pixel_pitch_validation_precedes_clamping_and_rounding(self):
        field, image = self.settings.pitch, self.session.image
        for invalid in (-2, 0):
            await self.blur(field, invalid)
            self.assertIsNone(image.pixel_size_um)
            self.assertIsNone(field.value)
        self.assertEqual(self.live.unit.options, ['px'])
        await self.blur(field, 2.3456)
        self.assertEqual(image.pixel_size_um, 2.3456)
        self.live.unit.value = 'µm'
        await self.blur(field, -1)
        self.assertEqual(field.value, 2.3456)
        self.assertEqual(image.pixel_size_um, 2.3456)
        self.assertEqual(image.display_unit, 'um')
        await self.blur(field, None)
        self.assertIsNone(image.pixel_size_um)
        self.assertEqual(image.display_unit, 'px')

    async def test_effective_pitch_follows_sampling_without_compounding_or_losing_manual_input(self):
        await self.blur(self.settings.pitch, 2.4)
        self.live.unit.value = 'µm'
        original = self.camera.get_status
        for change, pitch in ((dict(binning=(2, 2)), 4.8), (dict(binning=(2, 2)), 4.8),
                              (dict(decimation=(4, 4)), 9.6), (dict(decimation=(2, 1)), None),
                              (dict(binning=(1, 4)), None), (dict(reverse=(True, True)), 2.4),
                              ({}, 2.4)):
            with self.subTest(change=change):
                self.camera.get_status = lambda: replace(original(), **change)
                await self.controls.set_exposure(self.session, 7000)
                self.view.sync()
                self.assertEqual(self.settings.pitch.value, 2.4)
                self.assertEqual(self.session.image.pixel_size_um, 2.4)
                self.assertEqual(self.view.units.pitch, pitch)
                self.assertEqual(self.live.unit.value, 'µm' if pitch else 'px')
                self.assertEqual(self.live.unit.options, ['px', 'µm', 'mm'] if pitch else ['px'])
                self.assertAlmostEqual(self.view.units.convert(50), 50 * (pitch or 1))

    async def test_detected_pitch_label_and_automatic_value_return_after_manual_override(self):
        self.b.model = 'MV-CU013-A0UM'
        other = await self.cameras.connect(self.b, start=True)
        self.view.sync()
        field = self.settings.pitch
        self.assertEqual((field.value, field.label, self.live.unit.value), (4.8, 'Model', 'µm'))
        await self.blur(field, field.value)
        self.assertFalse(self.cameras.preferences.manual_pitch_um)
        await self.blur(field, 3.456)
        self.assertEqual((field.label, self.view.units.convert(10)), ('Manual', 34.56))
        self.assertEqual(self.cameras.preferences.manual_pitch_um, {other.identity: 3.456})
        await self.blur(field, None)
        self.assertEqual((field.label, field.value, self.view.units.convert(10)), ('Model', 4.8, 48.))
        self.assertFalse(self.cameras.preferences.manual_pitch_um)

    async def test_unknown_native_pitch_stays_in_pixels_even_with_verified_binning(self):
        original = self.camera.get_status
        self.camera.get_status = lambda: replace(original(), binning=(2, 2))
        await self.controls.set_exposure(self.session, 7000)
        self.view.sync()
        self.assertEqual(self.live.unit.options, ['px'])
        self.assertEqual(self.view.units.convert(50), 50)
        await self.blur(self.settings.pitch, 2.4)
        self.live.unit.value = 'mm'
        self.assertAlmostEqual(self.view.units.convert(50), .24)
        await self.blur(self.settings.pitch, None)
        self.assertEqual(self.live.unit.options, ['px'])
        self.assertEqual(self.view.units.convert(50), 50)
        self.assertEqual(self.live.unit.options, ['px'])

    async def test_empty_numeric_inputs_restore_current_values_without_writes(self):
        events = self.bus.events.copy()
        for field, value in [(self.settings.font, 84), (self.settings.analysis_width, 512),
                             (self.settings.width, 900), (self.live.exposure, 5000),
                             (self.settings.gain, 0)]:
            with self.subTest(value=value):
                await self.blur(field, None)
                self.assertEqual(field.value, value)
        self.assertEqual(self.bus.events, events)

    async def test_incomplete_roi_never_contacts_camera(self):
        events = self.bus.events.copy()
        self.camera.get_sensor_size = Mock()
        for field in self.settings.roi:
            original = field.value
            field.value = None
            await self.click(self.browser, 'Set ROI')
            self.assertIn('ROI', self.cameras.notifications[-1][0])
            field.value = original
        self.camera.get_sensor_size.assert_not_called()
        self.assertEqual(self.bus.events, events)
        self.assertEqual(self.session.config.roi, (0, 0, 64, 48))

    async def test_stale_blur_does_not_revert_more_recent_readback(self):
        self.stream.configure(threshold=42)
        self.session.image.set_pitch(2.3456)
        self.camera.exposure, self.camera.gain = 7000, 3.8
        apply_readback(self.session, read_camera_configuration(self.camera))
        events = self.bus.events.copy()
        for field, expected in [(self.live.exposure, 7000), (self.settings.gain, 3.8),
                                (self.live.threshold, 42), (self.settings.pitch, 2.3456)]:
            with self.subTest(expected=expected):
                await self.blur(field, field.value)
                self.assertEqual(field.value, expected)
        self.assertEqual(self.bus.events, events)

    async def test_old_page_cannot_overwrite_current_exposure_or_pixel_pitch(self):
        old_gain = self.settings.gain
        old_pitch = self.settings.pitch
        gain_blur, pitch_blur = [
            next(e.handler for e in f._event_listeners.values() if e.type == 'blur')
            for f in (old_gain, old_pitch)]
        old_gain.value, old_pitch.value = 3, 2.5
        second = self.build_page()
        await self.click(second, 'Take over')
        await self.blur(second.view.settings.gain, 4.5)
        await self.blur(second.view.settings.pitch, 3.12)
        self.assertIsNone(gain_blur())
        self.assertIsNone(pitch_blur())
        self.assertEqual(self.camera.gain, 4.5)
        self.assertEqual(self.session.image.pixel_size_um, 3.12)
        self.assertEqual(self.bus.events.count(('A', 'gain')), 1)

    async def test_exposure_limits_are_shown_only_with_the_exposure_control(self):
        captions = [getattr(element, 'text', '') for element in self.browser.client.elements.values()]
        self.assertIn('Gain range', captions)
        self.assertNotIn('Exposure range', captions)
        self.assertEqual(self.live.limits.text, '44–830000 µs')
        self.assertEqual((self.live.exposure.min, self.live.exposure.max), (44, 830000))

    @staticmethod
    def slider_release(slider, value):
        event = SimpleNamespace(args={'token': slider.props['scale']['token'], 'value': value})
        listener, = slider._event_listeners.values()
        return lambda: listener.handler(event)

    async def test_slider_writes_once_and_tracks_the_actual_readback(self):
        slider = self.live.exposure_slider
        self.assertTrue(slider.props['logarithmic'])
        scale = slider.props['scale']
        self.assertEqual((scale['low'], scale['high'], scale['value']), (44, 830000, 5000))
        # The camera can quantize a request to its own timing grid.
        write = self.camera.set_exposure
        self.camera.set_exposure = lambda value: write(value // 100 * 100)
        release = self.slider_release(slider, 6043)
        self.bus.events.clear()
        await release()
        self.assertIsNone(release())
        self.assertEqual(self.bus.events, [('A', op) for op in ('stop', 'exposure', 'read', 'start')])
        self.assertEqual(self.live.exposure.value, 6000)
        self.assertEqual(slider.props['scale']['value'], 6000)
        await self.blur(self.live.exposure, 7100)
        self.assertEqual(slider.props['scale']['value'], 7100)

    async def test_gain_unit_follows_each_readback_without_a_backend_default(self):
        config = self.session.config
        for backend, unit, label, limits in (
            ('gentl', 'dB', 'Gain (dB)', '0–20 dB'),
            ('gentl', '', 'Gain', '0–20'),
            ('gentl', 'x', 'Gain (x)', '0–20 x'),
            ('hikvision', None, 'Gain', '0–20'),
            ('hikvision', 'dB', 'Gain (dB)', '0–20 dB'),
            ('hikvision', '', 'Gain', '0–20'),
            ('hikvision', 'x', 'Gain (x)', '0–20 x'),
        ):
            with self.subTest(backend=backend, unit=unit):
                status = replace(config.status, backend=backend)
                info = config.gain_info if unit is None else {**config.gain_info, 'unit': unit}
                apply_readback(self.session, replace(config, status=status, gain_info=info))
                self.view.sync()
                self.assertEqual(self.settings.gain.label, label)
                self.assertEqual(self.settings.gain_range.text, limits)
                scale = self.settings.gain_slider.props['scale']
                self.assertEqual((scale['label'], scale['unit']), (label, unit or ''))
        await self.cameras.disconnect_all()
        self.view.sync()
        self.assertEqual(self.settings.gain.label, 'Gain')
        self.assertEqual(self.settings.gain_range.text, '')

    async def test_gain_slider_preserves_sdk_endpoint_and_standby(self):
        await self.cameras.stop(self.session)
        maximum = 23.981199
        self.camera.get_gain_info = lambda: dict(value=self.camera.gain, min=0, max=maximum, step=.1, unit='dB')
        apply_readback(self.session, read_camera_configuration(self.camera))
        self.view.sync()
        slider = self.settings.gain_slider
        scale = slider.props['scale']
        self.assertFalse(slider.props['logarithmic'])
        self.assertEqual((scale['low'], scale['high'], scale['step'], scale['unit']), (0, maximum, .1, 'dB'))
        self.assertEqual(self.settings.gain_range.text, '0–23.98 dB')
        self.bus.events.clear()
        for value in (0, -1, 24, float('nan'), True, '2.5'):
            self.assertIsNone(self.slider_release(slider, value)())
        self.assertEqual(self.bus.events, [])
        await self.slider_release(slider, maximum)()
        self.assertEqual(self.camera.gain, maximum)
        self.assertEqual(slider.props['scale']['value'], maximum)
        gain = self.settings.gain
        self.assertEqual((gain.props['step'], gain.max, gain.props['model-value']), (.01, 23.98, '23.98'))
        await self.blur(gain, 23.98)
        self.assertEqual(self.camera.gain, maximum)
        self.assertEqual(self.bus.events, [('A', 'gain'), ('A', 'read')])
        self.assertFalse(self.camera.is_streaming)

    async def test_gain_input_accepts_hundredths_between_slider_steps(self):
        gain = self.settings.gain
        self.camera.get_gain_info = lambda: dict(value=self.camera.gain, min=.003, max=23.987, step=.1)
        self.camera.gain = .003
        apply_readback(self.session, read_camera_configuration(self.camera))
        self.view.sync()
        self.assertEqual((gain.min, gain.max, gain.props['step']), (0, 23.99, .01))
        await self.blur(gain, 12.34)
        self.assertEqual(self.camera.gain, 12.34)
        scale = self.settings.gain_slider.props['scale']
        self.assertEqual((scale['low'], scale['high'], scale['step'], scale['value']), (.003, 23.987, .1, 12.34))
        await self.blur(gain, 23.99)
        self.assertEqual(self.camera.gain, 23.987)
        await self.blur(gain, 0)
        self.assertEqual(self.camera.gain, .003)

    async def test_slider_release_cannot_follow_a_camera_switch_or_takeover(self):
        stale = self.slider_release(self.live.exposure_slider, 9000)
        await self.cameras.connect(self.b, start=True)
        self.view.sync()
        events = self.bus.events.copy()
        self.assertIsNone(stale())
        old_page = self.slider_release(self.settings.gain_slider, 4)
        second = self.build_page()
        await self.click(second, 'Take over')
        self.assertIsNone(old_page())
        self.assertEqual(self.bus.events, events)

    async def test_sliders_need_an_adjustable_range_and_a_ready_camera(self):
        sliders = self.live.exposure_slider, self.settings.gain_slider
        self.session.busy = True
        self.view.sync()
        self.assertFalse(any(slider.enabled for slider in sliders))
        self.session.busy = False
        self.view.sync()
        self.assertTrue(all(slider.enabled for slider in sliders))
        config = replace(self.session.config, exposure_limits=(5000, 5000), gain_info=dict(min=0, max=0))
        apply_readback(self.session, config)
        self.view.sync()
        self.assertFalse(any(slider.visible for slider in sliders))
        await self.cameras.disconnect_all()
        self.view.sync()
        for slider in sliders:
            self.assertFalse(slider.enabled)
            self.assertIsNone(slider.props['scale'])

    async def test_leaving_an_unchanged_field_outside_fallback_limits_never_writes(self):
        self.camera.get_gain_info = lambda: dict(value=self.camera.gain, min=1, max=4, step=1)
        for exposure, gain in ((10, 6), (950000, 1)):
            with self.subTest(exposure=exposure, gain=gain):
                self.camera.exposure, self.camera.gain = exposure, gain
                apply_readback(self.session, read_camera_configuration(self.camera))
                self.view.sync()
                low, high = min(exposure, 44), max(exposure, 830000)
                self.assertEqual(self.live.limits.text, f'{low}–{high} µs')
                events = self.bus.events.copy()
                for field, value in ((self.live.exposure, exposure), (self.settings.gain, gain)):
                    await self.blur(field, value)
                    self.assertEqual(field.value, value)
                self.assertEqual(self.bus.events, events)
                self.assertEqual((self.camera.exposure, self.camera.gain), (exposure, gain))

    async def test_rounding_on_blur_cannot_write_past_the_camera_limits(self):
        gain = self.settings.gain
        for maximum in (23.981199, 23.987):
            self.camera.gain = 0
            self.camera.get_gain_info = lambda: dict(value=self.camera.gain, min=0, max=maximum, step=0.1)
            apply_readback(self.session, read_camera_configuration(self.camera))
            self.view.sync()
            self.assertEqual(gain.max, round(maximum, 2))
            self.assertEqual(self.settings.gain_slider.props['scale']['high'], maximum)
            await self.blur(gain, 30)
            self.assertLessEqual(self.camera.gain, maximum)
            self.assertAlmostEqual(self.camera.gain, maximum, delta=0.005)
            events = self.bus.events.copy()
            await self.blur(gain, float(gain.props['model-value']))
            self.assertEqual(self.bus.events, events)

    async def test_readout_ports_are_distinct(self):
        configs = tuple(dict(port=i, port_name=name, speed_index=0, speed_name='Fast',
                             gain_index=1, gain_name='Low', bit_depth=16)
                        for i, name in enumerate(('Port A', 'Port B')))
        config = replace(self.session.config, readout_configs=configs, readout=configs[1])
        apply_readback(self.session, config)
        self.view.sync()
        self.assertIn('Port A', self.settings.readout.options[0])
        self.assertIn('Port B', self.settings.readout.options[1])
        self.assertEqual(self.settings.readout.value, 1)

    async def test_only_quick_save_remains_and_old_camera_commands_are_rejected(self):
        buttons = self.buttons[self.browser.client.id]
        self.assertIn('Quick Save', buttons)
        before = self.bus.events.copy()
        for name in ('Save', 'Load'):
            self.assertNotIn(name, buttons)
            with self.assertRaisesRegex(ValueError, 'Unknown action'):
                self.view._dispatch(name.lower())
        self.assertEqual(self.bus.events, before)
        self.assertTrue(self.camera.is_streaming)

    async def test_readout_menu_falls_back_to_indices_and_excludes_unusable_modes(self):
        valid = dict(port=1, speed_index=2, gain_index=1)
        self.camera.readout = {**valid, 'bit_depth': 8}
        self.camera.get_supported_readout_configs = Mock(return_value=[
            dict(port=1, gain_index=1), {**valid, 'gain_index': 0}, valid,
            dict(port=0, speed_index=0, gain_index=2, port_name='Fast', bit_depth=12),
        ])
        apply_readback(self.session, read_camera_configuration(self.camera))
        self.view.sync()
        self.assertEqual(self.settings.readout.options, {
            0: 'Port 1 | Speed 2 | Gain 1', 1: 'Fast | Speed 0 | Gain 2 | 12-bit'})
        self.assertEqual(self.settings.readout.value, 0)
        self.assertNotIn(('A', 'readout'), self.bus.events)
        self.settings.readout.value = 1
        await self.view.on('readout')()
        self.assertEqual(self.camera.readout['port'], 0)
        self.assertEqual(self.camera.readout['speed_index'], 0)
        self.assertEqual(self.camera.readout['gain_index'], 2)
        self.assertEqual(self.settings.readout.value, 1)

    async def test_manual_target_matches_the_sanitized_pixel_coordinates(self):
        self.live.x.value, self.live.y.value = 14, 19
        self.view.on('manual_target')()
        for field, value, expected in ((self.live.x, -4, 0), (self.live.y, 18.8, 19)):
            field.value = value
            self.view.on('manual_target')()
            await self.blur(field, value)
            self.assertEqual(field.value, expected)
            self.assertEqual(self.session.image.reference, Reference(self.live.x.value, self.live.y.value))

    async def test_measured_reference_can_be_replaced_one_coordinate_at_a_time(self):
        self.settings.integration.value = 'full'
        self.publish()
        await self.tick(self.browser)
        await self.click(self.browser, 'Set Ref')
        self.assertFalse(self.session.image.reference.manual)
        self.live.x.value = 14
        self.view.on('manual_target')()
        await self.tick(self.browser)
        self.assertIsNone(self.session.image.reference)
        self.assertEqual(self.live.x.value, 14)
        self.live.y.value = 19
        self.view.on('manual_target')()
        self.assertEqual(self.session.image.reference, Reference(14, 19))
        await self.click(self.browser, 'Clear')
        self.assertIsNone(self.session.image.reference)
        self.assertIsNone(self.live.x.value)
        self.assertIsNone(self.live.y.value)

    async def test_switch_from_gain_index_preserves_fractional_db(self):
        gain = self.settings.gain
        for backend, step, expected in [('photometrics', 1, 2), ('hikvision', 0.1, 3.8), ('gentl', 1, 3.8)]:
            config = read_camera_configuration(self.camera)
            status = replace(config.status, backend=backend, gain_index=2, gain_db=3.8)
            config = replace(config, status=status, gain_info={**config.gain_info, 'step': step})
            apply_readback(self.session, config)
            self.view.sync()
            self.assertEqual(gain.value, expected)
            self.assertEqual(float(gain.props['model-value']), expected)
            self.assertEqual(gain.props['step'], 1 if backend == 'photometrics' else .01)
            scale = self.settings.gain_slider.props['scale']
            self.assertEqual((scale['value'], scale['step']), (expected, step))
