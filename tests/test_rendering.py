"""Verify independent raw images, overlays, plots and redraws for a leased page."""

import asyncio
import base64
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from matplotlib import colormaps
import numpy as np

from beam_profiler.application_state import Reference
from beam_profiler.image_rendering import (
    COLORMAPS, DisplayImage, encode_display_image, frame_to_rgba, overlay_font_size, resize_frame,
)
from tests.fake_camera import Gate
from tests.web_fixture import WebTest


class TestImageRendering(unittest.TestCase):
    def test_long_diameter_delta_fits_without_enlarging_shorter_labels(self):
        delta = 'Δ1/e² Diameter Maj/Min +123.4, -567.8 µm'
        self.assertLess(overlay_font_size(84, delta, 1165, 873), 50)
        self.assertEqual(overlay_font_size(24, delta, 1165, 873), 24)
        self.assertEqual(overlay_font_size(84, 'Δθ 5.0°', 1165, 873), 84)
        self.assertLess(overlay_font_size(84, 'Δθ 5.0°', 1165, 65), 65)

    def test_byte_colormaps_match_float_reference_including_bin_boundaries(self):
        pixels = np.arange(-1, 258, dtype=np.float32).reshape(7, 37)
        original = pixels.copy()
        for name in COLORMAPS:
            for low, high in [(None, None), (1, 257), (80, 80), (-1, 30)]:
                with self.subTest(cmap=name, low=low, high=high):
                    start = low if low is not None else 0.0
                    end = max(high, start + 1) if high is not None else 257.0
                    values = np.maximum(pixels, 0).astype(np.float64)
                    normalized = np.clip((values - start) / (end - start), 0, 1)
                    expected = (colormaps[name](normalized) * 255).astype(np.uint8)
                    np.testing.assert_array_equal(frame_to_rgba(pixels, name, low, high), expected)
        np.testing.assert_array_equal(pixels, original)

    def test_display_resize_uses_the_original_roi_and_preserves_aspect(self):
        raw = np.arange(64 * 32, dtype=np.float32).reshape(32, 64)
        self.assertIs(resize_frame(raw, 64, 32), raw)
        np.testing.assert_array_equal(resize_frame(raw, 128, 64),
                                      raw.repeat(2, axis=0).repeat(2, axis=1))
        image = encode_display_image(raw, 100, 16, 'gray')
        self.assertEqual(image.geometry, (32, 16, 64, 32))
        data = base64.b64decode(image.source.split(',', 1)[1])
        jpg = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(jpg.shape, (16, 32))
        self.assertGreater(jpg[-1, -1], jpg[0, 0])


class TestRenderUpdates(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a, start=True)
        self.browser = self.build_page()
        self.view = self.browser.view
        self.view.state.width, self.view.state.height = 64, 48
        self.encode = self.enterContext(patch('beam_profiler.profiler_view.encode_display_image',
                                              wraps=encode_display_image))
        self.draw = self.enterContext(patch('beam_profiler.profiler_view.render_plots',
                                            return_value=('<svg/>', '<svg/>')))

    async def render(self):
        await self.tick(self.browser)
        await self.view.update_plots()

    async def test_idle_and_standby_do_no_render_work(self):
        await self.cameras.stop(self.session)
        await self.render()
        await self.cameras.disconnect_all()
        await self.render()
        self.draw.assert_not_called()
        self.encode.assert_not_called()
        self.assertEqual(self.view.live.title.text, 'Idle')

    async def test_image_and_plot_keys_are_independent_of_cursor_reference_and_units(self):
        self.view.settings.integration.value = 'full'
        published = self.publish(53)
        await self.render()
        await self.render()
        self.assertIs(self.encode.call_args.args[0], published.frame_snapshot.frame)
        self.assertIs(self.draw.call_args.args[0], published.result)
        self.view.mouse(SimpleNamespace(args=dict(mouse_event_type='mousemove', image_x=8, image_y=4)))
        self.session.image.reference = Reference(13, 5)
        await self.render()
        self.assertEqual([w.text for w in self.view.live.cursor], ['8 px', '4 px', '', '53'])
        self.assertIn('magenta', self.view.live.image.content)
        self.assertIn('ΔXY', self.view.live.image.content)
        self.assertEqual((self.encode.call_count, self.draw.call_count), (1, 1))
        self.session.image.set_pitch(2.5)
        self.session.image.set_unit('um')
        await self.render()
        self.assertEqual(self.view.live.cursor[0].text, '20.0 µm')
        self.assertIn('µm', self.view.live.image.content)
        self.assertEqual((self.encode.call_count, self.draw.call_count), (1, 2))
        self.view.mouse(SimpleNamespace(args=dict(mouse_event_type='mouseleave')))
        self.view.settings.cmap.value = 'gray'
        await self.render()
        self.assertEqual(self.view.live.cursor[0].text, '--')
        self.assertEqual((self.encode.call_count, self.draw.call_count), (2, 2))
        self.view.state.width = 32
        await self.render()
        self.assertEqual(self.view.state.geometry, (32, 24, 64, 48))
        self.assertEqual((self.encode.call_count, self.draw.call_count), (3, 2))
        self.publish(79)
        await self.render()
        self.assertEqual((self.encode.call_count, self.draw.call_count), (4, 3))

    async def test_switch_and_return_between_ticks_removes_old_image_and_charts(self):
        self.publish()
        await self.render()
        self.assertTrue(self.view.live.image.visible)
        b = await self.cameras.connect(self.b)
        await self.cameras.start(b)
        await self.cameras.start(self.session)
        self.publish(100)
        self.view.sync()
        self.assertFalse(self.view.live.image.visible)
        self.assertFalse(any(plot.content for plot in self.view.live.plots))
        self.assertEqual(self.view.live.values['peak'].text, '—')
        await self.render()
        self.assertEqual(self.view.live.values['peak'].text, '100')
        self.assertEqual((self.encode.call_count, self.draw.call_count), (2, 2))

    async def test_late_image_after_stop_is_never_shown(self):
        self.publish()
        gate = Gate()

        def delayed(*args):
            gate.wait()
            return DisplayImage('old', (64, 48, 64, 48))

        self.encode.side_effect = delayed
        worker = asyncio.create_task(self.tick(self.browser))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            await self.cameras.stop(self.session)
        finally:
            gate.release.set()
            await worker
        self.assertFalse(self.view.live.image.visible)
        self.assertNotEqual(self.view.live.image.source, 'old')

    async def test_late_plot_after_takeover_is_discarded(self):
        self.publish()
        await self.tick(self.browser)
        gate = Gate()

        def slow_plot(*args):
            gate.wait()
            return '<svg/>', '<svg/>'

        self.draw.side_effect = slow_plot
        worker = asyncio.create_task(self.view.update_plots())
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            second = self.build_page()
            await self.click(second, 'Take over')
        finally:
            gate.release.set()
            await worker
        self.assertIsNone(self.view.state.plot_key)
        self.assertFalse(any(widget.content for widget in second.view.live.plots))
