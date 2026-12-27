"""Verify independent raw images, overlays, plots and redraws for a leased page."""

import asyncio
import base64
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import cv2
from matplotlib import colormaps
import numpy as np

from beam_profiler.application_state import BeamMarkers, Reference
from beam_profiler.image_rendering import (
    COLORMAPS, DisplayImage, Viewport, _preview_bgr, encode_display_image, frame_to_rgba, overlay_font_size,
    resize_frame,
)
from tests.fake_camera import Gate
from tests.test_beam_analysis import beam_result_for_overlay
from tests.web_fixture import WebTest


class TestImageRendering(unittest.TestCase):
    def test_encoder_colors_match_rgba_for_full_depth_and_fractional_pixels(self):
        for peak in (1., 10., 255., 1023., 4095., 16383., 65535., 197.25, 212.302):
            edges = np.linspace(0, peak, 257, dtype=np.float32)
            pixels = np.stack((np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)))
            pixels.flags.writeable = False
            for cmap in COLORMAPS:
                with self.subTest(peak=peak, cmap=cmap):
                    rgba = frame_to_rgba(pixels, cmap, 0, peak)
                    expected = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                    np.testing.assert_array_equal(_preview_bgr(pixels, cmap, peak), expected)
        invalid = np.array([[np.nan, np.inf, -np.inf, .5]], dtype=np.float32)
        rgba = frame_to_rgba(invalid, 'inferno', 0, 1.)
        np.testing.assert_array_equal(_preview_bgr(invalid, 'inferno', 1.),
                                      cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))

    def test_preview_matches_original_area_resize_and_jpeg_bytes(self):
        rng = np.random.default_rng(42)
        raw = rng.integers(0, 65536, (401, 673), dtype=np.uint16).astype(np.float32)
        raw[0, 0] = 65535
        raw.flags.writeable = False
        image = encode_display_image(raw, 319, 220, 'viridis')
        self.assertEqual(image.geometry, (319, 190, 673, 401))
        resized = cv2.resize(raw, (319, 190), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(frame_to_rgba(resized, 'viridis', 0, 65535.), cv2.COLOR_RGBA2BGR)
        _, expected = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertEqual(base64.b64decode(image.source.split(',')[1]), expected.tobytes())

    def test_zoom_recovers_native_detail_without_local_renormalization(self):
        frame = np.zeros((64, 128), np.float32)
        frame[0, 0] = 200
        frame[13, 25:28:2] = (40, 120)
        raw = frame.copy()
        view = Viewport(16 / 128, 8 / 64, 4)
        zoomed = encode_display_image(frame, 32, 16, 'gray', view, 200)
        self.assertEqual(zoomed.geometry, (32, 16, 128, 64))
        self.assertEqual(zoomed.bounds, (16, 8, 32, 16))
        self.assertTrue(zoomed.overview.startswith('data:image/jpeg'))
        data = base64.b64decode(zoomed.source.split(',')[1])
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(pixels.shape, (16, 32))
        self.assertEqual(pixels[5, 9:12].tolist(), [51, 0, 153])
        np.testing.assert_array_equal(frame, raw)
        fit = encode_display_image(frame, 32, 16, 'gray')
        self.assertFalse(fit.overview)
        self.assertEqual(fit.bounds, (0, 0, 128, 64))
        data = base64.b64decode(fit.source.split(',')[1])
        # Area averaging reduces the isolated peak to 1/16 intensity. It
        # should stay dim rather than resetting the color scale after resize.
        self.assertLess(cv2.imdecode(np.frombuffer(data, np.uint8), 0).max(), 50)

    def test_viewport_spans_fractional_pixels_at_corners_and_on_thin_rois(self):
        self.assertEqual(Viewport(.25, .125, 2).bounds(11, 5), (2, 0, 7, 4))
        self.assertEqual(Viewport(31/32, 31/32, 32).bounds(5472, 4), (5301, 3, 171, 1))
        for args in ((0, 0, .9), (0, 0, 33), (-1, 0, 1), (.51, 0, 2),
                     (0, .6, 2), (0, np.nan, 2), (np.inf, 0, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Viewport(*args)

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

    def test_palette_matches_at_fractional_bin_edges_and_on_invalid_pixels(self):
        for peak in (1, 255, 1030, 4095, 65535, 210.358):
            edges = np.linspace(0, peak, 257)
            samples = np.array([np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf)])
            for name in COLORMAPS:
                with self.subTest(peak=peak, name=name):
                    expected = colormaps[name](np.clip(samples / peak, 0, 1), bytes=True)
                    np.testing.assert_array_equal(frame_to_rgba(samples, name, 0, peak), expected)
        pixels = np.array([[np.nan, np.inf, -np.inf, 1.]])
        np.testing.assert_array_equal(frame_to_rgba(pixels, 'inferno', 0, 1),
                                      colormaps['inferno'](np.clip(pixels, 0, 1), bytes=True))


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

    def mouse(self, **event):
        args = dict(scene=self.view.state.scene, revision=self.view.state.view_revision,
                    mouse_event_type='mousemove', x=0, y=0, zoom=1)
        self.view.mouse(SimpleNamespace(args={**args, **event}))

    async def test_idle_and_standby_do_no_render_work(self):
        await self.cameras.stop(self.session)
        await self.render()
        await self.cameras.disconnect_all()
        await self.render()
        self.draw.assert_not_called()
        self.encode.assert_not_called()
        self.assertEqual(self.view.live.title.text, 'Idle')

    async def test_reference_uses_presented_average_while_newer_frame_is_pending(self):
        self.stream.configure(average=True, adaptive=False)
        self.publish(10)
        self.publish(30)
        await self.render()
        self.assertEqual(self.view.live.values['peak'].text, '20')
        newer = self.publish(80)
        self.assertEqual(newer.statistics.peak_fluence, 40)
        await self.click(self.browser, 'Set Ref')
        self.assertEqual(self.session.image.reference.peak_fluence, 20)
        await self.render()
        self.assertEqual(self.view.live.alignment['ref_peak'].text, 'Peak 20')
        self.assertEqual(self.view.live.values['peak'].text, '40')

    async def test_set_ref_uses_decoded_frame_even_when_a_newer_image_has_been_sent(self):
        self.stream.configure(average=True, adaptive=False)
        self.publish(10)
        self.publish(30)
        await self.render()
        first = self.view.live.image.props['frame']['reference']
        self.publish(80)
        await self.render()
        second = self.view.live.image.props['frame']['reference']
        self.assertNotEqual(first, second)
        self.view.on('reference', first)()
        self.assertEqual(self.session.image.reference.peak_fluence, 20)
        self.view.on('reference', second)()
        self.assertEqual(self.session.image.reference.peak_fluence, 40)

    async def test_reference_id_cannot_cross_settings_or_select_unavailable_frames(self):
        self.stream.configure(adaptive=False)
        self.publish(10)
        await self.render()
        stale = self.view.live.image.props['frame']['reference']
        self.stream.configure(threshold=15)
        self.publish(35)
        await self.render()
        for candidate in (stale, None, {}, ['bad'], True, 'unknown'):
            self.view.on('reference', candidate)()
            self.assertIsNone(self.session.image.reference)
        previous = self.view.live.image.props['frame']['reference']
        for value in range(40, 80):
            self.publish(value)
            await self.render()
        self.view.on('reference', previous)()
        self.assertIsNone(self.session.image.reference)
        await self.click(self.browser, 'Set Ref')
        self.assertEqual(self.session.image.reference.peak_fluence, 79)

    async def test_image_and_measurement_labels_share_an_immutable_presentation(self):
        self.stream.configure(adaptive=False)
        self.publish(10)
        await self.render()
        live = self.view.live
        first = live.image.props['frame']
        peak = live.values['peak'].html_id
        self.assertEqual(first['readouts'][peak], '10')
        self.assertEqual(first['readouts'][live.names['major'].html_id], 'Major')
        await self.click(self.browser, 'Set Ref')
        self.publish(30)
        await self.render()
        second = live.image.props['frame']
        self.assertEqual(first['readouts'][peak], '10')
        self.assertEqual(second['readouts'][peak], '30')
        self.assertEqual(second['readouts'][live.alignment['ref_peak'].html_id], 'Peak 10')
        self.assertIn('ΔXY', second['svg'])
        await self.cameras.stop(self.session)
        await self.render()
        self.assertIsNone(live.image.props['frame'])
        self.assertEqual(live.image.props['placeholders'][peak], '—')
        self.assertEqual(live.image.props['placeholders'][live.alignment['dx'].html_id], '')

    async def test_selected_width_drives_both_live_and_reference_marks(self):
        self.stream.configure(gaussian=True, adaptive=False)
        sample = replace(beam_result_for_overlay(gaussian=True), fwhm_x=22, fwhm_y=8)
        self.session.image.reference = Reference.measured(replace(sample, gauss_r2=0))
        with patch.object(self.stream.analysis, 'analyzer', return_value=sample):
            self.publish()
        live = self.view.live

        async def drawing(metric):
            live.metric.value = metric
            await self.render()
            root = ElementTree.fromstring(f'<svg>{live.image.content}</svg>')
            return root.find("g[@class='beam-marks']")

        marks = await drawing('D4σ')
        self.assertIn('+0.0', live.alignment['dsz_maj'].text)
        self.assertEqual([float(el.get('rx')) for el in marks.findall('ellipse')], [20, 20])
        marks = await drawing('1/e²')
        self.assertIn('N/A', live.alignment['ref_width'].text)
        self.assertEqual([float(el.get('rx')) for el in marks.findall('ellipse')], [16])
        self.assertEqual(len(marks.findall('circle')), 2)
        marks = await drawing('FWHM')
        self.assertFalse(marks.findall('ellipse'))
        spans = [(float(el.get('x2')) - float(el.get('x1')),
                  float(el.get('y2')) - float(el.get('y1'))) for el in marks.findall('line')]
        self.assertEqual(spans, [(22, 0), (0, 8)] * 2)
        self.session.image.reference = Reference(15, 25)
        self.view.state.width, self.view.state.height = 128, 96
        marks = await drawing('FWHM')
        spans = [(float(el.get('x2')) - float(el.get('x1')),
                  float(el.get('y2')) - float(el.get('y1'))) for el in marks.findall('line')]
        self.assertEqual(spans, [(128, 0), (0, 96), (44, 0), (0, 16)])
        self.encode.assert_called()

    async def test_marker_controls_are_independent_of_measurements_and_delta_text(self):
        self.stream.configure(gaussian=True, adaptive=False, average=True)
        sample = replace(beam_result_for_overlay(gaussian=True), fwhm_x=22, fwhm_y=8)
        with patch.object(self.stream.analysis, 'analyzer', return_value=sample):
            current = self.publish()
        await self.render()
        await self.click(self.browser, 'Set Ref')
        reference = self.session.image.reference
        boxes = self.view.settings.markers
        self.assertTrue(all(box.value for box in boxes.values()))
        for metric in ('D4σ', '1/e²', 'FWHM'):
            self.view.live.metric.value = metric
            for ellipse, axes, centroid in product((True, False), repeat=3):
                with self.subTest(metric=metric, ellipse=ellipse, axes=axes, centroid=centroid):
                    boxes['ellipse'].value = ellipse
                    boxes['axes'].value = axes
                    boxes['centroid'].value = centroid
                    await self.render()
                    svg = ElementTree.fromstring(f'<svg>{self.view.live.image.content}</svg>')
                    self.assertEqual(len(svg.findall('g/ellipse')), 2 if ellipse and metric != 'FWHM' else 0)
                    self.assertEqual(len(svg.findall('g/line')), 4 if axes else 0)
                    self.assertEqual(len(svg.findall('g/circle')), 2 if centroid else 0)
                    self.assertIn('ΔXY', svg.findtext('text'))
        self.assertIs(self.session.image.reference, reference)
        self.assertIs(self.stream.latest_analysis(), current)
        self.assertEqual(self.view.live.average.text, 'AVG 1/10')
        self.assertEqual((self.encode.call_count, self.draw.call_count), (1, 1))

    async def test_hidden_markers_keep_manual_target_and_survive_takeover(self):
        self.stream.configure(adaptive=False)
        self.publish()
        for box in self.view.settings.markers.values():
            box.value = False
        await self.render()
        self.assertEqual(self.view.live.image.content, '')
        self.assertTrue(self.view.live.reference.enabled)
        self.session.image.reference = Reference(15, 25)
        stale = self.view.on('markers')
        other = self.build_page()
        await self.click(other, 'Take over')
        await self.tick(other)
        self.assertFalse(any(box.value for box in other.view.settings.markers.values()))
        svg = ElementTree.fromstring(f'<svg>{other.view.live.image.content}</svg>')
        self.assertEqual(len(svg.findall('g/line')), 2)
        self.assertEqual(svg.find('g/circle').get('stroke'), 'magenta')
        self.assertIn('ΔXY', svg.findtext('text'))
        other.view.settings.markers['axes'].value = True
        stale()
        await self.tick(other)
        self.assertTrue(other.view.settings.markers['axes'].value)

    async def test_hidden_integration_window_retains_its_preference_when_saving_other_markers(self):
        settings = self.view.settings
        settings.show_integration_window.value = True
        settings.integration.value = 'full'
        settings.markers['axes'].value = False
        settings.markers['centroid'].value = False
        self.publish()
        await self.render()
        frame = self.view.live.image.props['frame']
        capture = self.view.state.captures[frame['capture']]
        self.assertEqual(capture.markers, BeamMarkers(axes=False, centroid=False))
        await self.application._display_write
        self.assertEqual(BeamMarkers.read(self.application.display_path),
                         BeamMarkers(axes=False, centroid=False, integration_window=True))

    async def test_reference_cannot_use_an_unpresented_configuration(self):
        self.stream.configure(adaptive=False)
        self.publish(35)
        await self.render()
        self.stream.configure(threshold=15)
        self.publish(25)
        await self.click(self.browser, 'Set Ref')
        self.assertIsNone(self.session.image.reference)
        self.assertFalse(self.view.live.reference.enabled)
        await self.render()
        self.assertTrue(self.view.live.reference.enabled)
        await self.click(self.browser, 'Set Ref')
        self.assertEqual(self.session.image.reference.peak_fluence, 25)

    async def test_plot_timer_rechecks_a_late_frame_without_inflating_fps(self):
        timer = self.view.plot_timer
        self.assertEqual(timer.interval, .05)
        self.publish()
        await self.render()
        await self.view.update_plots()
        self.assertLess(timer.interval, .05)
        self.assertEqual((self.view.state.plots, self.draw.call_count), (1, 1))
        self.publish(50)
        latest = self.publish(65)
        await self.view.update_plots()
        self.assertIs(self.draw.call_args.args[0], latest.result)
        self.assertEqual((self.view.state.plots, self.draw.call_count), (2, 2))
        self.assertEqual(timer.interval, .05)
        await self.view.update_plots()
        await self.cameras.stop(self.session)
        await self.view.update_plots()
        self.assertEqual(timer.interval, .05)
        self.assertEqual(self.draw.call_count, 2)

    async def test_image_timer_retries_once_and_keeps_controls_live(self):
        timer = self.view.image_timer
        self.publish()
        with self.browser.client:
            await self.view._image_tick()
            ticks = self.view.state.ticks
            await self.view._image_tick()
            self.assertEqual(timer.interval, .01)
            self.assertEqual(self.view.state.ticks, ticks)
            self.assertEqual(self.encode.call_count, 1)
            latest = self.publish(73)
            await self.view._image_tick()
            self.assertEqual(timer.interval, .05)
            self.assertIs(self.encode.call_args.args[0], latest.frame_snapshot.frame)
            await self.view._image_tick()
            self.assertEqual(timer.interval, .01)
            self.mouse(image_x=8, image_y=4)
            await self.view._image_tick()
            self.assertEqual(self.view.live.cursor[-1].text, '73')
            self.assertEqual(timer.interval, .05)
            self.assertEqual(self.encode.call_count, 2)

    async def test_image_and_plot_keys_are_independent_of_cursor_reference_and_units(self):
        self.view.settings.integration.value = 'full'
        published = self.publish(53)
        await self.render()
        await self.render()
        self.assertIs(self.encode.call_args.args[0], published.frame_snapshot.frame)
        self.assertIs(self.draw.call_args.args[0], published.result)
        self.mouse(image_x=8, image_y=4)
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
        self.mouse(mouse_event_type='mouseleave')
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

    async def test_zoom_keeps_acquisition_measurements_reference_and_full_roi_cursor(self):
        self.stream.configure(average=True, adaptive=False)
        self.view.state.width = 32
        frame = np.arange(48 * 64, dtype=np.float32).reshape(48, 64) % 255
        self.session.manager._publish_frame(frame, {})
        self.assertTrue(self.stream.analysis.process_next())
        reference = self.session.image.reference = Reference(25, 13)
        result = self.stream.latest_analysis()
        await self.render()
        calls = list(self.bus.events)
        self.mouse(revision=1, zoom=4, x=.25, y=.25, image_x=12.75, image_y=6.75)
        await self.render()
        self.assertEqual(self.view.state.image.bounds, (16, 12, 16, 12))
        self.assertEqual(self.view.state.cursor, (25, 13))
        self.assertEqual(self.view.live.cursor[-1].text, str(int(frame[13, 25])))
        self.assertIn('cx="12.75" cy="6.75"', self.view.live.image.content)
        self.assertIn('</g><text', self.view.live.image.content)
        self.assertEqual(self.view.live.average.text, 'AVG 1/10')
        self.assertIs(self.stream.latest_analysis(), result)
        self.assertIs(self.session.image.reference, reference)
        self.assertEqual(self.bus.events, calls)
        self.assertEqual((self.encode.call_count, self.draw.call_count), (2, 1))
        self.mouse(revision=2, zoom=4, x=.5, y=.25, mouse_event_type='mouseleave')
        await self.render()
        self.assertEqual(self.view.state.image.bounds, (32, 12, 16, 12))
        self.assertIsNone(self.view.state.cursor)
        self.assertEqual((self.encode.call_count, self.draw.call_count), (3, 1))

    async def test_binned_readouts_overlay_cursor_and_plots_share_one_effective_pitch(self):
        self.stream.configure(adaptive=False)
        status = self.session.manager.get_status
        self.session.manager.get_status = lambda: replace(status(), binning=(2, 2))
        await self.controls.set_exposure(self.session, 7000)
        self.session.image.set_pitch(2.4)
        self.session.image.set_unit('um')
        self.session.image.reference = Reference(26.5, 20)
        result = self.publish(53).result
        await self.render()
        self.mouse(image_x=8, image_y=4)
        await self.render()
        live = self.view.live
        self.assertEqual(result.centroid_x, 31.5)
        self.assertEqual(live.values['centroid'].text, '(151.2, 112.8) µm')
        self.assertEqual(live.values['major'].text, f'{result.d4sigma_wx * 4.8:.2f} µm')
        self.assertEqual(live.alignment['dx'].text, 'Δx +24.0 µm')
        self.assertIn('ΔXY +24.0, +16.8 µm', live.image.content)
        self.assertEqual([w.text for w in live.cursor[:2]], ['38.4 µm', '19.2 µm'])
        self.assertEqual(live.cursor[-1].text, '53')
        self.assertEqual(self.draw.call_args.args[1].convert(50), 240)
        self.assertEqual(self.view.settings.pitch.value, 2.4)

    async def test_analysis_pause_preserves_view_but_moved_roi_and_takeover_reset_it(self):
        await self.controls.set_roi(self.session, 16, 12, 32, 24)
        self.publish()
        await self.render()
        self.mouse(revision=1, zoom=2, x=.5)
        await self.render()
        self.stream.configure(threshold=9)
        await self.render()
        self.assertFalse(self.view.live.image.source)
        self.publish()
        await self.render()
        self.assertEqual(self.view.state.image.bounds, (16, 0, 16, 12))
        scene = self.view.state.scene
        await self.controls.set_roi(self.session, 32, 12, 32, 24)
        self.publish()
        await self.render()
        self.mouse(scene=scene, revision=3, zoom=4)
        self.assertEqual(self.view.state.viewport, Viewport())
        self.mouse(revision=1, zoom=4)
        other = self.build_page()
        await self.click(other, 'Take over')
        self.mouse(revision=2, zoom=8)
        self.assertEqual(self.view.state.viewport.zoom, 4)
        self.assertEqual(other.view.state.viewport, Viewport())

    async def test_late_viewport_and_in_flight_crop_are_discarded(self):
        self.publish()
        await self.render()
        old = self.view.live.image.source
        for bad in (dict(zoom=99), dict(zoom=np.nan), dict(x=.6, zoom=2), dict(x=None)):
            self.mouse(revision=1, **bad)
        self.assertEqual(self.view.state.view_revision, 0)
        self.mouse(revision=1, zoom=2)
        gate = Gate()

        def delayed(*args):
            gate.wait()
            return encode_display_image(*args)

        self.encode.side_effect = delayed
        worker = asyncio.create_task(self.tick(self.browser))
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            self.mouse(revision=3, zoom=8)
            self.mouse(revision=2, zoom=4)
        finally:
            gate.release.set()
            await worker
        self.assertEqual(self.view.live.image.source, old)
        await self.render()
        self.assertEqual(self.view.state.image.bounds, (0, 0, 8, 6))
        self.assertEqual(self.view.live.image.props['frame']['revision'], 3)

    async def test_switch_and_return_between_ticks_removes_old_image_and_charts(self):
        self.publish()
        await self.render()
        self.assertTrue(self.view.live.image.visible)
        self.mouse(revision=1, zoom=2)
        b = await self.cameras.connect(self.b)
        await self.cameras.start(b)
        await self.cameras.start(self.session)
        self.publish(100)
        self.view.sync()
        self.assertEqual(self.view.state.viewport, Viewport())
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
            return DisplayImage('old', (64, 48, 64, 48), (0, 0, 64, 48))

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

    async def test_late_plot_cannot_return_after_analysis_error_and_recovery(self):
        self.stream.configure(adaptive=False, average=True)
        self.publish(50)
        await self.tick(self.browser)
        gate = Gate()

        def slow_plot(*args):
            gate.wait()
            return '<svg>old profile</svg>', '<svg>old histogram</svg>'

        self.draw.side_effect = slow_plot
        worker = asyncio.create_task(self.view.update_plots())
        try:
            self.assertTrue(await asyncio.to_thread(gate.entered.wait, 2))
            self.assertTrue(self.stream.report_analysis_error(self.stream.token, 'bad frame'))
            await self.tick(self.browser)
            self.assertFalse(self.view.live.image.visible)
            recovered = self.publish(90)
            await self.tick(self.browser)
        finally:
            gate.release.set()
            await worker
        self.assertEqual(self.view.live.values['peak'].text, '70')
        self.assertFalse(any(widget.content for widget in self.view.live.plots))
        self.assertIsNone(self.view.state.plot_key)
        self.draw.side_effect = None
        await self.view.update_plots()
        self.assertIs(self.draw.call_args.args[0], recovered.result)
        self.assertEqual(self.view.state.plots, 1)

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
