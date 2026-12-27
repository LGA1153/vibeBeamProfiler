"""A capture belongs to the decoded frame, even while acquisition advances."""

import asyncio
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Ellipse, Rectangle
import numpy as np

from beam_profiler.application_state import Reference
from beam_profiler.quick_save import SaveOptions, save_capture
from tests.test_beam_analysis import synthetic_gaussian
from tests.fake_camera import Gate
from tests.web_fixture import WebTest


class TestQuickSave(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a, start=True)
        self.browser = self.build_page()
        self.view = self.browser.view
        self.saver = self.application.quick_save

    @property
    def key(self):
        return self.view.live.image.props['frame']['capture']

    async def show(self, value):
        shot = self.publish(value)
        await self.tick(self.browser)
        return shot

    async def test_png_keeps_the_displayed_markers_when_switches_change_between_frames(self):
        image = (200 * synthetic_gaussian(3, 2, 18, shape=(48, 64))).astype(np.float32)
        self.session.manager._publish_frame(image, {})
        self.assertTrue(self.stream.analysis.process_next())
        await self.tick(self.browser)
        await self.click(self.browser, 'Set Ref')
        await self.tick(self.browser)
        settings = self.view.settings
        keys = [self.key]
        for box in (settings.markers['axes'], settings.markers['centroid'],
                    settings.markers['ellipse'], settings.show_integration_window):
            box.value = not box.value
            await self.tick(self.browser)
            keys.append(self.key)
        self.assertEqual(len(set(keys)), len(keys))
        first, _, ellipse_only, hidden, window_only = keys
        settings.show_integration_window.value = False
        settings.markers['axes'].value = True
        await self.tick(self.browser)
        axes_only = self.key
        await self.saver.configure(SaveOptions(gaussian=False, plots=False))

        # Inspect the PNG artists before the renderer clears the figure.
        drawn = []
        print_png = FigureCanvasAgg.print_png

        def record(canvas, *args, **kwargs):
            fig = canvas.figure
            ax = fig.axes[0]
            drawn.append(dict(
                windows=[p.get_bbox().bounds for p in ax.patches if isinstance(p, Rectangle)],
                ellipses=sum(isinstance(p, Ellipse) for p in ax.patches),
                centers=sum(line.get_marker() == 'o' for line in ax.lines),
                axes=sum(line.get_linestyle() == '--' for line in ax.lines),
                delta=any('ΔXY' in text.get_text() for text in ax.texts),
                labels=[text.get_text() for text in fig.texts],
            ))
            return print_png(canvas, *args, **kwargs)

        with patch.object(FigureCanvasAgg, 'print_png', record):
            for key in (first, ellipse_only, hidden, window_only, axes_only):
                await self.view.on('quick_save', dict(capture=key, x=.25, y=.25, zoom=2))()
        self.assertEqual(len(drawn), 5)
        self.assertEqual([row['ellipses'] for row in drawn], [2, 2, 0, 0, 0])
        self.assertEqual([row['centers'] for row in drawn], [2, 0, 0, 0, 0])
        self.assertEqual([row['axes'] for row in drawn], [4, 0, 0, 0, 4])
        x, y, w, h = self.stream.latest_analysis().result.integration.box
        self.assertEqual([row['windows'] for row in drawn], [[], [], [], [(x-.5, y-.5, w, h)], []])
        for row in drawn:
            self.assertTrue(row['delta'])
            self.assertIn('Centroid  X, Y', row['labels'])
            self.assertIn('D4σ  major × minor', row['labels'])

    async def test_alignment_gates_manual_target_independently_of_beam_markers(self):
        self.stream.configure(adaptive=False)
        self.session.image.reference = Reference(30, 20)
        for box in self.view.settings.markers.values():
            box.value = False
        await self.show(20)
        capture = self.view.state.captures[self.key]
        for alignment in (True, False):
            options = SaveOptions(gaussian=False, plots=False, alignment=alignment)
            path = await asyncio.to_thread(save_capture, self.saver.folder, capture, options, datetime.now())
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            magenta = cv2.inRange(image[:, :1200], (230, 0, 230), (255, 20, 255))
            self.assertEqual(cv2.countNonZero(magenta) > 0, alignment)

    async def test_fit_on_demand_and_optional_files_use_decoded_frame(self):
        self.assertFalse(self.view.bar.quick.enabled)
        self.stream.configure(adaptive=False, average=True)
        self.publish(7)
        y, x = np.mgrid[:48, :64]
        image = (171 * np.exp(-.5 * (((x - 32) / 5)**2 + ((y - 24) / 4)**2))).astype(np.float32)
        self.session.manager._publish_frame(image, {'frame_num': 51})
        self.assertTrue(self.stream.analysis.process_next())
        await self.tick(self.browser)
        key = self.key
        self.assertTrue(self.view.bar.quick.enabled)
        await self.saver.configure(SaveOptions(raw=True, metadata=True))
        self.assertEqual(SaveOptions.read(self.saver.path), self.saver.options)
        latest = await self.show(42)
        self.assertNotEqual(key, self.key)
        await self.view.on('quick_save', key)()
        path, = self.saver.folder.glob('*.png')
        self.assertEqual(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR).shape, (1080, 1920, 3))
        np.testing.assert_array_equal(np.load(path.with_suffix('.npy')), image)
        meta = json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(meta['frame']['metadata']['frame_num'], 51)
        self.assertEqual(meta['identity'], self.session.identity)
        self.assertEqual(meta['average_px_rad']['sample_count'], 2)
        self.assertEqual(meta['single_frame_px_rad']['peak_fluence'], 171)
        self.assertGreater(meta['single_frame_px_rad']['gauss_r2'], .99)
        self.assertTrue(meta['gaussian_valid'])
        self.assertTrue(meta['save_options']['raw'])
        self.assertFalse(meta['analysis']['live_gaussian'])
        self.assertFalse(self.stream.options.gaussian)
        self.assertIs(self.stream.latest_analysis(), latest)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)
        self.assertTrue(self.view.bar.quick.enabled)

    async def test_slow_camera_keeps_same_key_and_saves_the_current_pan_without_a_new_frame(self):
        await self.show(8)
        key = self.key
        for _ in range(10):
            await self.tick(self.browser)
        self.assertEqual(self.key, key)
        self.assertEqual(len(self.view.state.captures), 1)
        await self.saver.configure(SaveOptions(gaussian=False, metadata=True))
        canvas = dict(capture=key, x='0.2', y='0.375', zoom='4')
        with patch('beam_profiler.quick_save.analyze_snapshot') as analyze:
            await self.view.on('quick_save', canvas)()
            analyze.assert_not_called()
        path, = self.saver.folder.glob('*.png')
        self.assertFalse(path.with_suffix('.npy').exists())
        meta = json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(meta['view']['viewport'], dict(x=.2, y=.375, zoom=4))
        self.assertFalse(meta['gaussian_requested'])
        self.assertEqual(self.view.state.captures[key].viewport.zoom, 1)
        await self.view.on('quick_save', dict(canvas, zoom='inf'))()
        self.assertIn('Invalid viewport', self.cameras.notifications[-1][0])
        self.assertEqual(list(self.saver.folder.glob('*.png')), [path])

    async def test_raw_only_and_live_fit_need_no_extra_analysis(self):
        self.stream.configure(gaussian=True)
        shot = await self.show(0)
        self.assertTrue(self.view.state.captures[self.key].settings.gaussian)
        await self.saver.configure(SaveOptions(raw=True))
        with patch('beam_profiler.quick_save.analyze_snapshot') as analyze:
            await self.view.on('quick_save', self.key)()
            analyze.assert_not_called()
        path, = self.saver.folder.glob('*.png')
        self.assertFalse(path.with_suffix('.json').exists())
        np.testing.assert_array_equal(np.load(path.with_suffix('.npy')), shot.frame_snapshot.frame)

    async def test_no_signal_can_be_saved_but_expired_and_stale_requests_cannot(self):
        await self.show(0)
        key = self.key
        self.assertFalse(self.view.live.reference.enabled)
        await self.view.on('quick_save', key)()
        paths = list(self.saver.folder.iterdir())
        self.assertEqual([p.suffix for p in paths], ['.png'])
        self.stream.configure(threshold=19)
        await self.view.on('quick_save', key)()
        self.assertIn('expired', self.cameras.notifications[-1][0])
        await self.show(3)
        key = self.key
        queued = self.view.on('quick_save', key)()
        new = self.build_page()
        await self.click(new, 'Take over')
        await queued
        self.assertFalse(self.view.state.captures)
        self.assertIsNone(self.view.on('quick_save', key)())
        self.assertEqual(list(self.saver.folder.iterdir()), paths)

    async def test_stopped_source_clears_pixels_and_failed_output_never_replaces_existing(self):
        await self.show(0)
        shot = self.view.state.captures[self.key]
        at = datetime(2026, 1, 1)
        folder = self.saver.folder
        folder.mkdir()
        existing = folder / 'Beam_20260101_000000_000000.png'
        existing.write_bytes(b'previous')
        with patch('beam_profiler.capture_rendering.render_capture',
                   side_effect=lambda path, *_: path.write_bytes(b'new')), \
                patch('beam_profiler.quick_save.np.save', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                save_capture(folder, shot, SaveOptions(raw=True), at)
            self.assertEqual(list(folder.iterdir()), [existing])
            other = save_capture(folder, shot, SaveOptions(), at)
            self.assertEqual(other.read_bytes(), b'new')
            self.assertEqual(existing.read_bytes(), b'previous')
        await self.cameras.stop(self.session)
        await self.tick(self.browser)
        self.assertFalse(self.view.bar.quick.enabled)
        self.assertFalse(self.view.state.captures)

    async def test_save_worker_never_holds_camera_lock(self):
        await self.show(7)
        gate = Gate()

        def slow_save(*_):
            gate.wait()
            return Path('saved.png')

        with patch('beam_profiler.quick_save.save_capture', slow_save):
            save = asyncio.create_task(self.view.on('quick_save', self.key)())
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
                self.assertFalse(self.view.bar.quick.enabled)
                await asyncio.wait_for(self.cameras.stop(self.session), 2)
                self.assertFalse(self.bus.streaming)
            finally:
                gate.release.set()
                await save

    async def test_concurrent_processes_cannot_overwrite_a_capture_at_the_same_timestamp(self):
        await self.show(0)
        shot = self.view.state.captures[self.key]
        stamp = datetime(2026, 12, 25)
        gate = Gate()

        def render(path, *_):
            gate.wait()
            path.write_bytes(b'slow writer')

        with patch('beam_profiler.capture_rendering.render_capture', render):
            pending = asyncio.create_task(asyncio.to_thread(
                save_capture, self.saver.folder, shot, SaveOptions(), stamp))
            try:
                self.assertTrue(await asyncio.to_thread(gate.entered.wait, 3))
                with patch('beam_profiler.capture_rendering.render_capture',
                           side_effect=lambda path, *_: path.write_bytes(b'fast writer')):
                    fast = save_capture(self.saver.folder, shot, SaveOptions(), stamp)
            finally:
                gate.release.set()
                slow = await pending
        self.assertNotEqual(fast, slow)
        self.assertEqual(fast.read_bytes(), b'fast writer')
        self.assertEqual(slow.read_bytes(), b'slow writer')
        self.assertCountEqual(self.saver.folder.iterdir(), (fast, slow))

    async def test_settings_validate_types_and_do_not_touch_camera_preferences(self):
        original = self.cameras.preferences_path.read_bytes()
        self.saver.path.write_text('{"metadata": "false", "raw": true, "unknown": 5}')
        self.assertEqual(SaveOptions.read(self.saver.path), SaveOptions(raw=True))
        await self.saver.configure(replace(self.saver.options, gaussian=False))
        self.assertFalse(SaveOptions.read(self.saver.path).gaussian)
        self.assertEqual(self.cameras.preferences_path.read_bytes(), original)
