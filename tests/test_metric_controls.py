"""Analysis and display settings survive page changes, drafts do not."""

import json
from unittest.mock import AsyncMock, patch

import numpy as np
from nicegui import ui

from beam_profiler.application import ProfilerApplication
from beam_profiler.application_state import AnalysisProfile
from beam_profiler.display_preferences import DisplayPreferences
from tests.web_fixture import WebTest


class TestMetricControls(WebTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a, start=True)
        self.first = self.build_page()
        self.view = self.first.view
        self.settings = self.view.settings
        self.display = self.cameras.display

    async def restart(self, **kwargs):
        app = ProfilerApplication(runtime_dir=self.cameras.runtime_dir, **kwargs)
        self.addAsyncCleanup(app.shutdown)
        with patch.object(app.cameras.measurements.analysis, 'start'):
            await app.startup()
        return app

    async def test_committed_user_choices_survive_restart_without_experiment_data(self):
        self.settings.cmap.value = 'gray'
        self.view.live.mode.value = 'size'
        await self.blur(self.settings.font, 115)
        self.settings.metrics['gaussian'].value = True
        self.view.live.metric.value = '1/e²'
        self.settings.metrics['d4sigma'].value = False
        self.settings.metrics['fwhm'].value = False
        await self.blur(self.settings.pitch, 2.4)
        self.view.live.unit.value = 'mm'
        self.settings.integration.value = 'full'
        await self.blur(self.settings.analysis_width, 1024)
        self.settings.average.value = True
        await self.blur(self.settings.window, 25)
        await self.blur(self.view.live.threshold, 1500)
        self.assertEqual(self.publish().statistics.sample_count, 1)
        self.settings.window.value = 75  # No blur. A draft must not reach disk.
        await self.application._display_write
        saved = DisplayPreferences.read(self.application.display_path)
        self.assertEqual(saved.units, {self.session.identity: 'mm'})
        self.assertEqual(saved.profiles[self.session.identity], AnalysisProfile(1024, True, 25, False))
        await self.application.shutdown()
        self.assertNotIn('threshold', self.application.display_path.read_text(encoding='utf-8'))

        restarted = await self.restart()
        c = restarted.cameras
        self.assertEqual(c.active.image.display_unit, 'mm')
        self.assertEqual(c.active.image.pixel_size_um, 2.4)
        self.assertIsNone(c.active.image.reference)
        self.assertIsNone(c.active.dark_frame)
        self.assertEqual((c.display.cmap, c.display.overlay_mode, c.display.delta_font), ('gray', 'size', 115))
        self.assertEqual(c.display.metric, '1/e²')
        self.assertEqual(c.display.enabled_metrics(c.measurements.options.gaussian), ['1/e²'])
        options = c.measurements.options
        self.assertTrue(options.gaussian and options.average)
        self.assertEqual((options.window_size, options.adaptive, options.max_width), (25, False, 1024))
        self.assertEqual(options.threshold, 0)
        self.assertIsNone(c.measurements.statistics.snapshot())
        c.active.manager.publish(51)
        self.assertTrue(c.measurements.analysis.process_next())
        self.assertEqual(c.measurements.latest_analysis().statistics.sample_count, 1)
        await restarted.shutdown()

        demo = await self.restart(demo=True)
        self.assertEqual(demo.cameras.display.cmap, 'gray')
        self.assertEqual(demo.cameras.profile_for(None), AnalysisProfile())
        self.assertEqual(demo.cameras.demo_image.display_unit, 'px')
        self.assertEqual(demo.cameras.measurements.options.threshold, 12)

    async def test_standby_edits_apply_to_selected_source_before_first_frame(self):
        await self.blur(self.settings.pitch, 2.4)
        self.view.live.unit.value = 'mm'
        self.settings.average.value = True
        await self.blur(self.settings.window, 23)
        await self.cameras.stop(self.session)
        other = await self.cameras.connect(self.b)
        self.view.sync()
        self.view.bar.connected.value = other.number
        self.view.sync()
        self.assertFalse(self.settings.average.value)
        self.settings.integration.value = 'full'
        await self.blur(self.settings.analysis_width, 768)
        await self.blur(self.settings.pitch, 4.8)
        self.view.live.unit.value = 'µm'
        self.view.live.unit.value = 'px'
        self.assertIsNone(self.stream.analysis_job())
        await self.application.shutdown()
        restarted = await self.restart()
        c = restarted.cameras
        b, = c.sessions.values()
        self.assertIsNone(c.active)
        self.assertEqual(b.image.display_unit, 'px')
        self.assertEqual(b.image.profile, AnalysisProfile(max_width=768, adaptive=False))
        await c.start(b)
        stream = c.measurements
        self.assertEqual(stream.analysis_job()[2].max_width, 768)
        self.assertFalse(stream.analysis_job()[2].adaptive)
        a = await c.connect(c.devices[0], start=True)
        self.assertEqual(a.image.display_unit, 'mm')
        self.assertEqual(a.image.profile, AnalysisProfile(average=True, window_size=23))
        self.assertTrue(stream.options.average and stream.options.adaptive)
        await c.start(b)
        self.assertFalse(stream.options.average or stream.options.adaptive)

    async def test_malformed_preferences_recover_each_field_and_keep_one_metric(self):
        await self.application.shutdown()
        path = self.application.display_path
        data = dict(axes=False, cmap='bad', overlay_mode=[], delta_font=201, metric='1/e²',
                    d4sigma=False, fwhm=False, gaussian=False, units={self.a.stable_id: 'mm'},
                    profiles={self.a.stable_id: dict(max_width=True, adaptive=False, average=1,
                                                    window_size=-2), 'demo': 'bad'})
        path.write_text(json.dumps(data), encoding='utf-8')
        c = (await self.restart()).cameras
        self.assertEqual(c.display.enabled_metrics(c.measurements.options.gaussian), ['D4σ'])
        self.assertEqual(c.display.metric, 'D4σ')
        self.assertFalse(c.display.markers.axes)
        self.assertEqual((c.display.cmap, c.display.overlay_mode, c.display.delta_font),
                         ('inferno', 'position', 84))
        self.assertEqual(c.active.image.profile, AnalysisProfile(adaptive=False))
        self.assertEqual(c.active.image.display_unit, 'px')
        await c.set_pixel_pitch(c.active, 2.4)
        self.assertEqual(c.active.image.display_unit, 'mm')

    async def test_refresh_preserves_gaussian_and_disabled_options(self):
        self.settings.metrics['gaussian'].value = True
        self.view.live.metric.value = '1/e²'
        self.settings.metrics['fwhm'].value = False
        token = self.stream.token
        self.first.leave()
        refreshed = self.build_page()
        self.assertEqual(refreshed.view.live.metric.options, ['D4σ', '1/e²'])
        self.assertEqual(refreshed.view.live.metric.value, '1/e²')
        self.assertEqual(self.stream.token, token)

    async def test_input_drafts_survive_ticks_and_committed_values_survive_takeover(self):
        self.settings.integration.value = 'full'
        for name, value in (('analysis_width', 1024), ('font', 120), ('window', 25)):
            with self.subTest(setting=name):
                field = getattr(self.settings, name)
                field.value = value
                await self.tick(self.first)
                self.assertEqual(field.value, value)
                await self.blur(field, value)
                generation = self.stream.token
                await self.blur(field, value)
                self.assertEqual(self.stream.token, generation)
        self.assertEqual(self.stream.options.max_width, 1024)
        self.assertEqual(self.display.delta_font, 120)
        self.assertEqual(self.stream.options.window_size, 25)
        self.settings.window.value = 77
        second = self.build_page()
        await self.click(second, 'Take over')
        panel = second.view.settings
        self.assertEqual((panel.analysis_width.value, panel.font.value, panel.window.value),
                         (1024, 120, 25))

    async def test_unchanged_width_keeps_automatic_sizing_and_resize_preserves_a_draft(self):
        field, state = self.settings.width, self.view.state
        await self.blur(field, state.width)
        self.assertFalse(state.manual_size)
        with patch.object(self.view.client, 'run_javascript', new_callable=AsyncMock,
                          return_value=[1100, 700]) as measure:
            await self.view.measure_page()
            self.assertEqual((field.value, state.height), (1100, 700))
            field.value = 850
            measure.return_value = [1200, 750]
            await self.view.measure_page()
            self.assertEqual(field.value, 850)
            self.assertEqual((state.width, state.height), (1200, 750))
            await self.blur(field, 850)
            self.assertEqual(state.width, 850)
            self.assertTrue(state.manual_size)

    async def test_cropped_roi_preserves_analysis_limit_independently_for_each_camera(self):
        self.settings.integration.value = 'full'
        await self.blur(self.settings.analysis_width, 1024)
        other = await self.cameras.connect(self.b)
        await self.controls.set_roi(self.session, 24, 20, 32, 24)
        self.view.sync()
        self.assertEqual(self.settings.analysis_width.value, 1024)
        self.assertEqual(self.stream.analysis_job()[2].max_width, 1024)
        self.session.manager.publish()
        self.assertTrue(self.stream.analysis.process_next())
        self.assertEqual(self.stream.latest_analysis().result.frame.shape, (24, 32))
        await self.cameras.start(other)
        self.assertEqual(self.stream.analysis_job()[2].max_width, 512)
        self.assertTrue(self.stream.analysis_job()[2].adaptive)
        await self.cameras.start(self.session)
        await self.controls.reset_roi(self.session)
        self.assertEqual(self.stream.analysis_job()[2].max_width, 1024)
        self.assertFalse(self.stream.analysis_job()[2].adaptive)

    async def test_max_display_width_and_settings_panel_remain_page_local(self):
        await self.click(self.first, 'settings')
        self.assertTrue(self.settings.panel.visible)
        await self.blur(self.settings.width, 1200)
        self.assertTrue(self.view.state.manual_size)
        self.assertEqual(self.view.state.width, 1200)
        second = self.build_page()
        await self.click(second, 'Take over')
        self.assertFalse(second.view.settings.panel.visible)
        self.assertEqual(second.view.settings.width.value, 900)
        self.assertFalse(second.view.state.manual_size)

    async def test_stale_page_cannot_select_disabled_metric(self):
        old = self.view.on('metric')
        second = self.build_page()
        await self.click(second, 'Take over')
        second.view.settings.metrics['fwhm'].value = False
        self.assertIsNone(old())
        self.assertEqual(second.view.live.metric.options, ['D4σ'])
        self.assertEqual(second.view.live.metric.value, 'D4σ')
        self.assertEqual(self.display.metric, 'D4σ')

    async def test_last_metric_stays_checked_without_invalidating_results(self):
        for name, label in [('d4sigma', 'D4σ'), ('fwhm', 'FWHM'), ('gaussian', '1/e²')]:
            with self.subTest(last=name):
                boxes = self.settings.metrics
                boxes[name].value = True
                for other in boxes:
                    if other != name:
                        boxes[other].value = False
                token = self.stream.token
                boxes[name].value = False
                self.assertTrue(boxes[name].value)
                self.assertEqual(self.view.live.metric.options, [label])
                self.assertEqual(self.view.live.metric.value, label)
                self.assertEqual(self.display.metric, label)
                self.assertEqual(self.stream.token, token)
                with patch.object(ui, 'notify') as notify:
                    await self.tick(self.first)
                    notify.assert_called_once()

    async def test_takeover_preserves_metric_fallback_and_window_samples(self):
        self.settings.integration.value = 'full'
        self.settings.metrics['gaussian'].value = True
        self.view.live.metric.value = '1/e²'
        self.settings.metrics['gaussian'].value = False
        self.settings.average.value = True
        await self.blur(self.settings.window, 25)
        published = self.publish()
        self.settings.metrics['d4sigma'].value = False
        for i in range(3):
            browser = self.first if not i else self.build_page()
            if i:
                await self.click(browser, 'Take over')
            await self.tick(browser)
            view = browser.view
            self.assertFalse(view.settings.metrics['d4sigma'].value)
            self.assertFalse(view.settings.metrics['gaussian'].value)
            self.assertTrue(view.settings.average.value)
            self.assertEqual(view.live.metric.value, 'FWHM')
            self.assertEqual(view.live.names['major'].text, 'FWHM X')
            self.assertEqual(view.live.names['minor'].text, 'FWHM Y')
            self.assertEqual(view.live.average.text, 'AVG 1/25')
            self.assertIs(self.stream.latest_analysis(), published)
            self.assertEqual(published.statistics.sample_count, 1)

    async def set_depth(self, depth):
        await self.controls.set_pixel_format(self.session, f'Mono{depth}')
        self.view.sync()

    async def test_lower_bit_depth_keeps_absolute_threshold_in_worker_and_ui(self):
        self.settings.integration.value = 'full'
        self.settings.average.value = True
        threshold = self.view.live.threshold
        await self.set_depth(12)
        threshold.value = 1500
        self.view.sync()
        self.assertEqual(threshold.value, 1500)
        await self.blur(threshold, 1500)
        self.assertEqual(self.stream.analysis_job()[2].threshold, 1500)
        self.publish(2000)
        await self.set_depth(8)
        self.assertIsNone(self.stream.latest_analysis())
        self.assertIsNone(self.stream.statistics.snapshot())
        self.assertEqual(self.stream.analysis_job()[2].threshold, 1500)
        self.assertFalse(self.cameras.notifications)
        self.assertNotIn('max', threshold.props)
        self.assertEqual(threshold.value, 1500)
        frame = np.zeros((48, 64), dtype=np.float32)
        frame[2:4, 5:7] = 255

        def measure():
            self.session.manager._publish_frame(frame, {})
            self.assertTrue(self.stream.analysis.process_next())
            return self.stream.latest_analysis().result

        result = measure()
        self.assertEqual(result.d4sigma_wx, 0)
        self.assertEqual((result.peak_fluence, result.total_power, result.saturated_pixel_count),
                         (255, 4 * 255, 4))
        await self.blur(threshold, 255)
        result = measure()
        self.assertEqual((result.centroid_x, result.centroid_y), (5.5, 2.5))
        await self.blur(threshold, 1500)
        self.assertEqual(measure().d4sigma_wx, 0)
        await self.set_depth(12)
        frame[2:4, 5:7] = 1500
        self.assertEqual(measure().centroid_x, 5.5)
        self.assertEqual(threshold.value, 1500)

    async def test_above_range_threshold_survives_camera_switch_and_takeover(self):
        await self.set_depth(12)
        await self.blur(self.view.live.threshold, 1500)
        other = await self.cameras.connect(self.b, start=True)
        self.assertEqual(other.config.bit_depth, 8)
        self.view.sync()
        self.assertEqual(self.view.live.threshold.value, 1500)
        self.assertEqual(self.publish(255).result.integration.status, 'empty')
        page = self.build_page()
        await self.click(page, 'Take over')
        self.assertEqual(page.view.live.threshold.value, 1500)
        await self.cameras.start(self.session)
        page.view.sync()
        self.assertEqual(self.stream.analysis_job()[2].threshold, 1500)
        self.assertEqual(page.view.live.threshold.value, 1500)
        self.assertFalse(self.cameras.notifications)

    async def test_threshold_stays_absolute_when_in_range_and_on_empty_edit(self):
        threshold = self.view.live.threshold
        await self.blur(threshold, 42.5)
        for depth in (16, 8, 12):
            await self.set_depth(depth)
            self.assertNotIn('max', threshold.props)
            self.assertEqual(threshold.value, 42.5)
        await self.blur(threshold, None)
        self.assertEqual(threshold.value, 42.5)
        self.assertEqual(self.stream.options.threshold, 42.5)
        self.assertFalse(self.cameras.notifications)

    async def test_standby_does_not_truncate_a_high_bit_depth_threshold(self):
        await self.set_depth(12)
        await self.blur(self.view.live.threshold, 1500)
        await self.cameras.stop(self.session)
        self.view.sync()
        self.assertNotIn('max', self.view.live.threshold.props)
        self.settings.average.value = True
        await self.cameras.start(self.session)
        self.assertEqual(self.stream.options.threshold, 1500)
        self.assertFalse(self.cameras.notifications)
