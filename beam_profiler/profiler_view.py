"""One leased page. Input drafts, viewport geometry and rendering stay here."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import inspect
import math
import time

from nicegui import app, context, ui

from .application import ProfilerApplication
from .application_state import BeamMarkers, CameraSession, ImageState, Reference, valid_pixel_pitch
from .camera_operations import camera_log
from .camera_session import StartAfterConnectError
from .control import ControlLost, Lease
from .image_rendering import DisplayImage, Viewport, encode_display_image, overlay_font_size, render_overlay
from .plots import render_plots
from .presentation import (
    Units, _map_display_image_position_to_raw_frame_pixel, auto_exposure_notification,
    background_status, displayed_result, integration_badge_content,
    measurement_warning_badge_content, readout_choices, readouts, recent_window_warnings,
)
from .analysis_service import frame_conversion_warning
from .quick_save import Capture, SaveOptions
from .web_widgets import LiveWidgets, Settings, Toolbar


_IMAGE_INTERVAL = 1 / 20
_PLOT_INTERVAL = 1 / 20


@dataclass
class PageState:
    width: int = 900
    height: int = 700
    manual_size: bool = False
    cursor: tuple[int, int] | None = None
    image: DisplayImage | None = None
    viewport: Viewport = Viewport()
    view_revision: int = 0
    scene: int = 0
    seen: dict = field(default_factory=dict)
    image_key: tuple | None = None
    plot_key: tuple | None = None
    references: dict[str, tuple[tuple, Reference]] = field(default_factory=dict)
    captures: dict[str, Capture] = field(default_factory=dict)
    capture_id: int = 0
    started: float = field(default_factory=time.monotonic)
    ticks: int = 0
    plots: int = 0
    first_frame: int = 0
    acquisition: tuple | None = None

    @property
    def geometry(self):
        return self.image.geometry if self.image else None

    def remember_reference(self, publication, result) -> str | None:
        """Keep only scalar measurements while earlier JPEGs may still be visible."""
        if result is None or not result.integration.accepted:
            self.references.clear()
            return None
        token = publication.configuration_token
        key = '/'.join(map(str, (*token, *publication.frame_snapshot.token)))
        if key not in self.references:
            self.references[key] = token, Reference.measured(result)
            if len(self.references) > 32:
                self.references.pop(next(iter(self.references)))
        return key


def device_name(device) -> str:
    identity = device.stable_id
    if identity:
        return identity.split(':', 2)[2]
    if device.backend in ('usb', 'gentl'):
        return f'#{device.index}'
    return device.camera_name or f'#{device.index}'


def device_label(device, index: int) -> str:
    name = device_name(device)
    hint = ' (cached)' if device.identity_hint and device.stable_id else ''
    return f'#{index} [{device.backend}] {device.model} · {name}{hint}'


def session_label(session: CameraSession) -> str:
    device = session.device
    if session.unverified_handle:
        return f'{session.phase} · Unverified [{device.backend}]'
    return f'{session.phase} · {device_name(device)} · {device.model}'


class MainView:
    def __init__(self, application: ProfilerApplication, lease: Lease, header, content):
        self.application = application
        self.cameras = application.cameras
        self.stream = self.cameras.measurements
        self.lease = lease
        self.client = context.client
        self.state = PageState()
        self.bound: CameraSession | None = None
        self._invalid_image = ImageState()
        self.syncing = True
        with header:
            self.bar = Toolbar(self.cameras.demo, self.on)
        with content:
            self.settings = Settings(self)
            self.live = LiveWidgets(self)
            self.sync()
            self._empty()
            # Independent awaited callbacks keep a slow plot off the image path.
            self.plot_timer = ui.timer(_PLOT_INTERVAL, self.update_plots)
            self.image_timer = ui.timer(_IMAGE_INTERVAL, self._image_tick)
            self.timers = (self.image_timer, self.plot_timer, ui.timer(1.0, self.measure_page))

    def stop_rendering(self):
        self.state.captures.clear()
        for timer in self.timers:
            timer.cancel()

    @property
    def authorized(self):
        return self.cameras.control.owner is self.lease and not self.cameras.shutting_down

    @property
    def selected(self) -> CameraSession | None:
        if self.cameras.demo:
            return None
        return self.cameras.sessions.get(self.bar.connected.value)

    @property
    def target(self) -> CameraSession | None:
        if self.cameras.active:
            return self.cameras.active
        return next((s for s in self.cameras.sessions.values() if s.desired_active), self.selected)

    @property
    def image(self) -> ImageState:
        if self.cameras.demo:
            return self.cameras.demo_image
        return self.bound.image if self.bound else self._invalid_image

    @property
    def units(self) -> Units:
        return Units.for_camera(self.image, self.bound.config if self.bound else None)

    def on(self, action: str, *args):
        """Each handler captures this view's original lease, even after a later takeover."""
        def handle():
            if self.syncing or not self.authorized:
                return None
            try:
                request = self._dispatch(action, *args)
                if inspect.isawaitable(request):
                    return self._finish(request, action)
            except (ValueError, RuntimeError) as exc:
                self.cameras.notify(str(exc), 'warning')
            self.sync()
            return None
        return handle

    async def _finish(self, request, action):
        try:
            result = await request
            if action == 'quit':
                if result:
                    app.shutdown()
                return
            if action == 'connect' and self.authorized:
                self._sync_devices(prefer=result.number)
            elif action == 'quick_save':
                self.cameras.notify(f'Saved runtime/captures/{result.name}', 'positive')
            elif action == 'auto':
                self.cameras.notify(*auto_exposure_notification(result))
            elif action == 'capture':
                if result:
                    self.cameras.notify('Background captured', 'positive')
                else:
                    self.cameras.notify('Background was cleared, interrupted or timed out.', 'warning')
            elif action == 'refresh':
                count = len(self.cameras.devices)
                errors = ', '.join(f'{k}: {v}' for k, v in self.cameras.scan_errors.items())
                self.cameras.notify(errors or f'Found {count} camera(s)',
                                    'warning' if errors or not count else 'positive')
        except ControlLost:
            return
        except StartAfterConnectError as exc:
            if self.authorized:
                self._sync_devices(prefer=exc.session.number)
            self.cameras.notify(str(exc), 'negative')
        except Exception as exc:
            camera_log(f'{action} failed: {exc}')
            self.cameras.notify(f'{action.replace("_", " ").capitalize()} failed. {exc}', 'negative')
        finally:
            if self.authorized:
                self.sync()

    def _dispatch(self, action, *args):
        cameras, bar, lease = self.cameras, self.bar, self.lease
        cameras.control.check(lease)
        if action == 'quit':
            return self.application.shutdown(lease=lease)
        if action == 'settings':
            panel = self.settings.panel
            panel.set_visibility(not panel.visible)
            return
        if action == 'markers':
            markers = BeamMarkers(**{k: box.value for k, box in self.settings.markers.items()},
                                  integration_window=self.settings.show_integration_window.value)
            return self.application.set_markers(markers, lease=lease)
        if action == 'save_options':
            options = SaveOptions(**{k: box.value for k, box in self.settings.capture_options.items()})
            return self._save(options=options)
        if action == 'quick_save':
            return self._save(key=args[0] if args else None)
        if action == 'refresh':
            return cameras.refresh(lease=lease)
        if action == 'connect':
            listed = self.state.seen['devices']
            if bar.available.value is not None and listed is cameras.devices:
                return cameras.connect(listed[bar.available.value], start=True, lease=lease)
            raise ValueError('Select a camera from the refreshed list')
        if action == 'disconnect_all':
            return cameras.disconnect_all(lease=lease)
        if action in ('start', 'stop', 'reconnect', 'disconnect'):
            if self.selected is None:
                raise ValueError('Select a connected camera')
            return getattr(cameras, action)(self.selected, lease=lease)
        if self.bound is not self.target or (
                self.bound and self.bound.revision != self.state.seen.get('revision')
                and action not in ('clear_bg', 'clear_ref')):
            self.sync()
            return
        s, controls = self.bound, cameras.controls
        if action == 'pitch':
            value = self.settings.pitch.value
            if self.state.seen.pop('pitch', None) != value:
                return cameras.set_pixel_pitch(s, value, lease=lease)
            return
        if action in ('exposure', 'gain', 'auto', 'binning', 'set_roi', 'reset_roi',
                      'readout', 'pixel_format', 'capture', 'clear_bg'):
            if s is None:
                return
            if action == 'clear_bg':
                return controls.clear_background(s, lease=lease)
            if not s.ready:
                return
            if action in ('exposure', 'gain'):
                field = self.live.exposure if action == 'exposure' else self.settings.gain
                previous = s.config.status.exposure_us if action == 'exposure' else s.config.status.gain_value
                if args:
                    slider = self.live.exposure_slider if action == 'exposure' else self.settings.gain_slider
                    value = slider.requested_value(args[0])
                    if value is None:
                        return
                else:
                    if field.value is None or field.value == float(field.format % previous):
                        field.value = previous
                        return
                    # The two-decimal gain field can round past an exact SDK endpoint.
                    low, high = s.config.gain_limits if action == 'gain' else (field.min, field.max)
                    value = min(max(field.value, low), high)
                if value == previous:
                    field.value = previous
                    return
                write = controls.set_exposure if action == 'exposure' else controls.set_gain
                return write(s, value, lease=lease)
            if action == 'binning':
                factor = self.settings.binning.value
                if factor and s.config.status.binning != (factor, factor):
                    return controls.set_binning(s, factor, lease=lease)
                return
            if action == 'set_roi':
                return controls.set_roi(s, *(field.value for field in self.settings.roi), lease=lease)
            if action == 'pixel_format':
                value = self.settings.format.value
                if value and value != s.config.status.pixel_format:
                    return controls.set_pixel_format(s, value, lease=lease)
                return
            if action == 'readout':
                index = self.settings.readout.value
                if index is not None:
                    return controls.set_readout(s, s.config.readout_configs[index], lease=lease)
                return
            command = {'reset_roi': controls.reset_roi, 'auto': controls.auto_expose,
                       'capture': controls.capture_background}[action]
            return command(s, lease=lease)
        self._display_action(action, *args)

    async def _save(self, key=None, options=None):
        self.cameras._check(self.lease)
        saver = self.application.quick_save
        if options is not None:
            return await saver.configure(options)
        view = key if isinstance(key, dict) else None
        if view is not None:
            key = view.get('capture')
        capture = self.state.captures.get(key) if isinstance(key, str) else None
        if (not capture or capture.publication.configuration_token != self.stream.token
                or self.stream.latest_analysis() is None):
            raise ValueError('Displayed frame expired. Wait for the next image and try again.')
        if view is not None:
            # Wheel and drag already changed the canvas while its next JPEG
            # may still be in flight. Apply that exact crop to the decoded frame.
            viewport = Viewport(*(float(view[k]) for k in ('x', 'y', 'zoom')))
            capture = replace(capture, viewport=viewport)
        self.bar.quick.disable()
        try:
            return await saver.save(capture)
        finally:
            if self.authorized:
                self.bar.quick.set_enabled(bool(self.state.captures) and not saver.busy)

    def _display_action(self, action, *args):
        settings, live, display = self.settings, self.live, self.cameras.display
        options = self.stream.options
        if action == 'metric':
            if live.metric.value in display.enabled_metrics(options.gaussian):
                display.metric = live.metric.value
        elif action == 'compute':
            name, = args
            checked = settings.metrics[name].value
            if not any(c.value for c in settings.metrics.values()):
                self.cameras.notify('Keep at least one width metric enabled.', 'warning')
                return
            if name == 'gaussian':
                self.stream.configure(gaussian=checked)
            else:
                setattr(display, name, checked)
            enabled = display.enabled_metrics(self.stream.options.gaussian)
            if display.metric not in enabled:
                display.metric = enabled[0]
        elif action == 'integration':
            self.cameras.set_profile(self.bound, lease=self.lease, adaptive=settings.integration.value == 'adaptive')
        elif action == 'average':
            self.cameras.set_profile(self.bound, lease=self.lease, average=settings.average.value)
        elif action == 'reset_average':
            self.stream.invalidate()
        elif action in ('analysis_width', 'window', 'font', 'threshold'):
            control = {'analysis_width': settings.analysis_width, 'window': settings.window,
                       'font': settings.font, 'threshold': live.threshold}[action]
            value = control.value
            if self.state.seen.pop(action, None) == value:
                return
            if value is not None and math.isfinite(value):
                if action == 'font':
                    display.delta_font = min(200, max(12, int(value)))
                elif action == 'window':
                    self.cameras.set_profile(self.bound, lease=self.lease, window_size=int(value))
                elif action == 'analysis_width':
                    self.cameras.set_profile(self.bound, lease=self.lease, max_width=min(2048, max(128, int(value))))
                else:
                    self.stream.configure(threshold=float(value))
        elif action == 'unit':
            unit = 'um' if live.unit.value == 'µm' else live.unit.value
            self.cameras.set_unit(self.bound, unit, lease=self.lease)
        elif action == 'cmap':
            display.cmap = settings.cmap.value
        elif action == 'display_width':
            if settings.width.value is not None and settings.width.value != self.state.width:
                self.state.width = int(settings.width.value)
                self.state.height = int(self.state.width * .85)
                self.state.manual_size = True
            settings.width.value = self.state.width
        elif action == 'overlay_mode':
            display.overlay_mode = live.mode.value
        elif action == 'reference':
            # The browser identifies the decoded image. Never take measurement
            # values from the client or substitute the newest frame on a miss.
            if not args or not isinstance(args[0], str):
                return
            entry = self.state.references.get(args[0])
            if not entry or entry[0] != self.stream.token or self.stream.latest_analysis() is None:
                raise ValueError('Displayed frame expired. Set the reference again.')
            self.image.reference = entry[1]
        elif action == 'clear_ref':
            self.image.reference = None
            live.x.value = live.y.value = None
        elif action == 'manual_target':
            x, y = live.x.value, live.y.value
            if x is not None and y is not None:
                self.image.reference = Reference(x, y)
            else:
                # Invalidate the previous reference but leave the first draft
                # coordinate in place until the user enters the other one.
                self.image.reference = None
                self.state.seen['reference'] = None
                live.reference.props('color=primary')
        else:
            raise ValueError(f'Unknown action {action}')
        if action in ('metric', 'compute', 'integration', 'average', 'window', 'analysis_width',
                      'font', 'unit', 'cmap', 'overlay_mode'):
            self.application.display_changed(lease=self.lease)

    def _sync_devices(self, prefer=None):
        cameras, bar, seen = self.cameras, self.bar, self.state.seen
        if cameras.demo:
            return
        previous = seen.get('devices')
        if cameras.devices is not previous:
            pending = previous[bar.available.value] if previous and bar.available.value is not None else None
            choices = {i: device_label(d, i) for i, d in enumerate(cameras.devices)}
            matches = []
            if pending and pending.stable_id:
                matches = [i for i, d in enumerate(cameras.devices)
                           if d.matches_identity(pending.stable_id)]
            elif pending and pending.camera_name:
                matches = [i for i, d in enumerate(cameras.devices)
                           if d.backend == pending.backend and d.camera_name == pending.camera_name]
            bar.available.set_options(choices, value=matches[0] if len(matches) == 1 else None)
            seen['devices'] = cameras.devices
        connected = {s.number: session_label(s) for s in cameras.sessions.values()}
        if connected != bar.connected.options or prefer:
            number = prefer or bar.connected.value
            if number not in connected:
                number = cameras.active.number if cameras.active else next(iter(connected), None)
            bar.connected.set_options(connected, value=number)
        count = f'Connected ({cameras.held_count})'
        if bar.connected.label != count:
            bar.connected.set_label(count)
        bar.connected.set_enabled(bool(connected))
        pending = cameras.devices[bar.available.value] if bar.available.value is not None else None
        selected = self.selected
        failed_stop = any(s.phase == 'Stop failed' for s in cameras.sessions.values())
        bar.connect.set_enabled(not failed_stop and pending is not None
                                and cameras.conflicting_session(pending) is None)
        bar.start.set_enabled(bool(selected and selected.ready and selected is not cameras.active
                                   and not failed_stop))
        bar.stop.set_enabled(bool(selected and (selected.desired_active or selected.stop_required)))
        bar.retry.set_enabled(bool(selected and selected.identity and not selected.busy))
        bar.disconnect.set_enabled(selected is not None)
        bar.release.set_enabled(bool(connected))
        if failed_stop:
            status = 'Stop failed'
        elif cameras.active:
            status = f'Active · {device_name(cameras.active.device)}'
        elif selected:
            status = selected.phase
        else:
            status = 'Idle'
        bar.status.set_text(status)

    def _sync_hardware(self):
        target, live, panel = self.bound, self.live, self.settings
        seen = self.state.seen
        config = target.config if target else None
        ready = bool(target and target.ready and config)
        controls = target.manager.controls if ready else ()
        for control in [*panel.roi, panel.set_roi, panel.reset_roi]:
            control.set_enabled('roi' in controls)
        panel.binning.set_enabled('binning' in controls and any(
            (n, n) != config.status.binning for n in config.binning_factors))
        panel.readout.set_enabled('readout' in controls)
        live.exposure.set_enabled('exposure' in controls)
        panel.gain.set_enabled('gain' in controls)
        live.exposure_slider.set_enabled(live.exposure.enabled)
        panel.gain_slider.set_enabled(panel.gain.enabled)
        panel.format.set_enabled('format' in controls and target.device.backend != 'photometrics')
        live.auto.set_enabled('auto_exposure' in controls and self.stream.active is target)
        live.capture.set_enabled(ready and self.stream.active is target)
        live.clear_bg.set_enabled(bool(target and (target.background_cancel or self.image.background)))
        live.background.set_text(background_status(target))
        for control in (live.x, live.y, live.clear, panel.pitch):
            control.set_enabled(bool(config or self.cameras.demo))
        if 'bound' in seen and seen.get('bound') is target and seen.get('revision') == (target.revision if target else None):
            return
        seen.update(bound=target, revision=target.revision if target else None)
        for key in ('reference', 'pitch', 'unit'):
            seen.pop(key, None)
        panel.limits.set_visibility(config is not None)
        if not config:
            panel.format.set_options([], value=None)
            panel.binning.set_options({}, value=None)
            panel.readout.set_visibility(False)
            live.limits.set_text('')
            panel.gain.set_label('Gain')
            panel.gain_range.set_text('')
            panel.sensor.set_text('')
            for control in [*panel.roi, live.exposure, panel.gain]:
                control.value = None
            live.exposure_slider.configure(live.exposure, None)
            panel.gain_slider.configure(panel.gain, None)
            return
        st = config.status
        # Number.sanitize clamps on blur, even when the user did not edit.
        # Optional limits must never turn focus changes into camera writes.
        low, high = config.exposure_limits
        low, high = min(low, st.exposure_us), max(high, st.exposure_us)
        live.exposure.min, live.exposure.max = low, high
        live.exposure.value = st.exposure_us if st.exposure_known else None
        live.exposure.update()
        live.exposure_slider.configure(live.exposure, target, unit='µs')
        live.limits.set_text(f'{low:.0f}–{high:.0f} µs' if st.exposure_known else 'Exposure unavailable')
        gain, info = panel.gain, config.gain_info
        gain_limits = config.gain_limits
        indexed = st.backend == 'photometrics'
        slider_step = 1 if indexed else info.get('step', 0.1)
        unit = info.get('unit', '')
        label = f'Gain ({unit})' if unit else 'Gain'
        gain.set_label('Gain Index' if indexed else label)
        # Native number inputs validate every displayed value against min + n * step.
        gain.format, gain.precision = ('%d', 0) if indexed else ('%.2f', 2)
        gain.props['step'] = 10 ** -gain.precision
        gain.min, gain.max = (round(limit, gain.precision) for limit in gain_limits)
        gain.value = st.gain_value if st.gain_known else None
        gain.update()
        gain_range = f'{gain.min:g}–{gain.max:g} {unit}'.strip()
        panel.gain_range.set_text(gain_range if st.gain_known else 'Unavailable')
        panel.gain_slider.configure(gain, target, step=slider_step, unit=unit, limits=gain_limits)
        bx, by = st.binning
        factors = {n: f'{n}×{n}' for n in config.binning_factors}
        current = None
        if st.backend != 'usb':
            current = bx if bx == by else 0
            factors[current] = f'{bx}×{by}'
        panel.binning.set_options(factors, value=current)
        x, y, w, h = config.roi
        for field, value in zip(panel.roi, (x + w // 2, y + h // 2, w, h)):
            field.value = value
        panel.sensor.set_text(('Video frame: %sx%s' if st.backend == 'usb' else 'Sensor: %sx%s')
                              % config.sensor_size)
        formats = [item['symbolic'] for item in config.formats]
        if st.pixel_format not in formats:
            formats.append(st.pixel_format)
        panel.format.set_options(formats, value=st.pixel_format)
        choices, current = readout_choices(config)
        panel.readout.set_visibility(bool(choices))
        panel.readout.set_options(choices, value=current)

    def sync(self):
        """Only changed committed values replace input drafts."""
        self.syncing = True
        try:
            self._sync_devices()
            self.bound = self.target
            self._sync_hardware()
            # Analysis changes may blank the image without starting a new
            # acquisition. Keep the viewport until the source or ROI changes.
            active = self.stream.active
            config = active.config if active else None
            scene = (self.stream.token[:2], (config.output_roi, config.sensor_mapping) if config else None)
            if self.state.seen.get('scene') != scene:
                self.state.seen['scene'] = scene
                self.state.viewport = Viewport()
                self.state.cursor = None
            # A fast A -> B -> A switch can occur entirely between UI ticks.
            # Clear the previous acquisition before waiting for a new JPEG.
            if self.state.image_key and self.state.image_key[0] != self.stream.token:
                self._empty()
            seen, panel, live = self.state.seen, self.settings, self.live
            if panel.pitch.label != self.image.pitch_source:
                panel.pitch.set_label(self.image.pitch_source)
            options, display = self.stream.options, self.cameras.display
            profile = options if active or self.cameras.demo else self.cameras.profile_for(self.bound)
            panel.integration.value = 'adaptive' if profile.adaptive else 'full'
            panel.analysis_width.set_enabled(not profile.adaptive)
            panel.show_integration_window.set_visibility(profile.adaptive)
            panel.show_integration_window.value = display.markers.integration_window
            for key, field in panel.markers.items():
                field.value = getattr(display.markers, key)
            panel.average.value = profile.average
            for key, field in panel.metrics.items():
                field.value = options.gaussian if key == 'gaussian' else getattr(display, key)
            metrics = display.enabled_metrics(options.gaussian)
            if metrics != live.metric.options or live.metric.value != display.metric:
                live.metric.set_options(metrics, value=display.metric)
            for key, field, value in (
                ('pitch', panel.pitch, self.image.pixel_size_um),
                ('analysis_width', panel.analysis_width, profile.max_width),
                ('threshold', live.threshold, options.threshold),
                ('window', panel.window, profile.window_size),
                ('font', panel.font, display.delta_font),
            ):
                if key not in seen or seen[key] != value:
                    field.value = seen[key] = value
            units = self.units
            if units != seen.get('unit'):
                live.unit.set_options(['px', 'µm', 'mm'] if valid_pixel_pitch(units.pitch) else ['px'],
                                      value=units.label)
                seen['unit'] = units
            ref = self.image.reference
            if 'reference' not in seen or seen['reference'] != ref:
                live.reference.props('color=secondary' if ref else 'color=primary')
                live.x.value = ref.centroid_x if ref and ref.manual else None
                live.y.value = ref.centroid_y if ref and ref.manual else None
                seen['reference'] = ref
        finally:
            self.syncing = False

    def _status(self, waiting=False):
        camera = self.bound
        if self.cameras.demo:
            detail = 'Demo · synthetic data · 1280×1024'
        elif camera is None:
            detail = self.cameras.startup_error or 'Idle · No camera connected'
        elif camera.unverified_handle:
            detail = f'{session_label(camera)} · Requested {device_name(camera.device)}'
        else:
            d = camera.device
            detail = f'{camera.phase} · [{d.backend}] {d.model} · {device_name(d)}'
            if camera.config:
                s = camera.config.status
                detail += f' · {s.width}×{s.height} · {s.pixel_format} · {s.transport}'
                if s.binning != (1, 1) or s.decimation != (1, 1):
                    for name, factors in (('Binning', s.binning), ('Decimation', s.decimation)):
                        if factors != (1, 1):
                            detail += f' · {name} {factors[0]}×{factors[1]}'
                    pitch = self.units.pitch
                    detail += f' · {pitch:g} µm/px' if pitch else ' · px only'
                if any(s.reverse):
                    detail += ' · Reverse ' + ''.join(axis for axis, on in zip('XY', s.reverse) if on)
        if self.stream.error:
            detail += ' · Analysis failed. Retrying on new frames.'
        if self.cameras.scan_errors:
            detail += ' · Scan warning: ' + ', '.join(self.cameras.scan_errors)
        failures = [s for s in self.cameras.sessions.values() if s.error]
        if failures:
            fault = self.selected if self.selected in failures else failures[0]
            if fault is not camera:
                detail += ' · ' + session_label(fault)
            detail += ' · ' + fault.error
        if waiting:
            detail += ' · No live measurements'
        self.live.status.set_text(detail)

    def _fps(self, publication):
        state, live = self.state, self.live
        now = time.monotonic()
        if state.acquisition != self.stream.token[:2]:
            state.acquisition = self.stream.token[:2]
            state.ticks = state.first_frame = state.plots = 0
            state.started = now
            live.fps.set_text('Cam: --')
            live.plot_fps.set_text('Plot: --')
        state.ticks += 1
        elapsed = now - state.started
        if elapsed >= 1:
            last = publication.frame_snapshot.sequence if publication else 0
            count = last - state.first_frame if last and state.first_frame else 0
            live.fps.set_text(f'Cam: {count/elapsed:.1f} fps' if publication else 'Cam: --')
            live.ui_fps.set_text(f'UI: {state.ticks/elapsed:.1f}')
            live.plot_fps.set_text(f'Plot: {state.plots/elapsed:.1f}' if publication else 'Plot: --')
            state.first_frame = last
            state.started, state.ticks, state.plots = now, 0, 0
        elif publication and not state.first_frame:
            state.first_frame = publication.frame_snapshot.sequence

    async def measure_page(self):
        if not self.authorized or self.state.manual_size:
            return
        try:
            size = await self.client.run_javascript(
                '(() => { const box = document.querySelector(".q-splitter__before");'
                'return box ? [box.getBoundingClientRect().width * 0.95, innerHeight - 138] : null })()',
                timeout=3.0)
        except TimeoutError:
            return
        if size and self.authorized and not self.state.manual_size:
            width, height = size
            # A resize can arrive while the user is typing a new limit.
            editing = self.settings.width.value != self.state.width
            self.state.width = max(200, min(4000, int(width)))
            self.state.height = max(200, min(4000, int(height)))
            if not editing:
                self.settings.width.value = self.state.width

    def mouse(self, event):
        args, state = event.args, self.state
        if (not self.authorized or not state.image_key or state.image_key[0] != self.stream.token
                or not isinstance(args, dict) or args.get('scene') != state.scene):
            return
        revision = args.get('revision')
        if type(revision) is not int or revision < state.view_revision:
            return
        if revision > state.view_revision:
            try:
                state.viewport = Viewport(*(float(args[k]) for k in ('x', 'y', 'zoom')))
            except (KeyError, ValueError, TypeError, OverflowError):
                return
            state.view_revision = revision
        state.cursor = None
        if args.get('mouse_event_type') == 'mousemove':
            # The client reports the pointer in the full, unzoomed display
            # space, including during the local preview of a pending crop.
            w, h, fw, fh = state.geometry
            state.cursor = _map_display_image_position_to_raw_frame_pixel(
                args.get('image_x'), args.get('image_y'), args.get('width', w), args.get('height', h), fw, fh)

    def _warnings(self, publication):
        config = self.bound.config if self.bound else None
        integration = integration_badge_content(publication.result if publication else None)
        if self.state.seen.get('integration') != integration:
            self.state.seen['integration'] = integration
            label, shade, tip = integration
            self.live.integration.set_text(label)
            ink = 'black' if shade == 'warning' else 'white'
            self.live.integration.props(f'color={shade} text-color={ink}')
            self.live.integration_tip.set_text(tip)
        skipped, summary = recent_window_warnings(publication.recent_windows if publication else ())
        self.live.skipped.set_text(skipped)
        self.live.skipped_tip.set_text(summary)
        warnings = measurement_warning_badge_content(
            publication.result if publication else None, config.output_roi if config else None,
            config.sensor_size if config else None)
        color = frame_conversion_warning(publication.frame_snapshot.metadata if publication else {})
        if self.state.seen.get('warnings') == (warnings, color):
            return
        self.state.seen['warnings'] = warnings, color
        for badge, tip, (text, shade, help_text) in zip(
                (self.live.sat, self.live.edge), self.live.tips, warnings):
            badge.set_text(text)
            badge.props(f'color={shade}')
            tip.set_text(help_text)
        self.live.color.set_visibility(bool(color))
        self.live.tips[2].set_text(color)

    def _present(self, publication):
        live, options = self.live, self.stream.options
        display = self.cameras.display
        self._status(waiting=publication is None)
        self._warnings(publication)
        live.average.set_visibility(options.average)
        if options.average:
            stats = publication.statistics if publication else None
            live.average.set_text(f'AVG {stats.sample_count if stats else 0}/{options.window_size}')
        result = displayed_result(publication) if publication else None
        reference = self.state.remember_reference(publication, result)
        live.reference.set_enabled(reference is not None)
        fields = readouts(result, display.metric, options.gaussian, self.units,
                          self.image.reference, display.overlay_mode)
        labels = {}
        for widgets, texts in ((live.names, fields.names), (live.values, fields.values),
                               (live.alignment, fields.alignment)):
            for key, text in texts.items():
                label = widgets[key]
                label.text = text
                labels[label.html_id] = text
        frame = publication.frame_snapshot.frame if publication else None
        for label, value in zip(live.cursor, self.units.cursor(frame, self.state.cursor)):
            label.set_text(value)
        markers = display.markers
        if not options.adaptive and markers.integration_window:
            markers = replace(markers, integration_window=False)
        svg = ''
        if result:
            geometry = self.state.geometry
            font = overlay_font_size(display.delta_font, fields.overlay, *geometry[:2])
            svg = render_overlay(
                result, geometry, self.image.reference, fields.overlay, font, metric=display.metric,
                markers=markers)
        state = self.state
        key = self._remember_capture(publication, markers)
        self.bar.quick.set_enabled(key is not None and not self.application.quick_save.busy)
        live.image.present(state.image, svg, state.scene, state.view_revision, state.viewport,
                           labels, reference, key)

    def _remember_capture(self, publication, markers: BeamMarkers):
        state = self.state
        if publication is None:
            state.captures.clear()
            return None
        camera, display = self.stream.active, self.cameras.display
        units, reference, background = self.units, self.image.reference, background_status(camera)
        # A cursor/status update during a long exposure must not cause a new
        # JPEG decode or evict the image the user can still see.
        view = (state.image_key, units, reference, display.metric, display.overlay_mode, background, markers)
        if state.captures and state.seen.get('capture') == view:
            return str(state.capture_id)
        job = self.stream.analysis_job()
        if job is None or job[1] != publication.configuration_token:
            return None
        state.seen['capture'] = view
        state.capture_id += 1
        key = str(state.capture_id)
        state.captures[key] = Capture(
            publication, job[2], camera.config if camera else None, camera.identity if camera else None,
            units, reference, state.viewport, display.cmap, display.metric, display.overlay_mode, background,
            markers=markers)
        # Keep only a short decode backlog. Frames are shared, never copied.
        limit = min(8, max(2, 128 * 1024**2 // publication.frame_snapshot.frame.nbytes))
        while len(state.captures) > limit:
            state.captures.pop(next(iter(state.captures)))
        return key

    def _empty(self):
        state, live = self.state, self.live
        if state.image is not None:
            # Ignore late pointer events and decodes, including those queued
            # before a short pause on the same camera.
            state.scene += 1
            state.view_revision = 0
        state.image_key = state.plot_key = None
        state.cursor = state.image = None
        live.image.set_visibility(False)
        live.empty.set_visibility(True)
        for plot in live.plots:
            plot.set_content('')
        if self.cameras.demo or self.cameras.active:
            title, hint = 'Waiting for a live frame', 'Measurements will appear with the next analysis.'
        elif self.bound:
            title = self.bound.phase
            hint = ('Select a connected camera and click Start.' if title == 'Standby'
                    else self.bound.error or 'Waiting for the camera.')
        else:
            title, hint = 'Idle', 'Select an available camera and click Connect.'
        live.title.set_text(title)
        live.hint.set_text(hint)
        self._present(None)

    def _image_key(self, publication):
        return (publication.configuration_token, publication.frame_snapshot.token,
                self.state.width, self.state.height, self.cameras.display.cmap,
                self.state.scene, self.state.view_revision)

    async def _image_tick(self):
        if not self.authorized:
            return
        # Near 20 Hz a tick can precede a new analysis by just a few ms.
        # Retry once without counting a UI update. Still refresh controls
        # on the next tick even when a long exposure produces no new frame.
        if self.image_timer.interval == _IMAGE_INTERVAL:
            latest = self.stream.latest_analysis()
            if latest and self._image_key(latest) == self.state.image_key:
                self.image_timer.interval = .01
                return
        self.image_timer.interval = _IMAGE_INTERVAL
        await self.update_loop()

    async def update_loop(self):
        if not self.authorized:
            return
        self.sync()
        for text, kind in self.cameras.take_notifications(self.lease):
            ui.notify(text, type=kind)
        publication = self.stream.latest_analysis()
        self._fps(publication)
        if publication is None:
            self._empty()
            return
        key = self._image_key(publication)
        if key != self.state.image_key:
            image = await asyncio.to_thread(encode_display_image, publication.frame_snapshot.frame,
                                            self.state.width, self.state.height, self.cameras.display.cmap,
                                            self.state.viewport, publication.result.peak_fluence)
            if (not self.authorized or self.stream.token != publication.configuration_token
                    or self.stream.latest_analysis() is None or key != self._image_key(publication)):
                return
            if self.state.geometry != image.geometry:
                self.state.cursor = None
            self.state.image = image
            self.state.image_key = key
            self.live.image.set_visibility(True)
            self.live.empty.set_visibility(False)
        self._present(publication)

    async def update_plots(self):
        if not self.authorized:
            return
        publication = self.stream.latest_analysis()
        if (publication is None or self.bound is not self.target or not self.state.image_key
                or self.state.image_key[0] != publication.configuration_token):
            self.plot_timer.interval = _PLOT_INTERVAL
            return
        units = self.units
        key = (publication.configuration_token, publication.frame_snapshot.token, units)
        if key == self.state.plot_key:
            # At camera rates close to 20 Hz the timer may run just before
            # publication. Check again soon without redrawing the same frame.
            self.plot_timer.interval = .01
            return
        self.plot_timer.interval = _PLOT_INTERVAL
        # Analysis can fail, clear the page and recover with the same settings
        # while the previous frame's histogram is still being drawn.
        scene = self.state.scene
        plots = await asyncio.to_thread(render_plots, publication.result, units)
        if (not self.authorized or self.state.scene != scene
                or self.stream.token != publication.configuration_token
                or self.stream.latest_analysis() is None or self.units != units
                or not self.state.image_key or self.state.image_key[0] != publication.configuration_token):
            return
        for widget, svg in zip(self.live.plots, plots):
            widget.set_content(svg)
        self.state.plot_key = key
        self.state.plots += 1
