"""NiceGUI widgets for the single-camera workspace. Values are bound by MainView."""

import math

from nicegui import ui
from nicegui.elements.mixins.disableable_element import DisableableElement

from .application_state import COLORMAPS, OVERLAY_MODES
from .image_rendering import MAX_ZOOM, DisplayImage, Viewport
from .measurement_statistics import MAX_AVERAGE_WINDOW_SIZE, MIN_AVERAGE_WINDOW_SIZE


def workspace_styles():
    ui.add_css("""
        .beam-toolbar {gap: .45rem; flex-wrap: wrap; min-height: 42px}
        .beam-toolbar .q-btn {font-size: 13px; padding: 4px 9px; white-space: nowrap}
        .beam-toolbar .q-field {min-width: 12rem; width: clamp(15rem,15vw,23rem)}
        .beam-toolbar .q-field__control, .beam-toolbar .q-field__label {color: white}
        .beam-toolbar .q-field__native {white-space: nowrap; overflow: hidden}
        .beam-toolbar .q-field__native > span {overflow: hidden; text-overflow: ellipsis}
        .beam-toolbar .q-badge {padding: 6px 10px; white-space: nowrap; font-weight: 500;
                               max-width: 13rem; overflow: hidden}
        .beam-toolbar .beam-actions {gap: .3rem; flex-wrap: nowrap}
        .beam-toolbar .beam-title {font-size: clamp(16px,1.06vw,22px); font-weight: 600;
                                   margin-right: auto; white-space: nowrap}
        .beam-stage {display: flex; align-items: center; justify-content: center; container-type: size;
                     width: 100%; height: calc(100vh - 140px); min-height: 20rem; background: #101823}
        .beam-empty {align-items: center; color: #c9d6e4; gap: .625rem; text-align: center}
        .beam-empty .q-icon {color: #7eadcd}
        .beam-view {position: relative; max-width: 100%; max-height: 100%; user-select: none}
        .beam-view canvas, .beam-view > svg {
            position: absolute; inset: 0; width: 100%; height: 100%; display: block;
        }
        .beam-view canvas {cursor: crosshair; touch-action: none}
        .beam-view > svg {pointer-events: none; overflow: hidden}
        .beam-marks {transform: var(--beam-transform)}
        .beam-marks :is(line, ellipse, circle, rect) {vector-effect: non-scaling-stroke}
        .beam-outline > * {stroke: black; stroke-width: 3px}
        .beam-outline [stroke="magenta"], .beam-outline rect {stroke-width: 3.5px}
        .beam-marks circle {r: var(--beam-radius)}
        .beam-nav {position: absolute; bottom: 10px; right: 10px; padding: 4px 6px;
                   background: #101823e6; border: 1px solid #ffffff65; border-radius: 6px;
                   color: white; font: 13px/1.3 sans-serif; font-variant-numeric: tabular-nums}
        .beam-nav header {display: flex; align-items: center; justify-content: space-between; gap: 7px}
        .beam-nav button {cursor: pointer; color: #b8edff; background: transparent;
                          border: none; padding: 3px 7px; font-weight: 600; border-radius: 4px}
        .beam-nav button:hover {background: #405264}
        .beam-map {position: relative; margin: 4px auto 2px; cursor: crosshair; touch-action: none;
                   outline: 1px solid #ffffff75; overflow: hidden}
        .beam-map img {display: block; width: 100%; height: 100%; pointer-events: none}
        .beam-map span {position: absolute; border: 2px solid #70eeff; box-sizing: border-box;
                        pointer-events: none; box-shadow: 0 0 0 1px #000, 0 0 0 300px #06102155}
        .beam-sidebar {font-variant-numeric: tabular-nums; container-type: inline-size}
        .beam-sidebar .text-grey {color: #526477 !important}
        .beam-camera-number input[type=number] {appearance: textfield}
        .beam-camera-number input::-webkit-inner-spin-button,
        .beam-camera-number input::-webkit-outer-spin-button {appearance: none; margin: 0}
        .beam-camera-number .q-field__append {padding-left: 4px}
        .beam-slider-popup {width: min(22rem, calc(100vw - 2rem)); padding: 12px 16px 10px;
                            font-variant-numeric: tabular-nums; color: #20364b}
        .beam-slider-popup header, .beam-slider-popup footer {
            display: flex; justify-content: space-between; align-items: baseline}
        .beam-slider-popup header {font-weight: 600}
        .beam-slider-popup output {color: #205782}
        .beam-slider-popup footer {color: #526477; font-size: 12px}
        .beam-sidebar .beam-meter {display: grid; grid-template-columns: minmax(0,1.65fr)
                  minmax(0,.7fr) minmax(0,1.08fr); column-gap: .65rem; width: 100%}
        .beam-field {display: grid; column-gap: .25rem; align-items: baseline;
                     white-space: nowrap; width: 100%}
        .beam-alignment {display: grid; width: 100%; gap: 0 .4rem; align-items: start;
                         grid-template-columns: 1.4fr .92fr 1.4fr .62fr; min-height: 3.75rem}
        .beam-alignment > div {min-width: 0; white-space: nowrap}
        @container (max-width: 780px) {
            .beam-alignment {grid-template-columns: 38fr 22fr 40fr}
            .beam-alignment > :nth-child(-n+2) {grid-row: span 2}
            :is(.beam-alignment, .beam-field) .text-caption {letter-spacing: normal}
            :is(.beam-alignment, .beam-field) .text-body1 {
                font-size: clamp(13px, 2.35cqw, 16px); letter-spacing: normal}
            .beam-alignment .text-body1 {line-height: 1.25rem}
        }
        @container (max-width: 600px) {
            .beam-alignment {grid-template-columns: 36fr 64fr}
            .beam-alignment > :first-child {grid-area: 1 / 1 / 2 / -1}
        }
        .beam-plot {width: 100%; min-height: 7.5rem}
        .beam-plot:empty::before {content: 'Waiting for live data'; display: grid; place-items: center;
                                    min-height: 7.5rem; color: #62788a; background: #f5f8fb}
        .beam-plot svg {width: 100%; max-height: min(15vh, 250px); display: block}
        .beam-status {width: 100%; display: flex; align-items: center; min-height: 20px;
                      color: #516478; font-size: 13px; font-variant-numeric: tabular-nums}
        @media (max-width: 1750px) {
            .beam-toolbar .beam-title {display: none}
            .beam-toolbar .q-btn {padding: 4px 6px}
        }
    """)


class Toolbar:
    def __init__(self, demo, on):
        with ui.row().classes('beam-toolbar w-full items-center'):
            ui.label('Laser Beam Profiler').classes('beam-title')
            if not demo:
                selects = 'dense dark outlined color=white options-dense'
                self.available = ui.select([], label='Available').props(selects)
                with ui.row().classes('beam-actions items-center'):
                    self.refresh = ui.button(icon='refresh', color=None, on_click=on('refresh')).props('flat dense')
                    self.refresh.tooltip('Refresh')
                    self.connect = ui.button('Connect', icon='link', color=None, on_click=on('connect')).props('outline')
                    self.connect.tooltip('Connect and start this camera. The previous source goes to standby.')
                self.connected = ui.select({}, label='Connected (0)').props(selects)
                with ui.row().classes('beam-actions items-center'):
                    self.start = ui.button('Start', icon='play_arrow', on_click=on('start'),
                                           color='white').props('text-color=primary')
                    self.stop = ui.button('Stop', icon='stop', color=None, on_click=on('stop')).props('outline')
                    self.retry = ui.button(icon='sync', color=None, on_click=on('reconnect')).props('flat dense')
                    self.retry.tooltip('Reconnect selected camera')
                    self.disconnect = ui.button('Disconnect', color=None, on_click=on('disconnect')).props('flat')
                    self.disconnect.tooltip('Release this camera and clear its startup record.')
                    self.release = ui.button('Disconnect All', color=None, on_click=on('disconnect_all')).props('flat')
                    self.release.tooltip('Release all cameras and start idle next time.')
            self.status = ui.badge('Demo' if demo else 'Idle', color='blue-grey-8')
            self.quick = ui.button('Quick Save', icon='photo_camera', color='white').props('text-color=primary')
            self.quick.tooltip('Save the displayed beam and results to runtime/captures')
            self.quick.on('click', lambda event: on('quick_save', event.args)(),
                          js_handler="""() => {
                              const {capture, x, y, zoom} = document.querySelector('.beam-view')?.dataset || {};
                              emit({capture, x, y, zoom});
                          }""")
            ui.button(icon='settings', color=None, on_click=on('settings')).props('flat dense').tooltip('Settings')
            ui.button('Quit', icon='power_settings_new', color='negative', on_click=on('quit'))


class CameraSlider(DisableableElement, component='camera_slider.js'):
    """Keep drag previews local. Only a release on the same readback can request a write."""

    def __init__(self, view, action):
        super().__init__()
        self.props['logarithmic'] = action == 'exposure'
        self.on('commit', lambda event: view.on(action, event.args)())

    def configure(self, field, session, *, unit='', step=None, limits=None):
        low, high = limits if limits is not None else (field.min, field.max)
        valid = (session is not None and field.value is not None and -math.inf < low < high < math.inf
                 and (low > 0 if self.props['logarithmic'] else step is not None and 0 < step < math.inf))
        self.props['scale'] = dict(
            camera=session.number, token=f'{session.number}/{session.revision}', low=low, high=high, value=field.value,
            step=step, unit=unit, label=field.label,
        ) if valid else None
        self.set_visibility(valid)

    def requested_value(self, event):
        scale = self.props.get('scale')
        if (not self.enabled or not scale or not isinstance(event, dict)
                or event.get('token') != scale['token']):
            return None
        value = event.get('value')
        if type(value) not in (int, float) or not scale['low'] <= value <= scale['high']:
            return None
        if scale['step'] == 1 and int(value) != value:
            return None
        return value


class Settings:
    def __init__(self, view):
        on, cameras = view.on, view.cameras
        display = cameras.display
        options = cameras.measurements.options
        self.panel = ui.card().classes('w-full q-px-md q-py-sm')
        self.panel.set_visibility(False)
        with self.panel:
            with ui.tabs() as tabs:
                camera_tab = ui.tab('Camera')
                display_tab = ui.tab('Display')
                analysis_tab = ui.tab('Analysis')
                quick_tab = ui.tab('Quick Save')
            with ui.tab_panels(tabs, value=camera_tab).classes('w-full'):
                with ui.tab_panel(camera_tab):
                    with ui.row().classes('items-center gap-3'):
                        self.format = ui.select([], label='Pixel fmt').classes('w-36')
                        self.format.on('update:model-value', on('pixel_format'))
                        self.readout = ui.select({}, label='Readout').classes('w-64')
                        self.readout.on('update:model-value', on('readout'))
                        self.gain = ui.number('Gain').classes('beam-camera-number w-32')
                        self.gain.on('blur', on('gain'))
                        with self.gain.add_slot('append'):
                            self.gain_slider = CameraSlider(view, 'gain')
                        with ui.column().classes('gap-0 text-caption').style('color: #526477') as self.limits:
                            ui.label('Gain range')
                            self.gain_range = ui.label('')
                    with ui.row().classes('items-center gap-3'):
                        self.binning = ui.select({}, label='Binning').classes('w-36')
                        self.binning.tooltip('Changing hardware binning restores the full frame and '
                                             'clears the background and alignment reference.')
                        self.binning.on('update:model-value', on('binning'))
                        self.roi = [ui.number(name, min=0, format='%d').classes('w-20')
                                    for name in ('CX (px)', 'CY (px)', 'W (px)', 'H (px)')]
                        ui.label('(center)').classes('text-caption text-grey')
                        self.set_roi = ui.button('Set ROI', on_click=on('set_roi'))
                        self.reset_roi = ui.button('Full', on_click=on('reset_roi'))
                        self.reset_roi.tooltip('Use the full frame at the current binning.')
                        self.sensor = ui.label('').classes('text-grey text-caption')
                with ui.tab_panel(display_tab), ui.row().classes('items-center gap-3'):
                    ui.label('Colormap:')
                    self.cmap = ui.select(COLORMAPS, value=display.cmap).classes('w-28')
                    self.cmap.on_value_change(on('cmap'))
                    ui.label('Max px:')
                    self.width = ui.number(value=view.state.width, min=200, max=4000,
                                           format='%d').classes('w-18')
                    self.width.on('blur', on('display_width'))
                    self.markers = {}
                    for key, label, tip in (
                            ('ellipse', 'Show ellipse', 'D4σ or 1/e² outline for the live beam and Set Ref.'),
                            ('axes', 'Show axes', 'Major and minor axes or FWHM X/Y spans for both beams.'),
                            ('centroid', 'Show centroid', 'Center ring for the live beam and Set Ref.')):
                        box = ui.checkbox(label, value=getattr(display.markers, key))
                        box.tooltip(tip)
                        box.on_value_change(on('markers'))
                        self.markers[key] = box
                    self.show_integration_window = ui.checkbox('Show integration window',
                                                               value=display.markers.integration_window)
                    self.show_integration_window.on_value_change(on('markers'))
                    self.show_integration_window.tooltip(
                        'A dashed blue box marks the last area integrated on this frame, even with Average on.')
                with ui.tab_panel(analysis_tab):
                    with ui.row().classes('items-center gap-3'):
                        self.integration = ui.toggle(
                            {'adaptive': 'Adaptive · native px', 'full': 'Full ROI'},
                            value='adaptive' if options.adaptive else 'full').props('dense no-caps')
                        self.integration.on_value_change(on('integration'))
                        self.integration.tooltip('Adaptive integrates one spot at native resolution. '
                                                 'Full ROI includes the entire field at Analysis px.')
                        ui.label('Analysis px:')
                        self.analysis_width = ui.number(value=options.max_width, min=128, max=2048,
                                                        format='%d').classes('w-18')
                        self.analysis_width.on('blur', on('analysis_width'))
                        ui.label('Native pixel size (µm)')
                        # Preserve exact input. Validate before any UI rounding or clamping.
                        self.pitch = ui.number(label='Unknown').classes('w-24')
                        self.pitch.tooltip('Native sensor pitch before binning or decimation. '
                                           'Clear a manual value to restore automatic detection.')
                        self.pitch.on('blur', on('pitch'))
                        ui.label('Delta font:')
                        self.font = ui.number(value=display.delta_font, min=12, max=200,
                                              format='%d').classes('w-18')
                        self.font.on('blur', on('font'))
                        ui.label('Compute:')
                        with ui.row().classes('gap-1'):
                            self.metrics = {}
                            for name, attr, enabled in (
                                    ('D4σ', 'd4sigma', display.d4sigma), ('FWHM', 'fwhm', display.fwhm),
                                    ('Gauss', 'gaussian', options.gaussian)):
                                checkbox = ui.checkbox(name, value=enabled)
                                checkbox.on_value_change(on('compute', attr))
                                self.metrics[attr] = checkbox
                    with ui.row().classes('items-center gap-3'):
                        ui.label('Statistics:')
                        self.average = ui.checkbox('Average', value=options.average)
                        self.average.on_value_change(on('average'))
                        ui.label('Frames:')
                        self.window = ui.number(value=options.window_size, min=MIN_AVERAGE_WINDOW_SIZE,
                                                max=MAX_AVERAGE_WINDOW_SIZE, format='%d').classes('w-20')
                        self.window.on('blur', on('window'))
                        ui.button('Reset', icon='restart_alt', on_click=on('reset_average')).props('flat dense')
                with ui.tab_panel(quick_tab), ui.column().classes('gap-1'):
                    self.capture_options = {}
                    for title, group in (
                        ('PNG snapshot  ·  runtime/captures', [
                            ('centroid', 'Centroid'), ('d4sigma', 'D4σ + angle'), ('fwhm', 'FWHM'),
                            ('gaussian', 'Gaussian fit + R²'), ('intensity', 'Peak + Power'),
                            ('alignment', 'Alignment'), ('plots', 'Profiles + Histogram')]),
                        ('Additional files from the same frame', [
                            ('raw', 'Raw data (.npy)'), ('metadata', 'Metadata (.json)')]),
                    ):
                        ui.label(title).classes('text-bold')
                        with ui.row().classes('items-center gap-2'):
                            for key, label in group:
                                box = ui.checkbox(label, value=getattr(view.application.quick_save.options, key))
                                box.on_value_change(on('save_options'))
                                self.capture_options[key] = box
                    ui.label('If live Gauss is off, Quick Save fits the single frame on demand. '
                             'Raw data always includes the entire camera ROI.').classes('text-caption text-grey')
        self.hardware = [self.gain, self.gain_slider, self.binning, *self.roi,
                         self.set_roi, self.reset_roi, self.readout]


class FrameLabel(ui.element):
    """Text is sent with the image. The browser fills this target after JPEG decode."""

    text: str = ''


class BeamImage(ui.element, component='beam_image.js'):
    """Deliver a tile, its registration, measurement labels and SVG together."""

    def __init__(self, view):
        super().__init__()
        self.classes('beam-view')
        self.props['limit'] = MAX_ZOOM
        self.on('mouse', view.mouse, throttle=.05, leading_events=True, trailing_events=True)

    @property
    def source(self):
        return self.props['frame']['source'] if self.props.get('frame') else ''

    @property
    def content(self):
        return self.props['frame']['svg'] if self.props.get('frame') else ''

    def present(self, image: DisplayImage | None, svg: str, scene: int, revision: int,
                view: Viewport, readouts: dict[str, str], reference: str | None, capture: str | None):
        if image is None:
            if self.props.get('placeholders') != readouts:
                self.props['placeholders'] = readouts
            if self.props.get('frame'):
                self.props['frame'] = None
            return
        frame = dict(source=image.source, geometry=image.geometry, bounds=image.bounds,
                     overview=image.overview, svg=svg, readouts=readouts, scene=scene, revision=revision,
                     x=view.x, y=view.y, zoom=view.zoom, reference=reference, capture=capture)
        if self.props.get('frame') != frame:
            self.props['frame'] = frame


class LiveWidgets:
    def __init__(self, view):
        on = view.on
        display, options = view.cameras.display, view.cameras.measurements.options
        with ui.splitter(value=65).classes('w-full') as splitter:
            with splitter.before, ui.element('div').classes('beam-stage'):
                self.image = BeamImage(view)
                self.image.set_visibility(False)
                self.empty = ui.column().classes('beam-empty')
                with self.empty:
                    ui.icon('videocam_off', size='42px')
                    self.title = ui.label('').classes('text-h5')
                    self.hint = ui.label('').classes('text-body2')
            with splitter.after, ui.column().classes('beam-sidebar w-full gap-1 q-pa-sm'):
                with ui.row().classes('items-center gap-2'):
                    ui.label('Results').classes('text-subtitle2 text-bold')
                    self.average = ui.badge('').classes('text-caption').style(
                        'width: 7.25rem; justify-content: center')
                    self.metric = ui.select(display.enabled_metrics(options.gaussian),
                                            value=display.metric).classes('w-20').props('dense')
                    self.metric.on_value_change(on('metric'))
                    self.unit = ui.select(['px'], value='px').classes('w-20').props('dense')
                    self.unit.on_value_change(on('unit'))
                    self.integration = ui.badge('Window —', color='grey-6').classes(
                        'text-caption beam-integration').style('width: 9rem; justify-content: center')
                    with self.integration:
                        self.integration_tip = ui.tooltip('').props('max-width=26rem').classes('text-body2')
                    self.skipped = ui.label('').classes('text-caption').style('color: #934009')
                    with self.skipped:
                        self.skipped_tip = ui.tooltip('').props('max-width=26rem').classes('text-body2')
                self.names, self.values = {}, {}
                with ui.element('div').classes('beam-meter'):
                    for fields, columns in ((('centroid', 'major', 'minor'), '1fr 1.45fr'),
                                            (('theta', 'ellipt'), '.9fr 1fr'),
                                            (('peak', 'power', 'r2'), '.6fr 1fr')):
                        with ui.column().classes('w-full gap-0 min-w-0'):
                            for field in fields:
                                with ui.element('div').classes('beam-field').style(
                                        f'grid-template-columns: {columns}'):
                                    self.names[field] = FrameLabel().classes('text-caption text-grey')
                                    self.values[field] = FrameLabel().classes('text-body1')
                ui.separator()
                ui.label('Cursor').classes('text-subtitle2 text-bold')
                with ui.element('div').style(
                    'display: grid; grid-template-columns: max-content max-content minmax(0,1fr) '
                    'max-content minmax(0,1fr) minmax(0,1.25fr) auto max-content minmax(0,.65fr); '
                    'column-gap: .5rem; align-items: baseline; width: 100%; white-space: nowrap'
                ):
                    ui.label('Position').classes('text-caption text-grey')
                    ui.label('X').classes('text-caption text-grey')
                    x = ui.label('--').classes('text-body1')
                    ui.label('Y').classes('text-caption text-grey')
                    y = ui.label('--').classes('text-body1')
                    px = ui.label('').classes('text-caption text-grey')
                    ui.separator().props('vertical')
                    ui.label('Gray Value').classes('text-caption text-grey')
                    gray = ui.label('--').classes('text-body1')
                    self.cursor = x, y, px, gray
                ui.separator()
                ui.label('Alignment').classes('text-subtitle2 text-bold')
                self.alignment = {}
                with ui.element('div').classes('beam-alignment'):
                    for fields in (('ref_centroid', 'ref_width', 'ref_peak'), ('dx', 'dy'),
                                   ('dsz_maj', 'dsz_min'), ('dtheta',)):
                        with ui.column().classes('gap-0'):
                            for field in fields:
                                style = 'text-caption' if field.startswith('ref_') else 'text-body1'
                                self.alignment[field] = FrameLabel().classes(style)
                with ui.row().classes('gap-1 items-center'):
                    self.reference = ui.button('Set Ref', icon='push_pin').props('flat dense')
                    self.reference.on('click', lambda event: on('reference', event.args)(),
                                      js_handler=f"() => emit(document.getElementById('{self.image.html_id}')"
                                                 "?.dataset.reference ?? null)")
                    self.clear = ui.button('Clear', icon='clear', on_click=on('clear_ref')).props('flat dense')
                    ui.label('Overlay:').classes('text-caption text-grey')
                    self.mode = ui.select(OVERLAY_MODES,
                                          value=display.overlay_mode).classes('w-24').props('dense options-dense')
                    self.mode.on_value_change(on('overlay_mode'))
                    ui.label('Target:').classes('text-caption text-grey')
                    self.x, self.y = [ui.number(name, min=0, format='%.0f').classes('w-16')
                                      for name in ('X', 'Y')]
                    for coordinate in (self.x, self.y):
                        # Include the number input's rounding and clamping on blur.
                        coordinate.on_value_change(on('manual_target'))
                ui.separator()
                with ui.element('div').classes('w-full beam-camera-background').style(
                    'display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr)); '
                    'gap: .75rem; align-items: start'
                ):
                    with ui.column().classes('w-full gap-1 min-w-0'):
                        with ui.row().classes('w-full gap-1 items-baseline justify-between'):
                            ui.label('Camera').classes('text-subtitle2 text-bold')
                            self.limits = ui.label('').classes('text-grey text-caption')
                        with ui.element('div').classes('w-full').style(
                            'display: grid; grid-template-columns: minmax(0, 1fr) auto; '
                            'gap: .25rem; align-items: center'
                        ):
                            self.exposure = ui.number('Exp (us)', format='%.0f').classes(
                                'beam-camera-number w-full min-w-0')
                            with self.exposure.add_slot('append'):
                                self.exposure_slider = CameraSlider(view, 'exposure')
                            self.auto = ui.button('Auto Exp', icon='tune', on_click=on('auto')).props('flat dense')
                    with ui.column().classes('w-full gap-1 min-w-0'):
                        with ui.row().classes('w-full gap-1 items-baseline justify-between'):
                            ui.label('Background').classes('text-subtitle2 text-bold')
                            self.background = ui.label('Bg: OFF').classes('text-caption text-grey')
                        with ui.element('div').classes('w-full').style(
                            'display: grid; grid-template-columns: auto auto minmax(0, 1fr); '
                            'gap: .25rem; align-items: center'
                        ):
                            self.capture = ui.button('Bg', icon='dark_mode', on_click=on('capture')).props('flat dense')
                            self.clear_bg = ui.button('Clr', icon='light_mode', on_click=on('clear_bg')).props('flat dense')
                            self.threshold = ui.number('Thr:', value=options.threshold, min=0,
                                                       format='%.1f').classes('w-full min-w-0')
                self.exposure.on('blur', on('exposure'))
                self.threshold.on('blur', on('threshold'))
                ui.separator()
                with ui.row().classes('gap-2 items-center'):
                    self.fps = ui.label('Cam: --').classes('text-bold').style('width: 7rem')
                    self.ui_fps = ui.label('UI: --').classes('text-grey').style('width: 4rem')
                    self.plot_fps = ui.label('Plot: --').classes('text-grey').style('width: 4rem')
                    ui.separator().props('vertical').classes('h-5')
                    self.sat, self.edge, self.color = [
                        ui.badge(text, color='grey-6').classes('text-caption')
                        .style('min-width: 5.7rem; justify-content: center')
                        for text in ('SAT --', 'EDGE --', 'COLOR: mono')]
                    self.color.set_visibility(False)
                    self.color.props('color=warning')
                    self.tips = []
                    for badge in (self.sat, self.edge, self.color):
                        with badge:
                            self.tips.append(ui.tooltip(''))
                ui.separator()
                self.plots = []
                for title, icon in (('X / Y Profiles', 'analytics'), ('Histogram', 'bar_chart')):
                    with ui.expansion(title, icon=icon, value=True).props('dense').classes('w-full q-pa-none'):
                        # Only SVG generated by plots.py is accepted here.
                        self.plots.append(ui.html('', sanitize=False).classes('beam-plot'))
        self.status = ui.label('').classes('beam-status')
