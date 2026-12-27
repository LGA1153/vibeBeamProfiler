"""Render a self-contained PNG of the displayed beam and selected readouts."""

import math

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
import matplotlib.patheffects as effects

from .image_rendering import INTEGRATION_WINDOW_COLOR, _preview_bgr, resize_frame
from .plots import histogram
from .quick_save import valid_fit
from .presentation import (
    displayed_result, image_axis_angle_degrees, integration_badge_content, readouts, widths,
)


_INK = '#19354b'
_BLUE = '#205782'
_MUTED = '#516478'
_OUTLINE = [effects.withStroke(linewidth=3.2, foreground='black'), effects.Normal()]


def _mark(ax, measurement, metric, color, markers, manual=False):
    x, y = measurement.centroid_x, measurement.centroid_y
    style = dict(color=color, lw=1.2, path_effects=_OUTLINE)
    if manual:
        ax.axvline(x, **style)
        ax.axhline(y, **style)
    if manual or markers.centroid:
        ax.plot(x, y, 'o', markersize=5, fillstyle='none', **style)
    if manual:
        return
    shape = widths(measurement, metric)
    if not shape.valid:
        return
    angle = 0 if metric == 'FWHM' else shape.theta
    if markers.ellipse and metric != 'FWHM':
        ax.add_patch(Ellipse((x, y), shape.x, shape.y, angle=math.degrees(angle),
                             fill=False, **style))
    if not markers.axes:
        return
    for diameter, theta in ((shape.x, angle), (shape.y, angle + math.pi / 2)):
        dx, dy = diameter * math.cos(theta) / 2, diameter * math.sin(theta) / 2
        ax.plot([x - dx, x + dx], [y - dy, y + dy], '--', **style)


def _diagnostics(fig, result, units):
    for index, (axis, positions, values, center, span) in enumerate((
        ('X', result.col_profile_x, result.col_profile_values, result.centroid_x, result.fwhm_x),
        ('Y', result.row_profile_y, result.row_profile_values, result.centroid_y, result.fwhm_y),
    )):
        ax = fig.add_axes([.677 + index * .168, .295, .136, .123])
        if positions is not None and values is not None:
            ax.plot(positions * units.convert(1), values, color='#ed7715', lw=1.2)
        if result.integration.accepted:
            ax.axvline(units.convert(center), color='#16a34a', ls='--', lw=1)
            if span > 0:
                for edge in (center - span / 2, center + span / 2):
                    ax.axvline(units.convert(edge), color='#009daa', ls=':', lw=1)
        ax.set_title(f'{axis} Profile  ({units.label})', fontsize=11, color=_INK, weight='bold')
        ax.set_ylim(bottom=0)
    ax = fig.add_axes([.677, .083, .304, .116])
    counts, edges = histogram(result.frame, result.peak_fluence)
    ax.stairs(counts, edges, fill=True, color='#3581af')
    ax.set_yscale('log')
    ax.set_ylim(.5, max(2, counts.max() * 1.4))
    ax.set_xlim(0, edges[-1])
    ax.axvline(result.peak_fluence, color='#16a34a', ls='--')
    ax.set_title('Histogram  ·  pixel value', fontsize=11, color=_INK, weight='bold')
    for axis in fig.axes[1:]:
        axis.grid(color='#dae4eb', alpha=.7)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9, colors=_MUTED)
        axis.spines[['top', 'right']].set_visible(False)
        axis.spines[['left', 'bottom']].set_color('#9dafc0')


def render_capture(path, capture, result, options, saved):
    pub, units, view = capture.publication, capture.units, capture.viewport
    live = displayed_result(pub)
    frame = pub.frame_snapshot.frame
    h, w = frame.shape
    fig = Figure(figsize=(19.2, 10.8), dpi=100, facecolor='white')
    canvas = FigureCanvasAgg(fig)

    def band(x, y, width, height, color):
        fig.add_artist(Rectangle((x, y), width, height, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none', zorder=-1))

    def text(x, y, label, size=12, color=_INK, bold=False, align='left'):
        fig.text(x, y, label, color=color, size=size, weight='bold' if bold else 'normal',
                 ha=align, va='center', parse_math=False)

    band(0, .934, 1, .066, _BLUE)
    band(0, 0, 1, .048, '#edf3f7')
    sidebar = any((options.centroid, options.d4sigma, options.fwhm, options.intensity,
                   options.gaussian, options.alignment and capture.reference, options.plots))
    image_width = .64 if sidebar else 1.
    band(0, .048, image_width, .886, '#101823')
    text(.016, .967, 'Laser Beam Profiler', 18, 'white', True)
    text(.185, .967, f'Frame {pub.frame_snapshot.sequence}   /   {w} × {h}   /   {view.zoom:.2f}×',
         13, 'white')
    text(.982, .967, saved.isoformat(sep=' ', timespec='milliseconds'), 13, 'white', align='right')

    # The picture is a crop. Coordinates, marker sizes and slices stay in ROI pixels.
    ax = fig.add_axes([0, .048, image_width, .886])
    ax.set_axis_off()
    x, y, width, height = view.bounds(w, h)
    crop = resize_frame(frame[y:y+height, x:x+width], round(1920 * image_width), 958)
    image = _preview_bgr(crop, capture.cmap, max(float(result.peak_fluence), 1.0))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation='nearest',
              extent=(x-.5, x+width-.5, y+height-.5, y-.5))
    ax.set_xlim(view.x*w-.5, (view.x + 1/view.zoom)*w-.5)
    ax.set_ylim((view.y + 1/view.zoom)*h-.5, view.y*h-.5)
    if capture.markers.integration_window and live.integration.box is not None:
        # Match the pixel edges of the last attempted window, even on a skipped frame.
        left, top, bw, bh = live.integration.box
        ax.add_patch(Rectangle((left-.5, top-.5), bw, bh, fill=False, edgecolor=INTEGRATION_WINDOW_COLOR,
                               lw=1.1, linestyle='--', path_effects=_OUTLINE))
    if live.integration.accepted:
        _mark(ax, live, capture.metric, '#ffed41', capture.markers)
    if options.alignment and capture.reference:
        _mark(ax, capture.reference, capture.metric, 'magenta', capture.markers, capture.reference.manual)
        delta = readouts(live, capture.metric, capture.settings.gaussian, units,
                         capture.reference, capture.overlay_mode).overlay
        ax.text(.018, .965, delta, transform=ax.transAxes, va='top', color='white',
                path_effects=_OUTLINE, fontsize=18, weight='bold')

    average = pub.statistics if live.integration.accepted else None
    mode = f'AVG {average.sample_count}/{average.window_size}' if average else 'Single frame'
    status = integration_badge_content(result)[0]
    alerts = [status, f'Thr {capture.settings.threshold:g}', capture.background]
    if result.saturated_pixel_count:
        alerts.append('SAT')
    if result.clipped_edges:
        alerts.append('EDGE')
    if pub.frame_snapshot.metadata.get('color_converted_to_mono'):
        alerts.append('COLOR: mono')
    if sidebar:
        text(.658, .892, 'Results', 17, _BLUE, True)
        text(.981, .892, f'{capture.metric}   ·   {mode}', 13, align='right')
        text(.658, .854, '   ·   '.join(alerts), 11, '#a1490a' if len(alerts) > 3 or
             not result.integration.accepted else _MUTED)

    def pair(a, b):
        return f'{units.format_length(a, digits=2)} × {units.format_length(b, digits=2)} {units.label}'

    def angle(theta):
        return f'{round(image_axis_angle_degrees(theta), 1) % 180:.1f}°'

    rows = []
    valid = live.integration.accepted or live.integration.status == 'empty'
    if options.centroid:
        rows.append(('Centroid  X, Y', pair(live.centroid_x, live.centroid_y).replace(' × ', ', ') if valid else '—'))
    if options.d4sigma:
        rows.append(('D4σ  major × minor', pair(live.d4sigma_wx, live.d4sigma_wy) if valid else '—'))
        rows.append(('Angle   /   Ellipticity',
                     f'{angle(live.d4sigma_theta)}   /   {live.ellipticity:.4f}' if valid else '—'))
    if options.fwhm:
        rows.append(('FWHM  X × Y', pair(live.fwhm_x, live.fwhm_y) if valid else '—'))
    if options.intensity:
        rows.append(('Peak   /   Power (a.u.)', f'{live.peak_fluence:.0f}   /   {live.total_power:.0f}'))
    if options.gaussian:
        fit = live if capture.settings.gaussian else result
        good = valid_fit(fit)
        suffix = ' (single)' if average and not capture.settings.gaussian else ''
        diameters = pair(2*fit.gauss_wx, 2*fit.gauss_wy)
        rows.append(('Gaussian 1/e² diameters' + suffix, diameters if good else 'N/A'))
        rows.append(('Fit angle   /   R²' + suffix,
                     f'{angle(fit.gauss_theta)}   /   {fit.gauss_r2:.5f}' if good else 'N/A'))
        # Center, amplitude and baseline are always single-frame parameters.
        suffix = ' (single)' if average else ''
        good = valid_fit(result)
        center = pair(result.gauss_cx, result.gauss_cy).replace(' × ', ', ')
        amplitude = f'{result.gauss_amplitude:.2f}   /   {result.gauss_offset:.2f}'
        rows.append(('Fit center  X, Y' + suffix, center if good else 'N/A'))
        rows.append(('Amplitude   /   Offset' + suffix, amplitude if good else 'N/A'))
    if options.alignment and capture.reference:
        aligned = readouts(live, capture.metric, capture.settings.gaussian, units,
                           capture.reference, 'position')
        rows.append(('Alignment', aligned.overlay or '—'))
    spacing = min(.043, .36 / max(1, len(rows)))
    for i, (name, value) in enumerate(rows):
        top = .808 - i * spacing
        if not i % 2:
            band(.65, top-spacing/2, .34, spacing, '#eff5f9')
        text(.658, top, name, 12, _MUTED)
        text(.981, top, value, 13, bold=True, align='right')
    if options.plots:
        _diagnostics(fig, result, units)
    camera = 'Demo  ·  synthetic data'
    if capture.config:
        st = capture.config.status
        camera = f'[{st.backend}] {st.device_model}   {st.device_serial}   ·   {st.pixel_format}'
        if st.exposure_known:
            camera += f'   ·   {st.exposure_us:g} µs'
        if st.gain_known:
            label = 'Gain index' if st.backend == 'photometrics' else 'Gain'
            camera += f'   ·   {label} {st.gain_value:g}'
    text(.016, .024, camera, 12, _MUTED)
    text(.982, .024, f'{capture.cmap}   ·   0 – {result.peak_fluence:.0f}', 12, _MUTED, align='right')
    canvas.print_png(str(path), pil_kwargs={'compress_level': 2})
    fig.clear()
