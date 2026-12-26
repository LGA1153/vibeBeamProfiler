"""Raw profile and histogram figures. Workers return SVG, never GUI controls."""

from functools import cache
import io
import threading

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .beam_analysis import BeamResult
from .presentation import Units

# Matplotlib maintains shared state even for independent figures.
_render_lock = threading.Lock()
_BINS = 64


def histogram(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peak = float(np.max(frame))
    limit = max(int(np.ceil(peak / 10.0)) * 10, int(peak) + 1)
    return np.histogram(frame, bins=_BINS, range=(0, limit))


def _tick_label(x, _position):
    if x >= 1e6:
        return f'{x/1e6:.0f}M'
    if x >= 1e3:
        return f'{x/1e3:.0f}k'
    return f'{x:.0f}'


class PlotFigures:
    """Reusable artists for one plot pair. Never retain a frame or an analysis job."""

    def __init__(self):
        self.profiles = Figure(figsize=(6, 1.35))
        self.histogram = Figure(figsize=(6, 1.35))
        # Reserve label space once so changing tick lengths cannot move a panel.
        self.profiles.subplots_adjust(left=.113, right=.98, top=.795, bottom=.302, wspace=.42)
        for axis, title in zip(self.profiles.subplots(1, 2), ('X', 'Y')):
            axis.plot([], [], color='#ff7f0e', linewidth=1.5)
            axis.axvline(0, color='lime', linewidth=1, linestyle='--')
            for _ in range(2):
                axis.axvline(0, color='cyan', linewidth=1, linestyle=':')
            axis.set_title(f'{title} Profile', fontsize=10, fontweight='bold')
            axis.set_ylabel('Intensity', fontsize=9)
            axis.tick_params(labelsize=8, width=1)
        self.histogram.subplots_adjust(left=.072, right=.96, top=.937, bottom=.302)
        axis = self.histogram.subplots()
        self.bars = axis.bar(range(_BINS), np.ones(_BINS), align='edge', color='#1f77b4', alpha=0.8)
        axis.set_yscale('log')
        axis.yaxis.set_major_formatter(FuncFormatter(_tick_label))
        self.peak = axis.axvline(0, color='lime', linewidth=0.5, linestyle='--')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlabel('Pixel value', fontsize=9)
        axis.tick_params(labelsize=8, width=1)

    def update_histogram(self, result: BeamResult) -> None:
        counts, edges = histogram(result.frame)
        axis, = self.histogram.axes
        for bar, x, width, height in zip(self.bars, edges[:-1], np.diff(edges), counts):
            bar.set_bounds(x, 0, width, height)
        self.peak.set_xdata([result.peak_fluence] * 2)
        axis.set_xlim(0, edges[-1])
        axis.relim()
        axis.autoscale_view(scalex=False)

    def update_profiles(self, result: BeamResult, units: Units) -> None:
        data = (
            (result.col_profile_x, result.col_profile_values, result.centroid_x, result.fwhm_x),
            (result.row_profile_y, result.row_profile_values, result.centroid_y, result.fwhm_y),
        )
        for axis, (positions, values, center, fwhm) in zip(self.profiles.axes, data):
            signal, marker, left, right = axis.lines
            present = positions is not None and values is not None
            if present:
                signal.set_data(positions * units.convert(1), values)
            else:
                signal.set_data([], [])
            valid = present and result.integration.accepted
            marker.set_visible(valid)
            marker.set_xdata([units.convert(center)] * 2)
            for line, edge in ((left, center - fwhm / 2), (right, center + fwhm / 2)):
                line.set_visible(valid and fwhm > 0)
                line.set_xdata([units.convert(edge)] * 2)
            axis.set_xlabel(units.label, fontsize=9)
            axis.relim(visible_only=True)
            axis.autoscale(enable=True)
            axis.set_ylim(bottom=0)


@cache
def _figures() -> PlotFigures:
    return PlotFigures()


def _svg(figure: Figure) -> str:
    with io.StringIO() as output:
        figure.savefig(output, format='svg')
        return output.getvalue()


def render_plots(result: BeamResult, units: Units) -> tuple[str, str]:
    with _render_lock:
        figures = _figures()
        figures.update_profiles(result, units)
        figures.update_histogram(result)
        return _svg(figures.profiles), _svg(figures.histogram)
