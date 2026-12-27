"""Generate the two live SVG panels from one analysis, off the UI thread."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from html import escape
import math

import cv2
from matplotlib.ticker import MaxNLocator
import numpy as np

from .beam_analysis import BeamResult
from .presentation import Units

_BINS = 64
# Keep the source and byte indices close to cache size. Per-block counts
# also stay below the 2**24 exact-integer limit of OpenCV's float32 output.
_BLOCK_PIXELS = 512 * 1024
_workers = ThreadPoolExecutor(max_workers=min(4, max(1, cv2.getNumThreads())),
                              thread_name_prefix='beam-histogram')


def histogram(frame: np.ndarray, peak: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Count every raw pixel. The live analysis already knows the full-ROI peak."""
    if peak is None:
        peak = float(np.max(frame))
    if not math.isfinite(peak):
        peak = float(np.max(frame, where=np.isfinite(frame), initial=0))
    limit = max(1, math.ceil(peak / 10) * 10, int(peak) + 1)
    if frame.dtype != np.float32 or frame.ndim != 2 or limit > 65540:
        return np.histogram(frame, bins=_BINS, range=(0, limit))

    # All 65 edges are exactly representable in float32 for this range.
    # Divide by the bin width directly: a rounded reciprocal can put an
    # exact edge in the preceding bin. Only the bin IDs (0..63) need bytes.
    bin_width = np.float32(limit / _BINS)

    def count(block: np.ndarray) -> np.ndarray:
        if not (block.min() >= 0 and block.max() < limit):
            return np.histogram(block, bins=_BINS, range=(0, limit))[0]
        indices = np.empty(block.shape, dtype=np.uint8)
        np.divide(block, bin_width, out=indices, casting='unsafe')
        return cv2.calcHist([indices], [0], None, [_BINS], [0, _BINS]).ravel()

    parts = math.ceil(frame.size / _BLOCK_PIXELS)
    if peak == 0 and not np.any(frame):
        counts = np.zeros(_BINS, dtype=np.int64)
        counts[0] = frame.size
    elif parts == 1:
        counts = count(frame).astype(np.int64)
    else:
        blocks = np.array_split(frame.ravel(), parts)
        counts = np.sum(list(_workers.map(count, blocks)), axis=0, dtype=np.int64)
    return counts, np.linspace(0, limit, _BINS + 1, dtype=np.float32)


# Both charts use the same responsive view box. Keep the axes fixed when
# tick labels or units change. All geometry is numeric, only labels are text.
_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 135" '
        'font-family="Arial, sans-serif" font-size="11" fill="#24384a" text-anchor="middle">')
_BOTTOM = 98


def _axes(left, width, top, lo, hi, xlabel, yticks, *, histogram=False):
    center = left + width / 2
    items = [
        f'<rect x="{left}" y="{top}" width="{width}" height="{_BOTTOM - top}" '
        'fill="none" stroke="#62788a"/>',
        f'<text x="{center}" y="131" font-size="12">{escape(xlabel)}</text>',
    ]
    locator = MaxNLocator(nbins=9 if histogram else 4, integer=histogram)
    for tick in locator.tick_values(lo, hi):
        if lo <= tick <= hi:
            x = left + width * (tick - lo) / (hi - lo)
            items.append(f'<path d="M{x:.2f} {_BOTTOM}v4" stroke="#62788a"/>'
                         f'<text x="{x:.2f}" y="114">{tick:g}</text>')
    for y, label in yticks:
        items.append(f'<path d="M{left} {y:.2f}h-4" stroke="#62788a"/>'
                     f'<text x="{left - 7}" y="{y + 3.5:.2f}" text-anchor="end">{label}</text>')
    return ''.join(items)


def _marker(x, top, kind):
    color, dash = ('#009daa', '2 3') if kind == 'fwhm' else ('#16b13b', '5 3')
    return (f'<path class="{kind}" d="M{x:.3f} {top}V{_BOTTOM}" '
            f'stroke="{color}" stroke-width="1.5" stroke-dasharray="{dash}"/>')


@lru_cache(maxsize=4)
def _profile_template(positions: tuple[float, ...]) -> str:
    # The axis repeats across frames. Cache only its coordinates, never
    # intensity values or references to a camera image.
    return ' '.join(f'{x:.9g},%.9g' for x in positions)


def _profile(title, left, positions, values, center, fwhm, accepted, units):
    width, top = 228, 24
    present = positions is not None and values is not None and len(values) > 0
    markers = []
    if present and accepted:
        markers.append((units.convert(center), 'centroid'))
        if fwhm > 0:
            markers.extend((units.convert(edge), 'fwhm')
                           for edge in (center - fwhm / 2, center + fwhm / 2))
    x = positions * units.convert(1) if present else np.empty(0)
    lo, hi = (float(x[0]), float(x[-1])) if present else (0., 1.)
    for pos, _ in markers:
        lo, hi = min(lo, pos), max(hi, pos)
    pad = (hi - lo) * .05 or .5
    lo, hi = lo - pad, hi + pad
    if present and not np.isfinite(values).all():
        # SVG coordinates must be finite. Preserve the raw frame for the cursor.
        values = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
    peak = float(np.max(values)) if present else 0
    ymax = peak * 1.05 if peak > 0 else .05
    sx, sy = width / (hi - lo), (_BOTTOM - top) / ymax
    yticks = [(_BOTTOM - sy * t, f'{t:g}') for t in MaxNLocator(nbins=3).tick_values(0, ymax)
              if 0 <= t <= ymax]
    items = [
        f'<g><text x="{left + width / 2}" y="15" font-weight="bold" font-size="14">{title} Profile</text>',
        f'<text transform="translate({left - 47} 61) rotate(-90)" font-size="12">Intensity</text>',
        _axes(left, width, top, lo, hi, units.label, yticks),
    ]
    if present:
        # Transform the entire polyline once. Retain every full-resolution
        # sample, including isolated peaks narrower than a screen pixel.
        points = _profile_template(tuple(x.tolist())) % tuple(values.tolist())
        items.append(f'<polyline points="{points}" transform="translate({left - lo * sx} {_BOTTOM}) '
                     f'scale({sx} {-sy})" vector-effect="non-scaling-stroke" fill="none" '
                     'stroke="#ed7715" stroke-width="2" stroke-linejoin="round"/>')
    for pos, kind in markers:
        items.append(_marker(left + (pos - lo) * sx, top, kind))
    return ''.join(items) + '</g>'


def _histogram_svg(result: BeamResult) -> str:
    counts, edges = histogram(result.frame, result.peak_fluence)
    limit = float(edges[-1])
    left, width, top = 44, 532, 9
    # A half-count lower bound on the logarithmic axis keeps singletons visible.
    high = math.log10(max(int(counts.max()), 1))
    low = math.log10(.5)
    scale = (_BOTTOM - top) / (high + .15 - low)
    yticks = []
    for exponent in range(0, int(high) + 1, 2 if high >= 5 else 1):
        value = 10 ** exponent
        if value >= 1_000_000:
            label = f'{value // 1_000_000}M'
        elif value >= 1_000:
            label = f'{value // 1_000}k'
        else:
            label = str(value)
        yticks.append((_BOTTOM - (exponent - low) * scale, label))
    axes = _axes(left, width, top, 0, limit, 'Pixel value', yticks, histogram=True)
    # One filled path avoids seams between adjacent bars at fractional widths.
    path = [f'M{left} {_BOTTOM}']
    for count in counts:
        height = (math.log10(count) - low) * scale if count else 0
        path.append(f'V{_BOTTOM - height:.3f}h{width / _BINS}')
    peak = _marker(left + width * max(0.0, result.peak_fluence) / limit, top, 'peak')
    return (_SVG + axes + '<path fill="#1f77b4" fill-opacity=".8" d="' +
            ''.join(path) + f'V{_BOTTOM}Z"/>' + peak + '</svg>')


def render_plots(result: BeamResult, units: Units) -> tuple[str, str]:
    accepted = result.integration.accepted
    x = _profile('X', 56, result.col_profile_x, result.col_profile_values,
                 result.centroid_x, result.fwhm_x, accepted, units)
    y = _profile('Y', 356, result.row_profile_y, result.row_profile_values,
                 result.centroid_y, result.fwhm_y, accepted, units)
    return _SVG + x + y + '</svg>', _histogram_svg(result)
