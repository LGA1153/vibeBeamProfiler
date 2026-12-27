"""Raw ROI previews, full-resolution viewport crops and SVG overlays."""

import base64
from dataclasses import dataclass, replace
from functools import lru_cache
from html import escape
import math

import cv2
from matplotlib import colormaps
import numpy as np

from .application_state import COLORMAPS, BeamMarkers, Reference
from .beam_analysis import BeamResult
from .presentation import image_axis_angle_degrees, widths

INTEGRATION_WINDOW_COLOR = '#52baff'
MAX_ZOOM = 32


@lru_cache(maxsize=len(COLORMAPS))
def _get_cmap(name: str):
    return colormaps[name]


@lru_cache(maxsize=len(COLORMAPS))
def _rgba_table(name: str) -> np.ndarray:
    return _get_cmap(name)(np.arange(256), bytes=True).reshape(256, 1, 4)


@lru_cache(maxsize=len(COLORMAPS))
def _bgr_table(name: str) -> np.ndarray:
    return cv2.cvtColor(_rgba_table(name), cv2.COLOR_RGBA2BGR)


def frame_to_rgba(frame: np.ndarray, cmap_name: str = 'inferno',
                  vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Convert float32 (H,W) to RGBA uint8 via matplotlib colormap.

    The default range is zero to the current nonnegative maximum.
    """
    f = frame.astype(np.float64)
    np.maximum(f, 0, out=f)
    if vmin is not None and vmax is not None:
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin = 0.0
        vmax = max(float(np.max(f)), 1.0)
    if vmin:
        f -= vmin
    cmap = _get_cmap(cmap_name)
    if cmap.N == 256 and f.ndim == 2 and f.size and np.isfinite(f).all():
        # Matplotlib selects floor(256 * normalized), clamping the last
        # endpoint to 255. Keep double precision at exact bin boundaries.
        f /= (vmax - vmin) / 256
        np.clip(f, 0, 255, out=f)
        indices = cv2.merge([f.astype(np.uint8)] * 4)
        return cv2.LUT(indices, _rgba_table(cmap_name), dst=indices)
    f /= vmax - vmin
    np.clip(f, 0, 1, out=f)
    return cmap(f, bytes=True)


def make_svg_overlay(result, img_w: int, img_h: int,
                     cross='lime', ellipse_c='yellow', axis_c='cyan',
                     width='1', *, metric: str | None = None,
                     markers: BeamMarkers = BeamMarkers()) -> str:
    """Draw measured widths or a manual target in display coordinates.

    Standalone callers without a metric retain the historical fit preference.
    The live page always supplies the selected Results metric for both marks.
    """
    cx = result.centroid_x
    cy = result.centroid_y
    manual = getattr(result, 'manual', False)
    svg = ''
    if manual or markers.centroid:
        svg = f'<circle cx="{cx}" cy="{cy}" r="3" fill="none" stroke="{cross}" stroke-width="{width}"/>'
    if manual:
        sw = float(width) + 0.5
        return svg + (
            f'<line x1="0" y1="{cy}" x2="{img_w}" y2="{cy}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
            f'<line x1="{cx}" y1="0" x2="{cx}" y2="{img_h}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
        )

    if metric is None:
        metric = '1/e²' if result.gauss_r2 > 0 and result.gauss_wx > 0 else 'D4σ'
    shape = widths(result, metric)
    if not shape.valid or (metric == 'FWHM' and not markers.axes):
        return svg
    wm, wn = shape.x / 2, shape.y / 2
    if metric == 'FWHM':
        # Match the horizontal and vertical spans shown on the raw profiles.
        if wm > 0:
            svg += (f'<line x1="{cx - wm}" y1="{cy}" x2="{cx + wm}" y2="{cy}" '
                    f'stroke="{axis_c}" stroke-width="{width}"/>')
        if wn > 0:
            svg += (f'<line x1="{cx}" y1="{cy - wn}" x2="{cx}" y2="{cy + wn}" '
                    f'stroke="{axis_c}" stroke-width="{width}"/>')
    elif wm > 0 and wn > 0:
        theta = shape.theta
        if markers.ellipse:
            angle_deg = image_axis_angle_degrees(theta)
            svg += (
                f'<ellipse cx="{cx}" cy="{cy}" rx="{wm}" ry="{wn}" '
                f'transform="rotate({angle_deg} {cx} {cy})" '
                f'fill="none" stroke="{ellipse_c}" stroke-width="{width}"/>'
            )
        if not markers.axes:
            return svg
        ct = math.cos(theta)
        st = math.sin(theta)
        # Major axis line
        svg += (
            f'<line x1="{cx - wm * ct}" y1="{cy - wm * st}" '
            f'x2="{cx + wm * ct}" y2="{cy + wm * st}" '
            f'stroke="{axis_c}" stroke-width="{width}" stroke-dasharray="4,3"/>'
        )
        # Minor axis line
        svg += (
            f'<line x1="{cx + wn * st}" y1="{cy - wn * ct}" '
            f'x2="{cx - wn * st}" y2="{cy + wn * ct}" '
            f'stroke="{axis_c}" stroke-width="{width}" stroke-dasharray="4,3"/>'
        )

    return svg


@dataclass(frozen=True)
class Viewport:
    """Top left in fractions of the camera ROI. Both axes span 1 / zoom."""
    x: float = 0
    y: float = 0
    zoom: float = 1

    def __post_init__(self):
        if not (1 <= self.zoom <= MAX_ZOOM
                and 0 <= self.x <= 1 - 1 / self.zoom
                and 0 <= self.y <= 1 - 1 / self.zoom):
            raise ValueError('Invalid viewport')

    def bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        # Include partially visible pixels. The browser clips the excess using
        # the fractional viewport, avoiding whole-pixel jumps when dragging.
        left, top = math.floor(self.x * width), math.floor(self.y * height)
        right = min(width, math.ceil((self.x + 1 / self.zoom) * width))
        bottom = min(height, math.ceil((self.y + 1 / self.zoom) * height))
        return left, top, right - left, bottom - top


@dataclass(frozen=True)
class DisplayImage:
    source: str
    geometry: tuple[int, int, int, int]
    bounds: tuple[int, int, int, int]
    overview: str = ''


def _fit_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    scale = min(max_width / width, max_height / height)
    return max(1, int(width * scale)), max(1, int(height * scale))


def resize_frame(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = frame.shape
    target = _fit_size(width, height, max_width, max_height)
    if target == (width, height):
        return frame
    interpolation = cv2.INTER_NEAREST if target[0] > width or target[1] > height else cv2.INTER_AREA
    return cv2.resize(frame, target, interpolation=interpolation)


def _preview_bgr(pixels: np.ndarray, cmap: str, peak: float) -> np.ndarray:
    """Map the resized image directly to the encoder's three color channels."""
    if _get_cmap(cmap).N == 256 and pixels.dtype == np.float32 and math.isfinite(peak):
        # With an integer ADC peak, every k * peak / 256 boundary is exact
        # in float32. Fractional peaks need the original double precision.
        dtype = np.float32 if peak <= 65536 and peak.is_integer() else np.float64
        indices = np.divide(pixels, peak / 256, dtype=dtype)
        np.clip(indices, 0, 255, out=indices)
        if indices.min() >= 0:  # NaNs use the colormap's bad color below.
            return cv2.applyColorMap(indices.astype(np.uint8), _bgr_table(cmap))
    return cv2.cvtColor(frame_to_rgba(pixels, cmap, 0, peak), cv2.COLOR_RGBA2BGR)


def _encode(pixels: np.ndarray, cmap: str, peak: float, *, lossless: bool = False) -> str:
    bgr = _preview_bgr(pixels, cmap, peak)
    if lossless:
        ok, data = cv2.imencode('.png', bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        mime = 'image/png'
    else:
        ok, data = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        mime = 'image/jpeg'
    if not ok:
        raise RuntimeError('Cannot encode display image')
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def _overview(frame: np.ndarray) -> np.ndarray:
    # The tiny destination limits OpenCV's parallelism on large frames.
    # Make the first pass at 4x the overview dimensions, then average 4x4 blocks.
    height, width = frame.shape
    mw, mh = _fit_size(width, height, min(192, width), min(144, height))
    if 4 * mw <= width and 4 * mh <= height:
        frame = cv2.resize(frame, (4 * mw, 4 * mh), interpolation=cv2.INTER_AREA)
    return resize_frame(frame, mw, mh)


def encode_display_image(frame: np.ndarray, max_width: int, max_height: int, cmap: str,
                         view: Viewport = Viewport(), peak: float | None = None) -> DisplayImage:
    """Use the live full-ROI peak even if the brightest pixel is off screen."""
    height, width = frame.shape
    size = _fit_size(width, height, max_width, max_height)
    peak = max(float(np.max(frame) if peak is None else peak), 1.0)
    x, y, w, h = view.bounds(width, height)
    pixels = frame[y:y + h, x:x + w]
    # Never transmit enlarged pixels. The client magnifies the native grid.
    native = w <= size[0] and h <= size[1]
    if not native:
        pixels = cv2.resize(pixels, (min(w, size[0]), min(h, size[1])), interpolation=cv2.INTER_AREA)
    overview = _encode(_overview(frame), cmap, peak) if view.zoom > 1 else ''
    # Keep neighboring native pixels distinct at high zoom without paying
    # the cost of a full-frame PNG for the normal live view.
    source = _encode(pixels, cmap, peak, lossless=view.zoom > 1 and native and pixels.size <= 256_000)
    return DisplayImage(source, (*size, width, height), (x, y, w, h), overview)


def overlay_font_size(requested: int, delta: str, width: int, height: int) -> int:
    """Keep a long diameter delta inside the SVG at the current display size."""
    if not delta:
        return requested
    # Reserve both margins and allow for the wider symbols in bold Δ labels.
    available = (width - 24) / (len(delta) * .62)
    return max(1, min(requested, int(available), int(height / 1.5)))


def render_overlay(result: BeamResult, geometry: tuple[int, int, int, int],
                   reference: Reference | None, delta: str, font_size: int,
                   *, metric: str | None = None, markers: BeamMarkers = BeamMarkers()) -> str:
    width, height, frame_width, frame_height = geometry
    sx, sy = width / frame_width, height / frame_height

    def scaled(r: Reference) -> Reference:
        # Integer coordinates name pixel centers, SVG coordinates name edges.
        return replace(r, centroid_x=(r.centroid_x + .5) * sx, centroid_y=(r.centroid_y + .5) * sy,
                       gauss_wx=r.gauss_wx * sx, gauss_wy=r.gauss_wy * sy,
                       d4sigma_wx=r.d4sigma_wx * sx, d4sigma_wy=r.d4sigma_wy * sy,
                       fwhm_x=r.fwhm_x * sx, fwhm_y=r.fwhm_y * sy)

    live = (make_svg_overlay(scaled(Reference.measured(result)), width, height, metric=metric, markers=markers)
            if result.integration.accepted else '')
    fixed = make_svg_overlay(scaled(reference), width, height, cross='magenta',
                             ellipse_c='magenta', axis_c='magenta', width='1.5',
                             metric=metric, markers=markers) if reference else ''
    window = ''
    if markers.integration_window and result.integration.box is not None:
        # The slice bounds are pixel edges. Even with averaging, this is the
        # current frame's last integrated rectangle, including skipped attempts.
        x, y, w, h = result.integration.box
        window = (f'<rect x="{x * sx}" y="{y * sy}" width="{w * sx}" height="{h * sy}" '
                  f'fill="none" stroke="{INTEGRATION_WINDOW_COLOR}" stroke-width="1.5" stroke-dasharray="7 5"/>')
    shapes = window + fixed + live
    # A second, non-scaling stroke stays one screen pixel wider on each side.
    # A drop-shadow inside the transformed group would grow with magnification.
    marks = f'<g class="beam-marks"><g class="beam-outline">{shapes}</g>{shapes}</g>' if shapes else ''
    # Delta text depends on the measurement and reference, even if both are hidden.
    if not (result.integration.accepted and reference and delta):
        return marks
    text = (f'<text x="12" y="{font_size * 1.2}" font-size="{font_size}" font-weight="bold" '
            f'fill="white" stroke="black" stroke-width="3" '
            f'paint-order="stroke">{escape(delta)}</text>')
    return marks + text
