"""Raw image resampling, color mapping, JPEG encoding and SVG overlays."""

import base64
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import cv2
from matplotlib import colormaps
import numpy as np

from .application_state import Reference
from .beam_analysis import BeamResult
from .presentation import image_axis_angle_degrees

COLORMAPS = ['inferno', 'viridis', 'plasma', 'magma', 'gray', 'hot', 'jet']


@lru_cache(maxsize=len(COLORMAPS))
def _get_cmap(name: str):
    return colormaps[name]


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
    f /= vmax - vmin
    np.clip(f, 0, 1, out=f)
    # Convert the small colormap table to bytes before indexing it. Avoid
    # allocating and scaling a full-resolution four-channel float64 image.
    return _get_cmap(cmap_name)(f, bytes=True)


def make_svg_overlay(result, img_w: int, img_h: int,
                     cross='lime', ellipse_c='yellow', axis_c='cyan',
                     width='1') -> str:
    """Build SVG overlay: crosshair + ellipse + major/minor axis lines.

    Coordinates are in the display image space (after downscaling).
    """
    cx = result.centroid_x
    cy = result.centroid_y
    # Use Gaussian widths if available, otherwise D4σ
    if result.gauss_r2 > 0 and result.gauss_wx > 0:
        # Gaussian widths are internal 1/e² radii (2σ).
        wm = result.gauss_wx
        wn = result.gauss_wy
        theta = result.gauss_theta
    else:
        wm = result.d4sigma_wx / 2.0
        wn = result.d4sigma_wy / 2.0
        theta = result.d4sigma_theta
    angle_deg = image_axis_angle_degrees(theta)

    # Centroid marker
    svg = (
        f'<circle cx="{cx}" cy="{cy}" r="3" fill="none" stroke="{cross}" stroke-width="{width}"/>'
    )

    # If no beam shape data (manual reference): draw full-screen crosshair
    if wm <= 0 or wn <= 0:
        sw = float(width) + 0.5
        svg += (
            f'<line x1="0" y1="{cy}" x2="{img_w}" y2="{cy}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
            f'<line x1="{cx}" y1="0" x2="{cx}" y2="{img_h}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
        )

    # Ellipse and axis lines (whenever we have valid widths)
    elif wm > 1 and wn > 1:
        svg += (
            f'<ellipse cx="{cx}" cy="{cy}" rx="{wm}" ry="{wn}" '
            f'transform="rotate({angle_deg} {cx} {cy})" '
            f'fill="none" stroke="{ellipse_c}" stroke-width="{width}"/>'
        )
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
class DisplayImage:
    source: str
    geometry: tuple[int, int, int, int]


def resize_frame(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = frame.shape
    scale = min(max_width / width, max_height / height)
    target = max(1, int(width * scale)), max(1, int(height * scale))
    if target == (width, height):
        return frame
    interpolation = cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA
    return cv2.resize(frame, target, interpolation=interpolation)


def encode_display_image(frame: np.ndarray, max_width: int, max_height: int,
                         cmap: str) -> DisplayImage:
    """Encode only the raw ROI. Units, cursor and vector overlays are independent."""
    resized = resize_frame(frame, max_width, max_height)
    rgba = frame_to_rgba(resized, cmap)
    ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError('Cannot encode display image')
    source = 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode('ascii')
    return DisplayImage(source, (*resized.shape[::-1], *frame.shape[::-1]))


def overlay_font_size(requested: int, delta: str, width: int, height: int) -> int:
    """Keep a long diameter delta inside the SVG at the current display size."""
    if not delta:
        return requested
    # Reserve both margins and allow for the wider symbols in bold Δ labels.
    available = (width - 24) / (len(delta) * .62)
    return max(1, min(requested, int(available), int(height / 1.5)))


def render_overlay(result: BeamResult, geometry: tuple[int, int, int, int],
                   reference: Reference | None, delta: str, font_size: int) -> str:
    width, height, frame_width, frame_height = geometry
    sx, sy = width / frame_width, height / frame_height

    def scaled(r: Reference) -> Reference:
        return replace(r, centroid_x=r.centroid_x * sx, centroid_y=r.centroid_y * sy,
                       gauss_wx=r.gauss_wx * sx, gauss_wy=r.gauss_wy * sy,
                       d4sigma_wx=r.d4sigma_wx * sx, d4sigma_wy=r.d4sigma_wy * sy)

    live = (make_svg_overlay(scaled(Reference.measured(result)), width, height)
            if result.integration.accepted else '')
    if reference is None:
        return live
    fixed = make_svg_overlay(scaled(reference), width, height, cross='magenta',
                             ellipse_c='magenta', axis_c='magenta', width='1.5')
    if not live:
        return fixed
    text = (f'<text x="12" y="{font_size * 1.2}" font-size="{font_size}" font-weight="bold" '
            f'fill="white" stroke="black" stroke-width="3" '
            f'paint-order="stroke">{delta}</text>')
    return fixed + live + text
