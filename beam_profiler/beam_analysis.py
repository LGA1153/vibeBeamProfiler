"""Laser beam analysis — centroid, Gaussian fitting, beam widths.

Native-pixel moments use OpenCV. No camera SDK dependency.

The live application uses D4σ moments and slice FWHM by default. The optional
2D elliptical Gaussian fit provides major/minor 1/e² radii and rotation angle.

Background subtraction: provide a dark frame (same exposure/gain as the
beam image, but with the laser blocked).  If dark_frame is None, no
background subtraction is performed.
"""

from dataclasses import dataclass
import threading
import warnings

import cv2
import numpy as np
from scipy.optimize import curve_fit

from .integration import Integration, Moments, integrate, moments


@dataclass
class BeamResult:
    """All beam analysis results for one frame.

    Position / width values are in pixel units.
    Gaussian fit gives 1/e² half-widths (2σ).
    D4σ gives ISO 11146 second-moment width (4σ).
    """

    centroid_x: float
    centroid_y: float

    # Gaussian fit — 1/e² half-widths on principal axes (pixels)
    gauss_cx: float
    gauss_cy: float
    gauss_wx: float          # 1/e² half-width, major axis
    gauss_wy: float          # 1/e² half-width, minor axis
    gauss_theta: float       # rotation angle (radians)
    gauss_amplitude: float
    gauss_offset: float
    gauss_r2: float          # R² of fit

    # D4σ widths (ISO 11146) — pixels
    d4sigma_wx: float        # major axis
    d4sigma_wy: float        # minor axis
    d4sigma_theta: float     # rotation angle (radians)

    # Slice-based FWHM
    fwhm_x: float
    fwhm_y: float

    # Scalars
    peak_fluence: float
    total_power: float
    ellipticity: float       # minor/major (always ≤ 1)

    # Measurement reliability warnings for the latest frame
    saturated_pixel_count: int | None = None
    clipped_edges: tuple[str, ...] = ()

    # Slice profiles for display
    row_profile_y: np.ndarray | None = None
    row_profile_values: np.ndarray | None = None
    col_profile_x: np.ndarray | None = None
    col_profile_values: np.ndarray | None = None

    # Processed image for standalone calls, original camera ROI for live results.
    frame: np.ndarray | None = None
    integration: Integration = Integration()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _clean_dark(dark: np.ndarray) -> np.ndarray:
    """Keep valid background views shared. Never edit captured pixels in place."""
    if dark.min() >= 0 and np.isfinite(dark.max()):
        return dark
    clean = np.nan_to_num(dark, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(clean, 0, out=clean)


def _prepare(img: np.ndarray, dark_frame: np.ndarray | None,
             threshold: float = 0.0) -> np.ndarray:
    """Sanitize, optionally subtract dark frame, apply noise threshold.

    Returns float64 copy.
    """
    img = img.astype(np.float64, copy=True)
    np.nan_to_num(img, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(img, 0.0, out=img)

    if dark_frame is not None:
        img -= _clean_dark(dark_frame)
        np.maximum(img, 0.0, out=img)

    if threshold > 0:
        img[img < threshold] = 0.0

    return img


def _count_saturated_pixels(
    raw_frame: np.ndarray,
    raw_adc_max_value: float | None,
    *,
    raw_peak_value: float,
) -> int | None:
    """Count full-scale raw pixels, or return None when full scale is unknown."""
    if raw_adc_max_value is None:
        return None
    raw_adc_max_value = float(raw_adc_max_value)
    if not np.isfinite(raw_adc_max_value) or raw_adc_max_value <= 0.0:
        raise ValueError("raw_adc_max_value must be finite and positive")
    if raw_peak_value < raw_adc_max_value:
        return 0
    return int(np.count_nonzero(raw_frame >= raw_adc_max_value))


def _find_clipped_edges(
    analysis_image: np.ndarray,
    relative_edge_threshold: float = 0.05,
    *,
    peak: float | None = None,
    threshold: float = 0.0,
) -> tuple[str, ...]:
    """Return image edges carrying significant processed analysis signal.

    The check follows the same background-subtracted, thresholded image used by
    the measurement metrics. An edge is reported when any pixel on it reaches
    ``relative_edge_threshold`` of that image's peak. This is a conservative
    reliability warning, not proof that the optical beam is clipped.
    """
    if peak is None:
        peak = float(np.max(analysis_image))
    if peak <= 0.0 or peak < threshold:
        return ()
    edge_threshold = max(threshold, relative_edge_threshold * peak)
    edge_arrays = (
        ("top", analysis_image[0, :]),
        ("right", analysis_image[:, -1]),
        ("bottom", analysis_image[-1, :]),
        ("left", analysis_image[:, 0]),
    )
    return tuple(
        edge_name
        for edge_name, edge_values in edge_arrays
        if float(edge_values.max()) >= edge_threshold
    )


def _gaussian_2d(coords: np.ndarray, cx: float, cy: float,
                 a: float, b: float, c: float,
                 amplitude: float, offset: float) -> np.ndarray:
    """2D elliptical Gaussian on a flat background.

    f(x,y) = A * exp(-(a*(x-cx)^2 + 2*b*(x-cx)*(y-cy) + c*(y-cy)^2)) + offset

    where the major axis points along (cosθ, sinθ) in image coordinates:
      a = cos²θ/(2σx²) + sin²θ/(2σy²)
      b = sin(2θ)/(4σx²) - sin(2θ)/(4σy²)
      c = sin²θ/(2σx²) + cos²θ/(2σy²)
    """
    x, y = coords
    dx = x - cx
    dy = y - cy
    arg = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy
    # Clamp arg: if the quadratic form goes negative (non-physical params
    # during fitting), exp(-arg) = exp(|arg|) would overflow.
    return amplitude * np.exp(-np.clip(arg, -700.0, 700.0)) + offset


def _abc_to_widths_theta(a: float, b: float, c: float):
    """Quadratic-form (a,b,c) → (wx, wy, theta).

    wx, wy are 1/e² half-widths (2σ). theta in radians.
    wx ≥ wy (major axis first).
    """
    M = np.array([[a, b], [b, c]])
    eigvals, eigvecs = np.linalg.eigh(M)
    # An unconstrained fit can have high R² on a stripe without a closed ellipse.
    if not np.all(np.isfinite(eigvals)) or eigvals[0] <= 0.0:
        raise ValueError('Gaussian quadratic form must be positive definite')
    sigma_major = 1.0 / np.sqrt(2.0 * max(eigvals[0], 1e-15))
    sigma_minor = 1.0 / np.sqrt(2.0 * max(eigvals[1], 1e-15))
    wx = 2.0 * sigma_major
    wy = 2.0 * sigma_minor
    theta = np.arctan2(eigvecs[1, 0], eigvecs[0, 0])
    return wx, wy, theta


def _widths_theta_to_abc(sigma_x: float, sigma_y: float, theta: float):
    """Inverse: (sigma_x, sigma_y, theta) → (a, b, c)."""
    ct = np.cos(theta)
    st = np.sin(theta)
    a = ct * ct / (2 * sigma_x * sigma_x) + st * st / (2 * sigma_y * sigma_y)
    b = st * ct / (2 * sigma_x * sigma_x) - st * ct / (2 * sigma_y * sigma_y)
    c = st * st / (2 * sigma_x * sigma_x) + ct * ct / (2 * sigma_y * sigma_y)
    return a, b, c


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def centroid(frame: np.ndarray,
             dark_frame: np.ndarray | None = None,
             threshold: float = 0.0) -> tuple[float, float]:
    """Center-of-mass centroid.

    Args:
        frame: 2D float array (H, W).
        dark_frame: Optional dark frame for pixel-by-pixel subtraction.
        threshold: Pixels below this value after subtraction are zeroed.

    Returns:
        (cx, cy) in pixels (x=column, y=row).
    """
    stats = moments(_prepare(frame, dark_frame, threshold))
    if stats is None:
        h, w = frame.shape
        return w / 2.0, h / 2.0
    return stats.x, stats.y


def d4sigma_width(frame: np.ndarray,
                  dark_frame: np.ndarray | None = None,
                  threshold: float = 0.0) -> tuple[float, float, float]:
    """ISO 11146 D4σ beam width.

    Second-moment covariance of the intensity distribution.
    D4σ width = 4 × standard deviation along each principal axis.

    Note: this is sensitive to the full image extent including noise.
    The Gaussian fit is usually more robust for width measurement.

    Returns:
        (wx, wy, theta) — D4σ widths (pixels), rotation angle (radians).
    """
    stats = moments(_prepare(frame, dark_frame, threshold))
    return stats.ellipse if stats else (0.0, 0.0, 0.0)


def fwhm_slice(frame: np.ndarray,
               cx: float, cy: float) -> tuple[float, float]:
    """FWHM from horizontal and vertical slices through centroid.

    Returns:
        (fwhm_x, fwhm_y) in pixels.
    """
    h, w = frame.shape
    cx_i = int(round(np.clip(cx, 0, w - 1)))
    cy_i = int(round(np.clip(cy, 0, h - 1)))

    def _fwhm(vec: np.ndarray) -> float:
        v = vec.astype(np.float64)
        half = (v.max() + v.min()) / 2.0
        above = np.where(v >= half)[0]
        if not len(above):
            return 0.0
        # A single sample above half height can have a crossing on each side.
        # Each outside neighbour is strictly below half height.
        left = float(above[0])
        right = float(above[-1])
        if left > 0:
            frac = (half - v[int(left) - 1]) / (v[int(left)] - v[int(left) - 1])
            left = left - 1.0 + frac
        if right < len(v) - 1:
            frac = (half - v[int(right)]) / (v[int(right) + 1] - v[int(right)])
            right = right + frac
        return float(right - left)

    return _fwhm(frame[cy_i, :]), _fwhm(frame[:, cx_i])


def fit_gaussian_2d(frame: np.ndarray,
                    dark_frame: np.ndarray | None = None,
                    threshold: float = 0.0) -> tuple[tuple, float]:
    """Fit 2D elliptical Gaussian — the recommended method for beam width.

    Parameters (7): cx, cy, a, b, c, amplitude, offset.
    Returns 1/e² half-widths on major/minor axes and rotation angle.

    Args:
        frame: 2D float array (H, W).
        dark_frame: Optional dark frame for subtraction before fitting.
        threshold: Pixels below this value after subtraction are zeroed.

    Returns:
        ((cx, cy, wx, wy, theta, amplitude, offset), r_squared)
        wx, wy are 1/e² half-widths (2σ) in pixels.
    """
    img = _prepare(frame, dark_frame, threshold)
    return _fit_gaussian(img, moments(img))


def _fit_gaussian(img: np.ndarray, stats: Moments | None) -> tuple[tuple, float]:
    h, w = img.shape
    if w < 4 or h < 4:
        return (w / 2.0, h / 2.0, 1.0, 1.0, 0.0, 1.0, 0.0), 0.0

    # Skip fit if there's no meaningful signal (dark frame / pure noise)
    # Use peak-to-median ratio: a real laser spot dominates the frame median
    peak = float(np.max(img))
    if stats is None or peak < 20.0 or peak < float(np.median(img)) * 3.0:
        return (w / 2.0, h / 2.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0

    # --- Initial guess from moments ---
    cx0, cy0 = stats.x, stats.y
    wx_d4, wy_d4, theta0 = stats.ellipse
    sigma_x0 = max(wx_d4 / 4.0, 0.5)
    sigma_y0 = max(wy_d4 / 4.0, 0.5)
    amplitude0 = peak
    offset0 = 0.0  # dark frame already subtracted

    a0, b0, c0 = _widths_theta_to_abc(sigma_x0, sigma_y0, theta0)
    p0 = [cx0, cy0, a0, b0, c0, amplitude0, offset0]

    # --- Optional downsampling for speed ---
    max_dim = 256
    if max(w, h) > max_dim:
        step = max(1, max(w, h) // max_dim)
        img_small = img[::step, ::step]
        sh, sw = img_small.shape
        scale = float(step)
        y_idx, x_idx = np.indices((sh, sw))
        p0_s = [cx0 / scale, cy0 / scale,
                a0 * scale * scale, b0 * scale * scale, c0 * scale * scale,
                amplitude0, offset0]
        coords = (x_idx.ravel(), y_idx.ravel())
        z_data = img_small.ravel()
    else:
        y_idx, x_idx = np.indices((h, w))
        coords = (x_idx.ravel(), y_idx.ravel())
        z_data = img.ravel()
        p0_s = p0
        scale = 1.0

    # --- Levenberg-Marquardt fit ---
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            popt, _ = curve_fit(
                _gaussian_2d, coords, z_data,
                p0=p0_s, method='lm', maxfev=2000,
            )
        cx_fit, cy_fit, a_fit, b_fit, c_fit, amp_fit, off_fit = popt

        if scale != 1.0:
            cx_fit *= scale
            cy_fit *= scale
            a_fit /= (scale * scale)
            b_fit /= (scale * scale)
            c_fit /= (scale * scale)

        wx_fit, wy_fit, theta_fit = _abc_to_widths_theta(a_fit, b_fit, c_fit)
    except (RuntimeError, ValueError, TypeError, np.linalg.LinAlgError):
        return (cx0, cy0, 2.0 * sigma_x0, 2.0 * sigma_y0, theta0, amplitude0, offset0), 0.0

    # Evaluate every measured pixel without allocating full sensor coordinate grids.
    ss_res = 0.0
    for start in range(0, h, 128):
        rows = img[start:start+128]
        y_idx, x_idx = np.ogrid[start:start+len(rows), :w]
        predicted = _gaussian_2d((x_idx, y_idx), cx_fit, cy_fit, a_fit, b_fit,
                                 c_fit, amp_fit, off_fit)
        ss_res += np.sum((rows - predicted) ** 2)
    ss_tot = np.var(img, dtype=np.float64) * img.size
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return (cx_fit, cy_fit, wx_fit, wy_fit, theta_fit, amp_fit, off_fit), float(r2)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def analyze_frame(frame: np.ndarray,
                  dark_frame: np.ndarray | None = None,
                  do_gaussian_fit: bool = True,
                  threshold: float = 0.0,
                  *,
                  full_resolution_raw_frame: np.ndarray | None = None,
                  raw_adc_max_value: float | None = None,
                  ) -> BeamResult:
    """Run full beam analysis on a single frame.

    Args:
        frame: 2D float32/float64 array (H, W) — raw pixel values.
        dark_frame: Optional dark frame (same exposure/gain, laser blocked).
                    Subtracted pixel-by-pixel to remove background.
        do_gaussian_fit: Whether to run 2D Gaussian fitting.
                         Set False for fast centroid + D4σ only.
        threshold: Pixels below this value (after dark subtraction)
                   are zeroed. 0 = no threshold.
        full_resolution_raw_frame: Optional raw acquisition frame before live
                   analysis downsampling. Its maximum supplies Peak, and its
                   pixel-count ratio compensates Power for downsampling. When
                   omitted, ``frame`` is treated as the full-resolution input.
        raw_adc_max_value: Optional ADC full-scale count for the raw frame.
                   When provided, raw full-scale pixels are counted for the
                   saturation warning. ``None`` means full scale is unknown.

    Returns:
        BeamResult with all metrics.
    """
    prethreshold_img = _prepare(frame, dark_frame, threshold=0.0)
    if threshold > 0:
        img = prethreshold_img.copy()
        img[img < threshold] = 0.0
    else:
        img = prethreshold_img

    raw_frame = (frame if full_resolution_raw_frame is None
                 else full_resolution_raw_frame)
    peak = float(np.max(raw_frame))
    if not np.isfinite(peak):
        raw_frame = _prepare(raw_frame, None)
        peak = float(raw_frame.max())
    pixel_area_ratio = raw_frame.size / frame.size
    power = float(np.sum(prethreshold_img) * pixel_area_ratio)
    result = _measure(img, moments(img), do_gaussian_fit, Integration(), peak, power)
    result.saturated_pixel_count = _count_saturated_pixels(
        raw_frame, raw_adc_max_value, raw_peak_value=peak)
    result.clipped_edges = _find_clipped_edges(img)
    attach_profiles(result, img)
    result.frame = img.astype(np.float32)
    return result


_scratch = threading.local()


def _subtract_dark(raw: np.ndarray, dark: np.ndarray) -> np.ndarray:
    # One private buffer per analysis thread. Never publish it or mutate either
    # camera array. Allocating a new 20 MP float32 image per frame is costly.
    dtype = np.result_type(raw, dark)
    buffer = getattr(_scratch, 'residual', None)
    if buffer is None or buffer.shape != raw.shape or buffer.dtype != dtype:
        _scratch.residual = buffer = np.empty(raw.shape, dtype)
    return np.subtract(raw, dark, out=buffer)


def analyze_adaptive_frame(frame: np.ndarray, dark_frame: np.ndarray | None,
                           threshold: float, do_gaussian_fit: bool,
                           raw_adc_max_value: float,
                           empty_shape: tuple[int, int]) -> BeamResult:
    """Native adaptive metrics with full-ROI power, saturation and boundary checks."""
    # Finite nonnegative camera frames need no scratch copy without a dark frame.
    raw = frame if frame.dtype in (np.float32, np.float64) else frame.astype(np.float32)
    low, peak, _, _ = cv2.minMaxLoc(raw)
    if low < 0 or not np.isfinite(peak):
        raw = _prepare(raw, None)
        peak = float(raw.max())
    if dark_frame is None:
        _scratch.residual = None
        signed = raw
    else:
        signed = _subtract_dark(raw, _clean_dark(dark_frame))
    row_peaks = signed.max(axis=1)
    if not np.all(np.isfinite(row_peaks)):
        signed = np.nan_to_num(signed, nan=0, neginf=0, posinf=0)
        row_peaks = signed.max(axis=1)
    info, stats, img = integrate(signed, row_peaks, threshold)
    if dark_frame is not None:
        # Detection has used the signed noise. Power includes every positive
        # residual in the camera ROI before the user's absolute threshold.
        cv2.threshold(signed, 0, 0, cv2.THRESH_TOZERO, dst=signed)
    power = cv2.sumElems(signed)[0]
    edges = _find_clipped_edges(signed, peak=float(row_peaks.max()), threshold=threshold)
    if img is None:
        # Keep the previous zero-signal geometry, even for very thin camera ROIs.
        shape = empty_shape if info.status == 'empty' else frame.shape
        img = np.broadcast_to(np.float32(0), shape)
    result = _measure(img, stats, do_gaussian_fit, info, peak, power)
    result.saturated_pixel_count = _count_saturated_pixels(
        raw, raw_adc_max_value, raw_peak_value=peak)
    result.clipped_edges = edges
    return result


def attach_profiles(result: BeamResult, image: np.ndarray) -> None:
    """Use the full live frame for display, independent of the integration box."""
    height, width = image.shape
    x = int(round(np.clip(result.centroid_x, 0, width - 1)))
    y = int(round(np.clip(result.centroid_y, 0, height - 1)))
    result.row_profile_y = np.arange(height, dtype=np.float64)
    result.row_profile_values = image[:, x].astype(np.float64)
    result.col_profile_x = np.arange(width, dtype=np.float64)
    result.col_profile_values = image[y, :].astype(np.float64)


def _measure(img: np.ndarray, stats: Moments | None, do_gaussian_fit: bool,
             info: Integration, peak: float, power: float) -> BeamResult:
    """Measure slices and fit in local pixels, return positions in the camera ROI."""
    x, y = info.box[:2] if info.box else (0, 0)
    cx, cy = (stats.x, stats.y) if stats else (img.shape[1] / 2, img.shape[0] / 2)
    wx_d4, wy_d4, th_d4 = stats.ellipse if stats else (0.0, 0.0, 0.0)
    ellip = wy_d4 / wx_d4 if wx_d4 > 0 else 1.0
    # Round in the same coordinate system as the raw profiles. Translating
    # first can change which pixel wins a half-integer tie.
    fwhm_x_v, fwhm_y_v = fwhm_slice(img, round(cx) - x, round(cy) - y)

    if do_gaussian_fit and (info.accepted or info.status == 'empty'):
        local = Moments(cx - x, cy - y, stats.xx, stats.yy, stats.xy) if stats else None
        (gc_x, gc_y, gw_x, gw_y, gth, gamp, goff), gr2 = _fit_gaussian(img, local)
        gc_x += x
        gc_y += y
    else:
        gc_x = gc_y = gw_x = gw_y = gth = gamp = goff = gr2 = 0.0

    return BeamResult(
        centroid_x=cx,
        centroid_y=cy,
        gauss_cx=gc_x,
        gauss_cy=gc_y,
        gauss_wx=gw_x,
        gauss_wy=gw_y,
        gauss_theta=gth,
        gauss_amplitude=gamp,
        gauss_offset=goff,
        gauss_r2=gr2,
        d4sigma_wx=wx_d4,
        d4sigma_wy=wy_d4,
        d4sigma_theta=th_d4,
        fwhm_x=fwhm_x_v,
        fwhm_y=fwhm_y_v,
        peak_fluence=peak,
        total_power=power,
        ellipticity=ellip,
        integration=info,
    )
