"""Laser beam analysis — centroid, Gaussian fitting, beam widths.

Pure numpy/scipy. No MVS SDK dependency — testable with synthetic data.

The primary width method is 2D elliptical Gaussian fitting, which directly
yields major/minor axis 1/e² widths and rotation angle.
D4σ (ISO 11146) is provided as a secondary estimate.

Background subtraction: provide a dark frame (same exposure/gain as the
beam image, but with the laser blocked).  If dark_frame is None, no
background subtraction is performed.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import center_of_mass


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

    # Background-subtracted frame
    frame: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _prepare(img: np.ndarray, dark_frame: np.ndarray | None,
             threshold: float = 0.0) -> np.ndarray:
    """Sanitize, optionally subtract dark frame, apply noise threshold.

    Returns float64 copy.
    """
    img = img.astype(np.float64, copy=True)
    np.nan_to_num(img, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    img = np.maximum(img, 0.0)

    if dark_frame is not None:
        dark = dark_frame.astype(np.float64)
        img = img - dark
        img = np.maximum(img, 0.0)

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
) -> tuple[str, ...]:
    """Return image edges carrying significant processed analysis signal.

    The check follows the same background-subtracted, thresholded image used by
    the measurement metrics. An edge is reported when any pixel on it reaches
    ``relative_edge_threshold`` of that image's peak. This is a conservative
    reliability warning, not proof that the optical beam is clipped.
    """
    peak = float(np.max(analysis_image))
    if peak <= 0.0:
        return ()
    edge_threshold = relative_edge_threshold * peak
    edge_arrays = (
        ("top", analysis_image[0, :]),
        ("right", analysis_image[:, -1]),
        ("bottom", analysis_image[-1, :]),
        ("left", analysis_image[:, 0]),
    )
    return tuple(
        edge_name
        for edge_name, edge_values in edge_arrays
        if bool(np.any(edge_values >= edge_threshold))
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
    img = _prepare(frame, dark_frame, threshold)
    total = img.sum()
    if total == 0:
        h, w = frame.shape
        return w / 2.0, h / 2.0
    cy, cx = center_of_mass(img)
    return float(cx), float(cy)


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
    img = _prepare(frame, dark_frame, threshold)
    total = img.sum()
    if total == 0:
        return 0.0, 0.0, 0.0

    h, w = img.shape
    y_idx, x_idx = np.indices((h, w))

    cx = np.sum(x_idx * img) / total
    cy = np.sum(y_idx * img) / total

    dx = x_idx - cx
    dy = y_idx - cy

    var_x = np.sum(dx * dx * img) / total
    var_y = np.sum(dy * dy * img) / total
    var_xy = np.sum(dx * dy * img) / total

    cov = np.array([[var_x, var_xy], [var_xy, var_y]])
    eigvals = np.linalg.eigvalsh(cov)

    # eigvalsh returns ascending eigenvalues.  The public contract is
    # major-axis diameter first; the analytic theta below is also the
    # major-axis direction in image coordinates.
    wx = 4.0 * np.sqrt(max(eigvals[1], 0))
    wy = 4.0 * np.sqrt(max(eigvals[0], 0))
    theta = 0.5 * np.arctan2(2.0 * var_xy, var_x - var_y)

    return float(wx), float(wy), float(theta)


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
        if len(above) < 2:
            return 0.0
        left = float(above[0])
        right = float(above[-1])
        if left > 0:
            frac = (half - v[int(left) - 1]) / (v[int(left)] - v[int(left) - 1] + 1e-15)
            left = left - 1.0 + frac
        if right < len(v) - 1:
            frac = (half - v[int(right)]) / (v[int(right) + 1] - v[int(right)] + 1e-15)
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

    h, w = img.shape
    if w < 4 or h < 4:
        return (w / 2.0, h / 2.0, 1.0, 1.0, 0.0, 1.0, 0.0), 0.0

    # Skip fit if there's no meaningful signal (dark frame / pure noise)
    # Use peak-to-median ratio: a real laser spot dominates the frame median
    peak = float(np.max(img))
    median = float(np.median(img))
    if peak < 20.0 or peak < median * 3.0:
        return (w / 2.0, h / 2.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0

    # --- Initial guess from moments ---
    cx0, cy0 = centroid(img)
    wx_d4, wy_d4, theta0 = d4sigma_width(img)
    sigma_x0 = max(wx_d4 / 4.0, 0.5)
    sigma_y0 = max(wy_d4 / 4.0, 0.5)
    amplitude0 = float(np.max(img))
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

    # R² on full image
    y_idx, x_idx = np.indices((h, w))
    z_pred = _gaussian_2d((x_idx.ravel(), y_idx.ravel()),
                          cx_fit, cy_fit, a_fit, b_fit, c_fit,
                          amp_fit, off_fit)
    ss_res = np.sum((img.ravel() - z_pred) ** 2)
    ss_tot = np.sum((img.ravel() - np.mean(img)) ** 2)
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

    cx, cy = centroid(img)
    wx_d4, wy_d4, th_d4 = d4sigma_width(img)
    fwhm_x_v, fwhm_y_v = fwhm_slice(img, cx, cy)

    raw_frame = (frame if full_resolution_raw_frame is None
                 else full_resolution_raw_frame)
    peak = float(np.max(raw_frame))
    saturated_pixel_count = _count_saturated_pixels(
        raw_frame,
        raw_adc_max_value,
        raw_peak_value=peak,
    )
    clipped_edges = _find_clipped_edges(img)
    pixel_area_ratio = raw_frame.size / frame.size
    power = float(np.sum(prethreshold_img) * pixel_area_ratio)
    ellip = (min(wx_d4, wy_d4) / max(wx_d4, wy_d4)
             if max(wx_d4, wy_d4) > 0 else 1.0)

    h, w = img.shape
    cx_i = int(round(np.clip(cx, 0, w - 1)))
    cy_i = int(round(np.clip(cy, 0, h - 1)))
    row_profile = img[cy_i, :].copy()
    col_profile = img[:, cx_i].copy()

    if do_gaussian_fit:
        (gc_x, gc_y, gw_x, gw_y, gth, gamp, goff), gr2 = \
            fit_gaussian_2d(frame, dark_frame, threshold)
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
        saturated_pixel_count=saturated_pixel_count,
        clipped_edges=clipped_edges,
        row_profile_y=np.arange(h, dtype=np.float64),
        row_profile_values=col_profile,
        col_profile_x=np.arange(w, dtype=np.float64),
        col_profile_values=row_profile,
        frame=img.astype(np.float32),
    )
