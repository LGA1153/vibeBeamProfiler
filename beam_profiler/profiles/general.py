"""Model-free (general) beam metrics.

Centroid, FWHM by slices, 1/e² contour, knife-edge equivalent width.
These work on any beam profile without assuming a model.
"""

import numpy as np
from scipy.ndimage import center_of_mass


def centroid(img: np.ndarray, dark_frame: np.ndarray | None = None) -> tuple[float, float]:
    """Center-of-mass centroid with optional dark frame subtraction."""
    arr = np.maximum(img.astype(np.float64), 0.0)
    if dark_frame is not None:
        arr = arr - dark_frame.astype(np.float64)
        arr = np.maximum(arr, 0.0)
    total = arr.sum()
    if total == 0:
        h, w = img.shape
        return w / 2.0, h / 2.0
    cy, cx = center_of_mass(arr)
    return float(cx), float(cy)


def fwhm_by_slice(img: np.ndarray, cx: float, cy: float) -> dict:
    """FWHM measured from horizontal and vertical slices through centroid."""
    h, w = img.shape
    cx_i = int(round(np.clip(cx, 0, w - 1)))
    cy_i = int(round(np.clip(cy, 0, h - 1)))

    row = img[cy_i, :].astype(np.float64)
    col = img[:, cx_i].astype(np.float64)

    def _fwhm(vec):
        half_max = (vec.max() + vec.min()) / 2.0
        above = np.where(vec >= half_max)[0]
        if len(above) < 2:
            return 0.0, None, None
        left = float(above[0])
        right = float(above[-1])
        if left > 0:
            frac = (half_max - vec[int(left) - 1]) / (vec[int(left)] - vec[int(left) - 1] + 1e-15)
            left = left - 1.0 + frac
        if right < len(vec) - 1:
            frac = (half_max - vec[int(right)]) / (vec[int(right) + 1] - vec[int(right)] + 1e-15)
            right = right + frac
        return float(right - left), float(left), float(right)

    fwhm_x, lx, rx = _fwhm(row)
    fwhm_y, ly, ry = _fwhm(col)

    return {
        'fwhm_x': fwhm_x,
        'fwhm_y': fwhm_y,
        'fwhm_x_boundaries': (lx, rx),
        'fwhm_y_boundaries': (ly, ry),
    }


def one_over_e2_contour(img: np.ndarray) -> dict:
    """1/e² contour — for near-Gaussian beams.

    Finds the contour at 1/e² (≈13.5% of peak for a zero-background Gaussian).
    Returns the equivalent diameter and fitted ellipse parameters.

    Args:
        img: 2D float array.
        threshold: Fraction of peak for noise floor (for centroid).

    Returns:
        dict with 'equiv_diameter', 'ellipse_wx', 'ellipse_wy', 'ellipse_theta'.
    """
    arr = np.maximum(img.astype(np.float64), 0.0)
    peak = arr.max()
    if peak == 0:
        return {'equiv_diameter': 0, 'ellipse_wx': 0, 'ellipse_wy': 0, 'ellipse_theta': 0}

    one_over_e2 = peak * 0.135335  # exp(-1)
    mask = arr >= one_over_e2
    area = np.sum(mask)
    if area < 4:
        return {'equiv_diameter': 0, 'ellipse_wx': 0, 'ellipse_wy': 0, 'ellipse_theta': 0}

    equiv_dia = 2.0 * np.sqrt(area / np.pi)

    # Fit ellipse to the contour mask
    cx0, cy0 = centroid(arr)
    h, w = img.shape
    y_idx, x_idx = np.indices((h, w))
    dx = x_idx - cx0
    dy = y_idx - cy0

    # Weighted moments of the mask
    m00 = np.sum(mask)
    m11 = np.sum(dx * dy * mask) / m00
    m20 = np.sum(dx * dx * mask) / m00
    m02 = np.sum(dy * dy * mask) / m00

    cov = np.array([[m20, m11], [m11, m02]])
    eigvals = np.linalg.eigvalsh(cov)
    wx = 4.0 * np.sqrt(max(eigvals[0], 0))
    wy = 4.0 * np.sqrt(max(eigvals[1], 0))
    theta = 0.5 * np.arctan2(2.0 * m11, m20 - m02)

    return {
        'equiv_diameter': float(equiv_dia),
        'ellipse_wx': float(wx),
        'ellipse_wy': float(wy),
        'ellipse_theta': float(theta),
    }


def knife_edge_width(img: np.ndarray, axis: str = 'x') -> tuple[float, float]:
    """Knife-edge equivalent width: integral of the edge spread function.

    Simulates what a scanning knife-edge measurement would yield
    by integrating the beam along one axis, then computing the
    10%-90% rise distance of the cumulative sum along the other axis.

    Args:
        img: 2D float array.
        axis: 'x' or 'y' — the scan direction.

    Returns:
        (width_10_90, width_20_80) in pixels.
    """
    arr = np.maximum(img.astype(np.float64), 0.0)

    if axis == 'x':
        profile = arr.sum(axis=0)  # integrate along y
    else:
        profile = arr.sum(axis=1)  # integrate along x

    profile = np.maximum(profile, 0.0)
    total = profile.sum()
    if total == 0:
        return 0.0, 0.0

    cdf = np.cumsum(profile) / total

    def _rise_distance(lo, hi):
        left_idx = np.searchsorted(cdf, lo)
        right_idx = np.searchsorted(cdf, hi)
        return float(right_idx - left_idx)

    return _rise_distance(0.10, 0.90), _rise_distance(0.20, 0.80)
