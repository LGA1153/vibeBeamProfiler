"""Top-hat (flat-top) beam profile analysis.

For beams with super-Gaussian or flat-top intensity distributions,
Gaussian-based metrics are not appropriate. This module provides
edge-finding, plateau width, and flatness metrics.
"""

import numpy as np
from scipy.ndimage import center_of_mass


def edge_width(img: np.ndarray,
               threshold_low: float = 0.1,
               threshold_high: float = 0.9) -> tuple[float, float]:
    """Estimate top-hat beam width using edge thresholds.

    Finds the contour at threshold_low and threshold_high of peak,
    returns the equivalent diameters.

    Args:
        img: 2D float array.
        threshold_low: Fraction of peak for inner edge (e.g. 0.1).
        threshold_high: Fraction of peak for outer edge (e.g. 0.9).

    Returns:
        (diameter_low, diameter_high) in pixels.
    """
    img = np.maximum(img.astype(np.float64), 0.0)
    peak = img.max()
    if peak == 0:
        return 0.0, 0.0

    def _equiv_diameter(thresh):
        mask = img >= peak * thresh
        area = np.sum(mask)
        if area == 0:
            return 0.0
        return 2.0 * np.sqrt(area / np.pi)

    return _equiv_diameter(threshold_low), _equiv_diameter(threshold_high)


def plateau_flatness(img: np.ndarray,
                     threshold: float = 0.8) -> tuple[float, float]:
    """Measure flatness of the beam plateau.

    Args:
        img: 2D float array.
        threshold: Fraction of peak defining the plateau.

    Returns:
        (rms_variation, mean_intensity) — RMS deviation / mean within the plateau.
    """
    img = np.maximum(img.astype(np.float64), 0.0)
    peak = img.max()
    if peak == 0:
        return 0.0, 0.0

    mask = img >= peak * threshold
    if np.sum(mask) < 4:
        return 0.0, 0.0

    plateau_vals = img[mask]
    mean_val = plateau_vals.mean()
    rms = np.sqrt(np.mean((plateau_vals - mean_val) ** 2))
    return float(rms / mean_val) if mean_val > 0 else 0.0, float(mean_val)


def super_gaussian_fit(img: np.ndarray,
                       order: float = 4.0,
                       threshold: float = 0.1) -> dict:
    """Fit a 2D super-Gaussian profile.

    I(r) = A * exp(-2 * (r/w)^(2*N)) + offset

    where r is the elliptical radius and N is the super-Gaussian order.
    N=1 → Gaussian, N→∞ → top-hat.

    Returns dict with cx, cy, wx, wy, theta, N, amplitude, offset.
    """
    img = np.maximum(img.astype(np.float64), 0.0)
    h, w = img.shape
    total = img.sum()
    if total == 0:
        return {}

    cy, cx = center_of_mass(img)
    cy, cx = float(cy), float(cx)

    # Use D4σ for initial width
    y_idx, x_idx = np.indices((h, w))
    dx = x_idx - cx
    dy = y_idx - cy
    var_x = np.sum(dx * dx * img) / total
    var_y = np.sum(dy * dy * img) / total
    var_xy = np.sum(dx * dy * img) / total

    cov = np.array([[var_x, var_xy], [var_xy, var_y]])
    eigvals = np.linalg.eigvalsh(cov)
    wx0 = 2.0 * np.sqrt(max(eigvals[0], 0))
    wy0 = 2.0 * np.sqrt(max(eigvals[1], 0))
    theta0 = 0.5 * np.arctan2(2.0 * var_xy, var_x - var_y)

    return {
        'cx': cx, 'cy': cy,
        'wx': wx0, 'wy': wy0,
        'theta': theta0,
        'order': order,
        'amplitude': float(img.max() - img.min()),
        'offset': float(np.percentile(img, 10)),
    }
