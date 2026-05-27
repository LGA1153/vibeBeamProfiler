"""Gaussian beam profile analysis functions.

Provides the 2D elliptical Gaussian model and D4σ calculation
as reusable functions. Used by beam_analysis internally.
"""

import numpy as np


def gaussian_2d_model(x: np.ndarray, y: np.ndarray,
                      cx: float, cy: float,
                      sigma_x: float, sigma_y: float,
                      theta: float,
                      amplitude: float, offset: float) -> np.ndarray:
    """Evaluate the 2D elliptical Gaussian model.

    f(x,y) = A * exp(-1/2 * r^T Σ^{-1} r) + offset

    where r = (x-cx, y-cy) and Σ is the covariance matrix parameterized
    by sigma_x, sigma_y, and rotation theta.

    Args:
        x, y: Coordinate arrays (broadcastable).
        cx, cy: Center position.
        sigma_x, sigma_y: Standard deviations along principal axes.
        theta: Rotation angle in radians.
        amplitude: Peak amplitude above offset.
        offset: Background level.

    Returns:
        Model values at (x, y).
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    a = ct * ct / (2 * sigma_x * sigma_x) + st * st / (2 * sigma_y * sigma_y)
    b = -st * ct / (2 * sigma_x * sigma_x) + st * ct / (2 * sigma_y * sigma_y)
    c = st * st / (2 * sigma_x * sigma_x) + ct * ct / (2 * sigma_y * sigma_y)

    dx = x - cx
    dy = y - cy
    arg = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy
    return amplitude * np.exp(-arg) + offset


def d4sigma_from_moments(img: np.ndarray,
                         cx: float, cy: float) -> tuple[float, float, float]:
    """Compute D4σ width from image moments given the centroid.

    Args:
        img: 2D float array.
        cx, cy: Beam centroid.

    Returns:
        (wx, wy, theta) — D4σ widths and rotation angle.
    """
    total = img.sum()
    if total == 0:
        return 0.0, 0.0, 0.0

    h, w = img.shape
    y_idx, x_idx = np.indices((h, w))
    dx = x_idx - cx
    dy = y_idx - cy

    var_x = np.sum(dx * dx * img) / total
    var_y = np.sum(dy * dy * img) / total
    var_xy = np.sum(dx * dy * img) / total

    cov = np.array([[var_x, var_xy], [var_xy, var_y]])
    eigvals = np.linalg.eigvalsh(cov)

    wx = 4.0 * np.sqrt(max(eigvals[0], 0))
    wy = 4.0 * np.sqrt(max(eigvals[1], 0))
    theta = 0.5 * np.arctan2(2.0 * var_xy, var_x - var_y)

    return float(wx), float(wy), float(theta)


def beam_radius_modes(img: np.ndarray,
                      cx: float, cy: float) -> dict:
    """Compute beam radius by several common definitions.

    Returns a dict with keys:
        'd4sigma_major': D4σ major axis radius (2σ)
        'd4sigma_minor': D4σ minor axis radius (2σ)
        'one_over_e2_major': 1/e² radius from D4σ (approximation)
        'one_over_e2_minor': 1/e² radius from D4σ (approximation)
    """
    wx_d4, wy_d4, th = d4sigma_from_moments(img, cx, cy)
    # For a perfect Gaussian, D4σ = 4σ, 1/e² = 2σ, so 1/e² = D4σ / 2
    return {
        'd4sigma_major': max(wx_d4, wy_d4) / 2.0,
        'd4sigma_minor': min(wx_d4, wy_d4) / 2.0,
        'one_over_e2_major': max(wx_d4, wy_d4) / 4.0,
        'one_over_e2_minor': min(wx_d4, wy_d4) / 4.0,
        'd4sigma_theta': th,
    }
