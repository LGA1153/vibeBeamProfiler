"""OpenCV-based real-time beam profiler display.

Renders the current frame with analysis overlays:
  - Crosshair at beam center (centroid)
  - Ellipse showing 1/e² or D4σ beam width contour
  - Text overlay with key metrics
  - Row/column slice profile graphs
"""

import numpy as np
import cv2

from .beam_analysis import BeamResult

# Color palette
_CROSSHAIR_COLOR = (0, 255, 0)       # Green
_ELLIPSE_COLOR = (0, 255, 255)       # Yellow
_TEXT_COLOR = (255, 255, 255)        # White
_HIST_COLOR = (0, 180, 255)          # Orange
_CURSOR_COLOR = (0, 255, 0)          # Green
_BG_COLOR = (40, 40, 40)             # Dark gray for profile panel


class DisplayManager:
    """Renders beam analysis results over the camera image.

    Parameters
    ----------
    window_name : str
        OpenCV window name.
    show_profiles : bool
        If True, show row/column slice profiles beside the main image.
    colormap : int
        OpenCV colormap for the beam image (e.g. cv2.COLORMAP_INFERNO).
    """

    def __init__(
        self,
        window_name: str = "Laser Beam Profiler",
        show_profiles: bool = True,
        colormap: int | None = cv2.COLORMAP_INFERNO,
    ):
        self._window_name = window_name
        self._show_profiles = show_profiles
        self._colormap = colormap
        self._profile_height = 150

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def show_frame(self, frame: np.ndarray, result: BeamResult | None = None):
        """Render and display one frame with analysis overlays.

        Args:
            frame: 2D float32 array (H, W).
            result: BeamResult from analyze_frame(), or None.
        """
        # Normalize and color-map the frame
        display = self._prepare_display(frame)

        if result is not None:
            self._draw_crosshair(display, result)
            self._draw_ellipse(display, result)
            self._draw_metrics(display, result)

        if self._show_profiles and result is not None:
            display = self._attach_profiles(display, result)

        cv2.imshow(self._window_name, display)

    def wait_key(self, delay_ms: int = 1) -> int:
        """Wait for a keypress. Returns the key code, or -1."""
        return cv2.waitKey(delay_ms) & 0xFF

    def close(self):
        cv2.destroyWindow(self._window_name)

    # ------------------------------------------------------------------
    # Internal rendering
    # ------------------------------------------------------------------

    def _prepare_display(self, frame: np.ndarray) -> np.ndarray:
        """Normalize frame to 8-bit and apply colormap."""
        f = frame.astype(np.float32)

        # Clip to positive
        f = np.maximum(f, 0.0)

        # Auto-range: use 1st to 99th percentile
        vmin = np.percentile(f, 1)
        vmax = np.percentile(f, 99.9)
        if vmax <= vmin:
            vmax = vmin + 1.0

        f_norm = np.clip((f - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)

        if self._colormap is not None:
            f_norm = cv2.applyColorMap(f_norm, self._colormap)
        else:
            f_norm = cv2.cvtColor(f_norm, cv2.COLOR_GRAY2BGR)

        return f_norm

    def _draw_crosshair(self, display: np.ndarray, result: BeamResult):
        """Draw a crosshair at the beam centroid."""
        h, w = display.shape[:2]
        cx = int(round(np.clip(result.centroid_x, 0, w - 1)))
        cy = int(round(np.clip(result.centroid_y, 0, h - 1)))

        cross_len = 20
        cv2.line(display, (cx - cross_len, cy), (cx + cross_len, cy),
                 _CROSSHAIR_COLOR, 1, cv2.LINE_AA)
        cv2.line(display, (cx, cy - cross_len), (cx, cy + cross_len),
                 _CROSSHAIR_COLOR, 1, cv2.LINE_AA)
        cv2.circle(display, (cx, cy), 3, _CROSSHAIR_COLOR, 1, cv2.LINE_AA)

    def _draw_ellipse(self, display: np.ndarray, result: BeamResult):
        """Draw ellipse at the Gaussian 1/e² beam contour.

        Falls back to D4σ half-width if Gaussian fit is unavailable.
        """
        h, w = display.shape[:2]
        cx = int(round(np.clip(result.centroid_x, 0, w - 1)))
        cy = int(round(np.clip(result.centroid_y, 0, h - 1)))

        # Use Gaussian fit widths if available; otherwise D4σ
        if result.gauss_r2 > 0:
            wx_half = int(round(result.gauss_wx / 2.0))
            wy_half = int(round(result.gauss_wy / 2.0))
            angle_deg = np.degrees(result.gauss_theta)
        else:
            wx_half = int(round(result.d4sigma_wx / 2.0))
            wy_half = int(round(result.d4sigma_wy / 2.0))
            angle_deg = np.degrees(result.d4sigma_theta)

        if wx_half > 0 and wy_half > 0:
            cv2.ellipse(display, (cx, cy), (wx_half, wy_half),
                        angle_deg, 0, 360, _ELLIPSE_COLOR, 1, cv2.LINE_AA)

    def _draw_metrics(self, display: np.ndarray, result: BeamResult):
        """Overlay text metrics in the top-left corner."""
        lines = [
            f"Centroid: ({result.centroid_x:.1f}, {result.centroid_y:.1f})",
            f"D4sigma: {result.d4sigma_wx:.1f} x {result.d4sigma_wy:.1f} px",
            f"Ellipticity: {result.ellipticity:.3f}",
            f"FWHM: X={result.fwhm_x:.1f} Y={result.fwhm_y:.1f} px",
            f"Peak: {result.peak_fluence:.0f}",
        ]
        if result.gauss_r2 > 0:
            lines.append(f"Gauss fit R^2: {result.gauss_r2:.4f}")

        y0 = 25
        for i, line in enumerate(lines):
            y = y0 + i * 20
            cv2.putText(display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, _TEXT_COLOR, 1, cv2.LINE_AA)

    def _attach_profiles(self, display: np.ndarray, result: BeamResult) -> np.ndarray:
        """Attach horizontal and vertical slice profile panels below the image."""
        h_main, w_main = display.shape[:2]
        ph = self._profile_height
        panel = np.full((ph, w_main, 3), _BG_COLOR, dtype=np.uint8)

        # --- Row profile (horizontal slice through centroid) ---
        if result.col_profile_x is not None and result.col_profile_values is not None:
            self._draw_profile(
                panel, 0, 0, w_main, ph // 2,
                result.col_profile_x, result.col_profile_values,
                result.centroid_x, "Horizontal slice (row)", _HIST_COLOR,
            )

        # --- Column profile (vertical slice through centroid) ---
        if result.row_profile_y is not None and result.row_profile_values is not None:
            self._draw_profile(
                panel, 0, ph // 2, w_main, ph // 2,
                result.row_profile_y, result.row_profile_values,
                result.centroid_y, "Vertical slice (column)", _HIST_COLOR,
            )

        return np.vstack([display, panel])

    def _draw_profile(self, panel: np.ndarray,
                      px: int, py: int, pw: int, ph: int,
                      x_vals: np.ndarray, y_vals: np.ndarray,
                      cursor_pos: float, title: str, color: tuple):
        """Draw a 1D slice profile graph in a sub-panel."""
        if pw < 50 or ph < 20:
            return

        prof = y_vals.astype(np.float64).copy()
        prof = np.maximum(prof, 0.0)
        vmax = prof.max()
        if vmax <= 0:
            return

        margin = 10
        plot_x0 = px + margin + 30
        plot_y0 = py + margin
        plot_w = pw - margin - plot_x0 + px - margin
        plot_h = ph - margin * 2

        if plot_w < 10 or plot_h < 5:
            return

        # Resample to plot width
        n_pts = len(prof)
        indices = np.linspace(0, n_pts - 1, plot_w)
        prof_resampled = np.interp(indices, np.arange(n_pts), prof)

        # Scale to plot height
        prof_scaled = (prof_resampled / vmax * (plot_h - 1)).astype(int)
        prof_scaled = np.clip(prof_scaled, 0, plot_h - 1)

        # Draw filled area
        for xi in range(plot_w):
            hi = plot_h - 1 - prof_scaled[xi]
            if hi < plot_h:
                cv2.line(panel,
                         (plot_x0 + xi, plot_y0 + hi),
                         (plot_x0 + xi, plot_y0 + plot_h - 1),
                         color, 1)

        # Draw cursor line
        cursor_frac = cursor_pos / max(n_pts - 1, 1)
        cursor_x = plot_x0 + int(cursor_frac * plot_w)
        cv2.line(panel, (cursor_x, plot_y0), (cursor_x, plot_y0 + plot_h - 1),
                 _CURSOR_COLOR, 1, cv2.LINE_AA)

        # Title text
        cv2.putText(panel, title, (plot_x0, plot_y0 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, _TEXT_COLOR, 1, cv2.LINE_AA)

        # Y-axis label
        cv2.putText(panel, f"{vmax:.0f}", (px + 2, plot_y0 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, _TEXT_COLOR, 1, cv2.LINE_AA)
