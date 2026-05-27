"""OpenCV-based GUI for the laser beam profiler.

Provides:
  - Trackbars for exposure and gain
  - Mouse-driven ROI selection (click-drag, right-click to reset)
  - Semi-transparent status bar with camera info
  - Keyboard shortcuts
  - Dark frame capture

Usage:
    gui = BeamProfilerGUI(camera_manager)
    gui.run()
"""

import time

import numpy as np
import cv2

from .beam_analysis import analyze_frame
from .display import DisplayManager


class BeamProfilerGUI:
    """Interactive GUI wrapping a CameraManager + beam analysis + display."""

    def __init__(self, camera_manager):
        self._mgr = camera_manager
        self._display = DisplayManager(
            window_name="Beam Profiler",
            show_profiles=True,
            colormap=cv2.COLORMAP_INFERNO,
        )
        self._window = "Beam Profiler"

        # State
        self._dark_frame = None
        self._do_gaussian = True
        self._running = False

        # ROI selection state
        self._roi_selecting = False
        self._roi_start = (0, 0)
        self._roi_end = (0, 0)
        self._roi_selected = False

        # Exposure / gain (initialized from camera in _create_trackbars)
        self._exposure_min = 10
        self._exposure_max = 500000
        self._gain_min = 0
        self._gain_max = 30

        # Status overlay
        self._status_lines = []
        self._show_help = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        """Run the GUI main loop. Blocks until user quits."""
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._window, self._on_mouse)

        self._create_trackbars()
        self._running = True

        # Wait for first frame
        frame = None
        for _ in range(50):
            frame = self._mgr.get_latest_frame()
            if frame is not None:
                break
            time.sleep(0.05)

        if frame is None:
            print("No frames — check camera.")
            return

        while self._running:
            frame = self._mgr.get_latest_frame(timeout=1.0)
            if frame is None:
                time.sleep(0.01)
                continue

            # Read trackbar positions
            exp_val = cv2.getTrackbarPos("Exposure (us)", self._window)
            gain_val = cv2.getTrackbarPos("Gain (0.1 dB)", self._window)

            exposure_us = self._trackbar_to_exposure(exp_val)
            gain_db = gain_val / 10.0

            # Apply if changed
            self._mgr.set_exposure(exposure_us)
            self._mgr.set_gain(gain_db)

            # Analysis
            result = analyze_frame(
                frame,
                dark_frame=self._dark_frame,
                do_gaussian_fit=self._do_gaussian,
            )

            # Build display
            vis = self._display._prepare_display(frame)
            self._display._draw_crosshair(vis, result)
            self._display._draw_ellipse(vis, result)
            self._display._draw_metrics(vis, result)

            # Draw ROI rectangle if selecting
            if self._roi_selecting:
                cv2.rectangle(vis, self._roi_start, self._roi_end,
                              (0, 255, 0), 1, cv2.LINE_AA)

            # Attach slice profiles
            vis = self._display._attach_profiles(vis, result)

            # Status bar
            self._build_status(exposure_us, gain_db, result)
            vis = self._draw_status_bar(vis)

            cv2.imshow(self._window, vis)

            key = cv2.waitKey(1) & 0xFF
            self._handle_key(key)

        cv2.destroyWindow(self._window)

    # ------------------------------------------------------------------
    # Trackbars
    # ------------------------------------------------------------------

    def _create_trackbars(self):
        """Create exposure and gain trackbars."""
        # Read current values from camera
        status = self._mgr.get_status()
        cur_exp = int(status.exposure_us) if status.exposure_us else 5000
        cur_gain = int((status.gain_db or 0) * 10)  # 0.1 dB steps

        cv2.createTrackbar("Exposure (us)", self._window,
                           self._exposure_to_trackbar(cur_exp),
                           self._exposure_max_trackbar(),
                           self._on_trackbar)

        cv2.createTrackbar("Gain (0.1 dB)", self._window,
                           cur_gain,
                           self._gain_max * 10,
                           self._on_trackbar)

    def _exposure_to_trackbar(self, exposure_us: float) -> int:
        """Map exposure (us) to trackbar (log10 * 100, ~2% per step)."""
        return int(np.log10(max(exposure_us, self._exposure_min)) * 100)

    def _trackbar_to_exposure(self, trackbar_pos: int) -> float:
        """Map trackbar position back to exposure (us)."""
        return 10.0 ** (trackbar_pos / 100.0)

    def _exposure_max_trackbar(self) -> int:
        return int(np.log10(self._exposure_max) * 100)

    def _on_trackbar(self, val: int):
        """Trackbar callback — no-op, values read in main loop."""
        pass

    # ------------------------------------------------------------------
    # Mouse (ROI selection)
    # ------------------------------------------------------------------

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._roi_selecting = True
            self._roi_start = (x, y)
            self._roi_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._roi_selecting:
            self._roi_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._roi_selecting = False
            self._roi_end = (x, y)
            self._apply_roi()
        elif event == cv2.EVENT_RBUTTONUP:
            self._reset_roi()

    def _apply_roi(self):
        x1, y1 = self._roi_start
        x2, y2 = self._roi_end
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        if w < 10 or h < 10:
            return
        try:
            self._mgr.stop_streaming()
            self._mgr.set_roi(x, y, w, h)
            self._mgr.start_streaming()
            print(f"ROI: {w}x{h} @ ({x}, {y})")
            self._roi_selected = True
        except Exception as e:
            print(f"ROI failed: {e}")

    def _reset_roi(self):
        try:
            self._mgr.stop_streaming()
            self._mgr.reset_roi()
            self._mgr.start_streaming()
            print("ROI reset to full sensor")
            self._roi_selected = False
        except Exception as e:
            print(f"ROI reset failed: {e}")

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------

    def _handle_key(self, key: int):
        if key == -1:
            return
        if key == ord('q') or key == 27:
            self._running = False
        elif key == ord('f'):
            cv2.setWindowProperty(self._window, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
        elif key == ord('g'):
            self._do_gaussian = not self._do_gaussian
            print(f"Gaussian fit: {'ON' if self._do_gaussian else 'OFF'}")
        elif key == ord('d'):
            print("Capturing dark frame... (block laser!)")
            time.sleep(0.5)
            df = self._mgr.capture_dark_frame(n_frames=10)
            if df is not None:
                self._dark_frame = df
                print(f"  Dark frame captured: mean={df.mean():.1f}")
            else:
                print("  Failed")
        elif key == ord('h'):
            self._show_help = not self._show_help
        elif key == ord('s'):
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = f"beam_profile_{ts}.png"
            self._mgr.save_image(path)
            print(f"Saved: {path}")
        elif key == ord('i'):
            status = self._mgr.get_status()
            print("\n" + status.summary() + "\n")

    # ------------------------------------------------------------------
    # Status bar overlay
    # ------------------------------------------------------------------

    def _build_status(self, exposure_us: float, gain_db: float, result):
        status = self._mgr.get_status()
        lines = [
            f"{status.device_model}  S/N:{status.device_serial}  {status.transport}",
            f"ROI: {status.width}x{status.height}  {status.pixel_format}  "
            f"FPS: {status.frame_rate:.1f}",
            f"Exp: {exposure_us:.0f} us  Gain: {gain_db:.1f} dB  "
            f"Dark: {'ON' if self._dark_frame is not None else 'OFF'}  "
            f"Gauss: {'ON' if self._do_gaussian else 'OFF'}",
            f"Centroid: ({result.centroid_x:.1f}, {result.centroid_y:.1f})  "
            f"1/e2: {result.gauss_wx:.1f}x{result.gauss_wy:.1f} px  "
            f"Peak: {result.peak_fluence:.0f}",
        ]
        if self._show_help:
            lines = [
                "Keys: q=quit f=full g=gauss d=dark h=help s=save     "
                "Mouse: drag=ROI  right-click=reset ROI",
            ]
        self._status_lines = lines

    def _draw_status_bar(self, vis: np.ndarray) -> np.ndarray:
        """Draw a semi-transparent status bar at the bottom."""
        n_lines = len(self._status_lines)
        line_h = 18
        bar_h = n_lines * line_h + 8
        h, w = vis.shape[:2]

        # Expand canvas
        panel = np.zeros((bar_h, w, 3), dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (w, bar_h), (30, 30, 30), -1)

        for i, line in enumerate(self._status_lines):
            y = 14 + i * line_h
            cv2.putText(panel, line, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)

        return np.vstack([vis, panel])
