#!/usr/bin/env python3
"""Live beam profiler — real-time laser beam analysis with GUI.

Features:
  - 2D elliptical Gaussian fit → major/minor 1/e² widths + rotation angle
  - D4σ (ISO 11146), FWHM, centroid
  - Dark frame subtraction
  - Trackbars for exposure & gain
  - Mouse-drag ROI selection (right-click to reset)
  - Status bar with camera info and beam metrics

Controls:
  Mouse drag    — select ROI region
  Right-click   — reset ROI to full sensor
  q / ESC       — quit
  f             — toggle fullscreen
  g             — toggle Gaussian fitting
  d             — capture dark frame (block laser first!)
  s             — save current frame as PNG
  i             — print camera status to console
  h             — toggle help bar
"""

import sys
import os
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from beam_profiler.camera import CameraManager
from beam_profiler.gui import BeamProfilerGUI
from beam_profiler.beam_analysis import analyze_frame
from beam_profiler.display import DisplayManager


def main():
    print("=" * 60)
    print("  Laser Beam Quality Profiler")
    print("=" * 60)

    CameraManager.init_sdk()
    print(f"  MVS SDK: {CameraManager.get_sdk_version()}\n")

    try:
        devices = CameraManager.enumerate_devices()
        if not devices:
            print("No Hikvision cameras found.")
            print("Running in demo mode with synthetic data...")
            run_demo()
            return

        print(f"Found {len(devices)} camera(s):\n")
        for d in devices:
            print(d.summary())
            print()

        # Select camera
        if len(devices) == 1:
            idx = 0
            print("Only one camera — auto-selected.\n")
        else:
            while True:
                choice = input(
                    f"Select camera [0-{len(devices)-1}, Enter=0]: "
                ).strip()
                if choice == "":
                    idx = 0
                    break
                try:
                    idx = int(choice)
                    if 0 <= idx < len(devices):
                        break
                except ValueError:
                    pass
                print(f"  Invalid. Enter 0-{len(devices)-1}.")

        # Connect + status
        mgr = CameraManager()
        mgr.open(device_index=idx, exposure_us=5000, gain_db=0)

        status = mgr.get_status()
        print("\n" + status.summary() + "\n")
        print("-" * 60)

        mgr.start_streaming()
        print("Streaming. Mouse=drag ROI, q=quit, h=help\n")

        # Run GUI
        gui = BeamProfilerGUI(mgr)
        gui.run()

    finally:
        try:
            mgr.close()
        except Exception:
            pass
        CameraManager.finalize_sdk()
        print("Done.")


# -------------------------------------------------------------------
# Demo mode (no camera)
# -------------------------------------------------------------------

def run_demo():
    print("Demo mode: synthetic moving Gaussian beam.\n")

    display = DisplayManager(
        window_name="Laser Beam Profiler (DEMO)",
        show_profiles=True,
        colormap=cv2.COLORMAP_INFERNO,
    )

    t0 = time.time()
    w, h = 640, 480

    while True:
        t = time.time() - t0
        cx = w / 2 + 40 * np.sin(t * 0.5)
        cy = h / 2 + 30 * np.cos(t * 0.7)
        sx = 25 + 8 * np.sin(t * 0.3)
        sy = 20 + 6 * np.cos(t * 0.4)
        theta = t * 0.2
        amp = 200 + 20 * np.sin(t * 0.1)

        y, x = np.indices((h, w))
        ct, st = np.cos(theta), np.sin(theta)
        dx, dy = x - cx, y - cy
        a = ct * ct / (2 * sx ** 2) + st * st / (2 * sy ** 2)
        b = -st * ct / (2 * sx ** 2) + st * ct / (2 * sy ** 2)
        c = st * st / (2 * sx ** 2) + ct * ct / (2 * sy ** 2)
        frame = amp * np.exp(-(a * dx * dx + 2 * b * dx * dy + c * dy * dy)) + 5
        frame += np.random.normal(0, 2, frame.shape)
        frame = np.maximum(frame, 0).astype(np.float32)

        result = analyze_frame(frame, dark_frame=None, do_gaussian_fit=True)
        display.show_frame(frame, result)

        key = display.wait_key(10)
        if key == ord('q') or key == 27:
            break

    display.close()
    print("Demo done.")


if __name__ == '__main__':
    main()
