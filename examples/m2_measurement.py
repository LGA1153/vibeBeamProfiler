#!/usr/bin/env python3
"""M² beam quality measurement via moving z-stage.

The M² factor characterizes how close a laser beam is to an ideal Gaussian.
It is measured by recording the beam width at multiple positions through
the beam waist using a lens, then fitting the hyperbolic propagation law:

    w(z)² = w₀² * [1 + (M² * λ * (z - z₀) / (π * w₀²))²]

where w(z) is the measured D4σ width at position z.

This script assumes:
  - A lens focuses the beam to a waist
  - A motorized z-stage moves the camera through focus
  - The user manually moves the stage and triggers measurements

OR it can analyze a set of saved beam images taken at different z-positions.

Usage:
  # Interactive mode with camera:
  python m2_measurement.py --camera

  # From saved images with z-positions in filenames:
  python m2_measurement.py z_*.bmp --wavelength 632.8

  # From a directory with a positions file:
  python m2_measurement.py images/ --positions positions.txt --wavelength 1064
"""

import sys
import os
import time

import numpy as np
from scipy.optimize import curve_fit
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from beam_profiler.beam_analysis import analyze_frame


def main():
    import argparse

    parser = argparse.ArgumentParser(description="M² beam quality measurement")
    parser.add_argument('files', nargs='*', help='Image files or glob pattern')
    parser.add_argument('--camera', action='store_true', help='Interactive mode with camera')
    parser.add_argument('--positions', help='File with z-positions (one per line)')
    parser.add_argument('--wavelength', type=float, default=632.8,
                        help='Laser wavelength in nm (default: 632.8)')
    parser.add_argument('--lens-focal-length', type=float, default=100.0,
                        help='Focal length of focusing lens in mm (for reference)')
    parser.add_argument('--pixel-size', type=float, default=3.45,
                        help='Camera pixel size in um (default: 3.45)')
    parser.add_argument('--output', default='m2_result.png',
                        help='Output plot path')
    args = parser.parse_args()

    wavelength_mm = args.wavelength * 1e-6  # nm → mm
    pixel_size_mm = args.pixel_size * 1e-3  # um → mm

    if args.camera:
        positions, widths_x, widths_y = run_interactive(args)
    elif args.files:
        positions, widths_x, widths_y = process_files(
            args.files, args.positions, args.pixel_size
        )
    else:
        parser.print_help()
        sys.exit(1)

    if len(positions) < 3:
        print("Need at least 3 measurements for M² fit.")
        sys.exit(1)

    # Fit hyperbolic propagation
    result = fit_m2(positions, widths_x, widths_y, wavelength_mm, pixel_size_mm)

    # Report
    print_report(result, args.wavelength)

    # Plot
    plot_m2(positions, widths_x, widths_y, result, args.wavelength,
            pixel_size_mm, args.output)
    print(f"\nPlot saved: {args.output}")


def run_interactive(args) -> tuple[list, list, list]:
    """Interactive M² measurement with live camera."""
    from beam_profiler.camera import CameraManager
    from beam_profiler.display import DisplayManager

    CameraManager.init_sdk()

    try:
        devices = CameraManager.enumerate_devices()
        if not devices:
            print("No cameras found.")
            return [], [], []

        mgr = CameraManager()
        mgr.open(device_index=0, exposure_us=5000, gain_db=0)
        mgr.start_streaming()

        display = DisplayManager(window_name="M² Measurement",
                                 show_profiles=True,
                                 colormap=cv2.COLORMAP_INFERNO)

        positions = []
        widths_x = []
        widths_y = []

        print("\nM² Measurement — Interactive Mode")
        print("=" * 50)
        print("Move the z-stage to each position, then press SPACE to record.")
        print("Press 'q' when done, 'u' to undo last measurement.\n")

        time.sleep(1)  # Let frames start flowing

        while True:
            frame = mgr.get_latest_frame(timeout=1.0)
            if frame is None:
                time.sleep(0.01)
                continue

            result = analyze_frame(frame, do_gaussian_fit=True)

            # Show live view with overlay
            annotated = display._prepare_display(frame)
            display._draw_crosshair(annotated, result)
            display._draw_ellipse(annotated, result)

            # Show current measurement count
            cv2.putText(annotated, f"Measurements: {len(positions)}",
                        (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("M² Measurement", annotated)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                break
            elif key == ord(' '):  # SPACE — record
                z_str = input(f"  Enter z-position (mm) [{len(positions)+1}]: ")
                try:
                    z = float(z_str)
                except ValueError:
                    print("  Invalid number, skipped.")
                    continue
                positions.append(z)
                widths_x.append(result.d4sigma_wx)
                widths_y.append(result.d4sigma_wy)
                print(f"  Recorded: z={z:.2f} mm  "
                      f"wx={result.d4sigma_wx:.1f} px  "
                      f"wy={result.d4sigma_wy:.1f} px")
            elif key == ord('u'):
                if positions:
                    positions.pop()
                    widths_x.pop()
                    widths_y.pop()
                    print("  Undid last measurement.")

        mgr.stop_streaming()
        mgr.close()
        display.close()

    finally:
        CameraManager.finalize_sdk()

    return positions, widths_x, widths_y


def process_files(files, positions_file, pixel_size):
    """Process saved image files."""
    positions = []
    widths_x = []
    widths_y = []

    if positions_file:
        with open(positions_file) as f:
            z_vals = [float(line.strip()) for line in f if line.strip()]
    else:
        z_vals = list(range(len(files)))  # Use indices

    if len(z_vals) != len(files):
        print(f"Warning: {len(z_vals)} positions but {len(files)} files.")

    for i, fpath in enumerate(files):
        print(f"Processing: {fpath}")
        img = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  Cannot read, skipping.")
            continue
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        frame = img.astype(np.float32)
        result = analyze_frame(frame, do_gaussian_fit=True)

        z = z_vals[i] if i < len(z_vals) else i
        positions.append(z)
        widths_x.append(result.d4sigma_wx)
        widths_y.append(result.d4sigma_wy)
        print(f"  z={z:.2f} mm  wx={result.d4sigma_wx:.1f} px  "
              f"wy={result.d4sigma_wy:.1f} px")

    return positions, widths_x, widths_y


def fit_m2(z: list, wx: list, wy: list,
           wavelength_mm: float, pixel_size_mm: float) -> dict:
    """Fit the M² hyperbolic propagation law.

    w(z)² = a + b*(z - z0)²
    M² = (π / λ) * sqrt(a * b)

    Returns dict with M²_x, M²_y, w0_x, w0_y, z0_x, z0_y, fit quality.
    """
    z_arr = np.array(z, dtype=np.float64)

    wx_px = np.array(wx, dtype=np.float64)
    wy_px = np.array(wy, dtype=np.float64)

    # Convert to mm
    wx_mm = wx_px * pixel_size_mm / 2.0  # D4σ half-width → mm
    wy_mm = wy_px * pixel_size_mm / 2.0

    def hyperbola(z, a, b, z0):
        return np.sqrt(np.abs(a + b * (z - z0) ** 2))

    def fit_one(w_mm):
        # Initial guesses
        a0 = np.min(w_mm) ** 2
        z0 = z_arr[np.argmin(w_mm)]
        b0 = ((np.max(w_mm) ** 2 - a0) /
              max((z_arr[-1] - z_arr[0]) ** 2, 1e-6))

        try:
            popt, _ = curve_fit(hyperbola, z_arr, w_mm,
                                p0=[a0, b0, z0], maxfev=5000)
            a, b, z0_fit = popt
            w0 = np.sqrt(max(a, 0))
            m2 = (np.pi / wavelength_mm) * np.sqrt(max(a * b, 0))
            # R²
            w_pred = hyperbola(z_arr, a, b, z0_fit)
            ss_res = np.sum((w_mm - w_pred) ** 2)
            ss_tot = np.sum((w_mm - np.mean(w_mm)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            return w0, z0_fit, m2, r2, a, b
        except Exception:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    w0_x, z0_x, m2_x, r2_x, a_x, b_x = fit_one(wx_mm)
    w0_y, z0_y, m2_y, r2_y, a_y, b_y = fit_one(wy_mm)

    return {
        'M2_x': m2_x, 'M2_y': m2_y,
        'w0_x_mm': w0_x, 'w0_y_mm': w0_y,
        'z0_x_mm': z0_x, 'z0_y_mm': z0_y,
        'r2_x': r2_x, 'r2_y': r2_y,
        'a_x': a_x, 'a_y': a_y, 'b_x': b_x, 'b_y': b_y,
        'z_mm': z_arr,
        'wx_mm': wx_mm, 'wy_mm': wy_mm,
    }


def print_report(result: dict, wavelength_nm: float):
    """Print M² measurement report."""
    print("\n" + "=" * 55)
    print("  M² BEAM QUALITY REPORT")
    print("=" * 55)
    print(f"  Wavelength:        {wavelength_nm:.1f} nm")
    print(f"  Data points:       {len(result['z_mm'])}")
    print()
    print(f"  --- X axis ---")
    print(f"  M²_x:              {result['M2_x']:.3f}")
    print(f"  Waist radius w₀_x: {result['w0_x_mm']*1000:.2f} um")
    print(f"  Waist position z₀: {result['z0_x_mm']:.2f} mm")
    print(f"  Fit R²:            {result['r2_x']:.6f}")
    print()
    print(f"  --- Y axis ---")
    print(f"  M²_y:              {result['M2_y']:.3f}")
    print(f"  Waist radius w₀_y: {result['w0_y_mm']*1000:.2f} um")
    print(f"  Waist position z₀: {result['z0_y_mm']:.2f} mm")
    print(f"  Fit R²:            {result['r2_y']:.6f}")
    print()
    print(f"  --- Combined ---")
    print(f"  M² average:        {(result['M2_x'] + result['M2_y']) / 2:.3f}")
    print(f"  Astigmatism:       {abs(result['z0_x_mm'] - result['z0_y_mm']):.2f} mm")
    print("=" * 55)


def plot_m2(z, wx_px, wy_px, result, wavelength_nm,
            pixel_size_mm, output_path):
    """Generate M² fit plot with matplotlib if available."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot.")
        return

    z_arr = result['z_mm']
    wx_mm = result['wx_mm']
    wy_mm = result['wy_mm']

    z_fine = np.linspace(z_arr.min() - 1, z_arr.max() + 1, 200)

    def hyperbola(z_vals, a, b, z0):
        return np.sqrt(np.abs(a + b * (z_vals - z0) ** 2))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

    # X axis
    ax1.scatter(z_arr, wx_mm * 1000, c='red', marker='o', label='Data')
    ax1.plot(z_fine, hyperbola(z_fine, result['a_x'], result['b_x'], result['z0_x_mm']) * 1000,
             'r-', label=f"Fit (M²={result['M2_x']:.2f})")
    ax1.set_xlabel('z (mm)')
    ax1.set_ylabel('Beam radius (um)')
    ax1.set_title(f'X Axis — M² = {result["M2_x"]:.3f}, '
                  f'w₀ = {result["w0_x_mm"]*1000:.1f} um')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Y axis
    ax2.scatter(z_arr, wy_mm * 1000, c='blue', marker='s', label='Data')
    ax2.plot(z_fine, hyperbola(z_fine, result['a_y'], result['b_y'], result['z0_y_mm']) * 1000,
             'b-', label=f"Fit (M²={result['M2_y']:.2f})")
    ax2.set_xlabel('z (mm)')
    ax2.set_ylabel('Beam radius (um)')
    ax2.set_title(f'Y Axis — M² = {result["M2_y"]:.3f}, '
                  f'w₀ = {result["w0_y_mm"]*1000:.1f} um')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f'M² Beam Quality — λ = {wavelength_nm} nm',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
