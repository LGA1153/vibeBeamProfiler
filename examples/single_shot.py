#!/usr/bin/env python3
"""Single-shot beam analysis — capture one frame and produce a report.

Usage:
  From camera:  python single_shot.py --camera [--index 0] [--exposure 5000]
  From file:    python single_shot.py image.bmp [--dark dark_frame.bmp]
"""

import sys
import os
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from beam_profiler.beam_analysis import analyze_frame
from beam_profiler.display import DisplayManager


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Single-shot beam analysis")
    parser.add_argument('file', nargs='?', help='Image file to analyze')
    parser.add_argument('--camera', action='store_true', help='Capture from camera')
    parser.add_argument('--dark', help='Dark frame for background subtraction')
    parser.add_argument('--index', type=int, default=0, help='Camera device index')
    parser.add_argument('--exposure', type=float, default=10000, help='Exposure (us)')
    parser.add_argument('--gain', type=float, default=0, help='Gain (dB)')
    parser.add_argument('--list', action='store_true', help='List cameras and exit')
    parser.add_argument('--status', action='store_true', help='Print camera status and exit')
    parser.add_argument('--output', default='beam_analysis_result.png',
                        help='Output annotated image')
    parser.add_argument('--csv', help='CSV output (appends)')
    parser.add_argument('--no-gaussian', action='store_true', help='Skip Gaussian fit')
    args = parser.parse_args()

    # --list: enumerate and exit
    if args.list:
        from beam_profiler.camera import CameraManager
        CameraManager.init_sdk()
        print(f"MVS SDK: {CameraManager.get_sdk_version()}\n")
        devices = CameraManager.enumerate_devices()
        if not devices:
            print("No cameras found.")
        else:
            print(f"Found {len(devices)} camera(s):\n")
            for d in devices:
                print(d.summary())
                print()
        CameraManager.finalize_sdk()
        return

    # --status: connect and print status
    if args.status:
        from beam_profiler.camera import CameraManager
        CameraManager.init_sdk()
        try:
            mgr = CameraManager()
            mgr.open(args.index, args.exposure, args.gain)
            s = mgr.get_status()
            print(s.summary())
            net = mgr.get_network_info()
            if net:
                print(f"\n  Network:")
                for k, v in net.items():
                    print(f"    {k}: {v}")
            mgr.close()
        finally:
            CameraManager.finalize_sdk()
        return

    # Load dark frame
    dark_frame = None
    if args.dark:
        dark_frame = load_image(args.dark)
        print(f"Dark frame: {dark_frame.shape[1]}x{dark_frame.shape[0]}, "
              f"mean={dark_frame.mean():.1f}")

    # Acquire frame
    if args.camera:
        frame = capture_from_camera(args)
        if frame is None:
            print("Failed to capture from camera.")
            sys.exit(1)
    elif args.file:
        frame = load_image(args.file)
    else:
        parser.print_help()
        sys.exit(1)

    print(f"Frame: {frame.shape[1]}x{frame.shape[0]}, "
          f"range [{frame.min():.0f}, {frame.max():.0f}]")

    result = analyze_frame(frame, dark_frame=dark_frame,
                           do_gaussian_fit=not args.no_gaussian)

    print_report(result)

    # Annotated output
    display = DisplayManager(window_name="Result", show_profiles=True,
                             colormap=cv2.COLORMAP_INFERNO)
    annotated = display._prepare_display(frame)
    display._draw_crosshair(annotated, result)
    display._draw_ellipse(annotated, result)
    display._draw_metrics(annotated, result)
    annotated = display._attach_profiles(annotated, result)
    cv2.imwrite(args.output, annotated)
    print(f"\nAnnotated image: {args.output}")

    if args.csv:
        write_csv(args.csv, result)

    print("Done.")


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    if path.lower().endswith('.raw'):
        data = np.fromfile(path, dtype=np.uint8)
        side = int(np.sqrt(len(data)))
        if side * side == len(data):
            return data.reshape(side, side).astype(np.float32)
        raise ValueError(f"Cannot infer dims for raw file of {len(data)} bytes")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def capture_from_camera(args) -> np.ndarray | None:
    from beam_profiler.camera import CameraManager

    CameraManager.init_sdk()
    try:
        devices = CameraManager.enumerate_devices()
        if not devices:
            print("No cameras found.")
            return None

        # Show device info
        d = devices[args.index] if args.index < len(devices) else devices[0]
        print(d.summary())
        print()

        mgr = CameraManager()
        mgr.open(args.index, exposure_us=args.exposure, gain_db=args.gain)
        s = mgr.get_status()
        print(s.summary())
        print()

        mgr.start_streaming()
        frame = None
        for _ in range(100):
            frame = mgr.get_latest_frame()
            if frame is not None:
                break
            time.sleep(0.05)
        mgr.stop_streaming()
        mgr.close()
        return frame
    finally:
        CameraManager.finalize_sdk()


def print_report(result):
    print("\n" + "=" * 55)
    print("  LASER BEAM ANALYSIS REPORT")
    print("=" * 55)
    print(f"\n  Centroid:         ({result.centroid_x:.2f}, "
          f"{result.centroid_y:.2f}) px")

    print(f"\n  --- D4σ Width (ISO 11146) ---")
    print(f"  Major axis:        {result.d4sigma_wx:.2f} px")
    print(f"  Minor axis:        {result.d4sigma_wy:.2f} px")
    print(f"  Rotation:          {np.degrees(result.d4sigma_theta):.1f} deg")
    print(f"  Ellipticity:       {result.ellipticity:.4f}")

    if result.gauss_r2 > 0:
        print(f"\n  --- 2D Gaussian Fit (1/e² half-widths) ---")
        print(f"  Center:            ({result.gauss_cx:.2f}, "
              f"{result.gauss_cy:.2f}) px")
        print(f"  Major axis:        {result.gauss_wx:.2f} px")
        print(f"  Minor axis:        {result.gauss_wy:.2f} px")
        print(f"  Rotation:          {np.degrees(result.gauss_theta):.1f} deg")
        print(f"  Amplitude:         {result.gauss_amplitude:.1f}")
        print(f"  Offset:            {result.gauss_offset:.1f}")
        print(f"  R²:                {result.gauss_r2:.6f}")

    print(f"\n  --- Slice FWHM ---")
    print(f"  Horizontal:        {result.fwhm_x:.2f} px")
    print(f"  Vertical:          {result.fwhm_y:.2f} px")

    print(f"\n  --- Scalars ---")
    print(f"  Peak:              {result.peak_fluence:.1f}")
    print(f"  Total power:       {result.total_power:.1f}")
    print("=" * 55)


def write_csv(path: str, result):
    import csv
    file_exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow([
                'timestamp', 'centroid_x', 'centroid_y',
                'd4sigma_wx', 'd4sigma_wy', 'd4sigma_theta', 'ellipticity',
                'gauss_cx', 'gauss_cy', 'gauss_wx', 'gauss_wy', 'gauss_theta',
                'gauss_amp', 'gauss_offset', 'gauss_r2',
                'fwhm_x', 'fwhm_y', 'peak', 'total_power',
            ])
        w.writerow([
            time.strftime("%Y-%m-%dT%H:%M:%S"),
            f"{result.centroid_x:.3f}", f"{result.centroid_y:.3f}",
            f"{result.d4sigma_wx:.3f}", f"{result.d4sigma_wy:.3f}",
            f"{result.d4sigma_theta:.6f}", f"{result.ellipticity:.6f}",
            f"{result.gauss_cx:.3f}", f"{result.gauss_cy:.3f}",
            f"{result.gauss_wx:.3f}", f"{result.gauss_wy:.3f}",
            f"{result.gauss_theta:.6f}",
            f"{result.gauss_amplitude:.3f}", f"{result.gauss_offset:.3f}",
            f"{result.gauss_r2:.8f}",
            f"{result.fwhm_x:.3f}", f"{result.fwhm_y:.3f}",
            f"{result.peak_fluence:.3f}", f"{result.total_power:.3f}",
        ])


if __name__ == '__main__':
    main()
