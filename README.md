# VibeBeamProfiler

Multi-camera laser beam quality profiler. Real-time 2D elliptical Gaussian
fitting, D4σ (ISO 11146), centroid, FWHM, dark-frame subtraction, and M²
beam quality measurement.

Supported cameras: Hikvision USB3/GigE (MVS SDK) · Teledyne Photometrics
PCIe sCMOS (PVCAM/PyVCAM) · Hamamatsu (planned)

## Prerequisites

### Python environment

This project uses **uv** for dependency management (Python 3.12):

```
uv sync
```

All dependencies are locked in `uv.lock` for reproducible installs across lab members.
Run the app with `.venv\Scripts\python examples\live_profiler_web.py`.

### Camera SDKs (install only what you need)

At least one camera SDK is required. The app auto-detects installed SDKs.

#### Hikvision (MVS SDK)

Download and install [Hikvision MVS](https://www.hikrobotics.com/en/machinevision) for Windows.
Set the environment variable:
```
MVCAM_COMMON_RUNENV=C:\Program Files (x86)\MVS\Development
```
No additional Python package needed (the MVS Python bindings ship with the SDK).

#### Teledyne Photometrics (PVCAM)

1. Install the [PVCAM driver](https://www.teledynevisionsolutions.com/products/pvcam-sdk-amp-driver/)
2. PyVCAM is already included in `pyproject.toml` — installed automatically by `uv sync`

The PVCAM runtime DLLs are bundled with the driver; no environment variable needed.

## Quick start

```
# Browser-based GUI (recommended) — second camera
python examples\live_profiler_web.py --camera 1

# Use synthetic data (no camera)
python examples\live_profiler_web.py --demo

# Desktop OpenCV GUI
python examples\live_profiler.py

# Single-shot analysis
python examples\single_shot.py --camera --exposure 5000 --csv results.csv

# List connected cameras
python examples\single_shot.py --list
```

## M² beam quality measurement

```
# Interactive mode (move z-stage, press SPACE at each position)
python examples\m2_measurement.py --camera --wavelength 1064

# From saved images with a positions file
python examples\m2_measurement.py images/*.bmp --positions z_positions.txt --wavelength 632.8
```

## Beam metrics

| Metric | Method |
|--------|--------|
| **Centroid** | Center-of-mass of the intensity distribution |
| **D4σ width** | ISO 11146 second-moment (4σ) — model-free |
| **Gaussian fit** | 2D elliptical Gaussian via Levenberg-Marquardt — most robust for near-Gaussian beams |
| **1/e² width** | Elliptical Gaussian half-widths on major/minor axes |
| **FWHM** | Horizontal and vertical slice through centroid |
| **Ellipticity** | Minor / major axis ratio (always ≤ 1) |
| **M² factor** | Hyperbolic fit of beam width vs. z-position |

## Features (`live_profiler_web.py`)

| Control | Action |
|---------|--------|
| Exp + Auto Exp | Manual exposure or auto-exposure to ~90% of dynamic range |
| Gain | Sensor gain in dB |
| Ref / Clr + X(px)/Y(px) | Record beam position overlay, or manually enter reference coordinates for alignment |
| Bg / BgOff | Capture or clear background (dark frame) for subtraction |
| Method (in Settings) | Toggle between D4σ and 2D Gaussian fit |
| Unit dropdown (px/µm/mm) | Convert all spatial results to physical units |
| X/Y Profiles / Histogram | Collapsible panels for slice profiles and intensity histogram |
| Settings | Camera selection, ROI (center CX/CY + W/H in px, validated against sensor), pixel format, colormap, display/pixel size, threshold, delta font |

## Usage guide

### Daily beam profiling workflow

1. Start the app: `python examples\live_profiler_web.py --camera 3` (omit `--camera` to pick from a list at runtime via Settings)
2. Click **Auto Exp** — exposure converges to ~90% of the sensor's dynamic range
3. Block the laser, click **Bg** to capture a background frame at the same exposure, then unblock. Background subtraction is now active
4. If D4σ is noisy, set **Threshold** (in Settings) to suppress residual background noise — e.g. 3–5 counts. This zeroes out low-level pixels after subtraction and improves D4σ accuracy
5. The unit defaults to µm (pixel size auto-detected from camera model). Switch to px or mm with the dropdown as needed
6. Read beam widths from the Results panel. Toggle **Method** (in Settings) to compare D4σ and Gaussian 1/e² widths

### Beam alignment with the reference overlay

The **Ref** button records a reference beam position for alignment:

- **Live reference:** With the first beam visible, click **Ref** to record its shape (magenta ellipse + axes). Switch to the second beam — a large delta readout (Δ) shows the displacement from the reference in real time. Align until both centroids match.
- **Manual reference:** Enter coordinates in **X(px)** / **Y(px)** to place a full-screen magenta crosshair at a fixed location. Use this as an alignment target or aperture reference.
- Click **Clr** to remove the reference when done.

The delta font size is adjustable in **Settings** → _Delta font_.

### Physical unit measurement

- The unit dropdown (px / µm / mm) converts all spatial results in real-time
- Pixel size is set in **Settings** → _Pixel size (µm)_
- Known camera models (e.g. MV-CS200-10UM → 2.4 µm) are auto-detected; unknown models default to px units — set the pixel size manually in Settings

### Single-shot analysis and CSV export

For recorded measurements or batch processing:

```
# Capture one frame and save an annotated image
python examples\single_shot.py --camera --exposure 5000

# Append results to a CSV log
python examples\single_shot.py --camera --csv beam_log.csv

# Analyze a saved image
python examples\single_shot.py beam.bmp --dark dark_frame.bmp
```

### M² measurement

See `python examples\m2_measurement.py --help` for the full workflow.

## Controls (`live_profiler.py`)

| Key | Action |
|-----|--------|
| `q` / `Esc` | Quit |
| `g` | Toggle Gaussian fitting |
| `d` | Capture dark frame |
| `s` | Save current frame as PNG |
| `h` | Toggle help bar |
| `i` | Print camera status |
| Mouse drag | Select ROI |
| Right-click | Reset ROI to full sensor |

## Project structure

```
beam_profiler/               # Core library
├── _camera_base.py          # Shared base class, dataclasses, factory
├── camera.py                # Import facade + backward-compat re-exports
├── camera_hikvision.py      # Hikvision MVS backend
├── camera_photometrics.py   # Teledyne PVCAM backend
├── beam_analysis.py         # Centroid, Gaussian fit, D4σ, FWHM
├── display.py               # OpenCV display rendering with overlays
├── gui.py                   # OpenCV desktop GUI
├── utils.py                 # Pixel format conversion utilities
└── profiles/                # Reusable beam model functions
    ├── gaussian.py
    ├── general.py
    └── top_hat.py
examples/
├── live_profiler_web.py     # NiceGUI browser-based profiler (primary UI)
├── live_profiler.py         # OpenCV desktop profiler
├── single_shot.py           # Single-frame analysis + report
└── m2_measurement.py        # M² beam quality via z-scan
camera_sdk_ref/              # Third-party SDK samples (git-ignored)
```

## License

MIT
