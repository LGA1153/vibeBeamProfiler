# VibeBeamProfiler

Low-cost laser beam profiler using industrial cameras. Real-time 2D Gaussian
fit, D4σ width, alignment overlay, and dark-frame subtraction — all in a
browser. Handy optics lab companion, not a metrology instrument.

> **Note:** The beam metrics (D4σ, Gaussian fit, FWHM) have not been validated
> against ISO 11146 or calibrated against a reference. Use them for alignment
> and relative comparisons, not for certified measurements.

Supported cameras: Hikvision USB3/GigE (MVS SDK) · Teledyne Photometrics
PCIe sCMOS (PVCAM/PyVCAM)

[中文说明](README_zh.md)

## Prerequisites

### Python environment

This project uses **uv** for dependency management (Python 3.12):

```
uv sync
```

All dependencies are locked in `uv.lock` for reproducible installs across lab members.
Run the app with `.venv\Scripts\python live_profiler_web.py`.

### Camera SDKs (install only what you need)

At least one camera SDK is required. The app auto-detects installed SDKs.

#### Hikvision (MVS SDK)

Download and install [Hikvision MVS](https://www.hikrobotics.com/en/machinevision/service/download/?module=0) for Windows.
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
# Browser-based GUI (recommended) — select camera from header bar
python live_profiler_web.py --camera 1

# Use synthetic data (no camera needed)
python live_profiler_web.py --demo

# Use a specific server port
python live_profiler_web.py --port 8090

# Native desktop window instead of browser
python live_profiler_web.py --native
```

Open the URL printed in the terminal (typically `http://localhost:8080`). If
port 8080 is busy, browser mode automatically tries ports 8081 through 8179.
An explicitly specified `--port` is used strictly and reports an error if it
is already occupied. Native mode continues to choose an available port
automatically unless `--port` is specified.

## Beam metrics

| Metric | Method |
|--------|--------|
| **Centroid** | Center-of-mass of the intensity distribution |
| **D4σ width** | Second-moment (4σ) beam width |
| **Gaussian fit** | 2D elliptical Gaussian via Levenberg-Marquardt — most robust for near-Gaussian beams |
| **1/e² width** | Elliptical Gaussian half-widths on major/minor axes |
| **FWHM** | Horizontal and vertical slice through centroid |
| **Ellipticity** | Minor / major axis ratio (always ≤ 1) |

## Features (`live_profiler_web.py`)

**Header bar:** Camera selector (brand, index, serial) + Refresh · Reconnect · connection status · Settings toggle · Quit

- **Refresh** rescans every installed camera backend without interrupting a healthy stream. Enumeration failures are reported separately from an empty device list.
- If acquisition stops or repeated SDK errors occur, the app rescans and reconnects the same serial-number/MAC camera at 0, 5, 15, 30, and 60 seconds. It never silently switches to another camera. Detection and every recovery attempt are logged to the shell.
- After five failures, the status remains **Disconnected** and manual Refresh/Reconnect stays available. Starting with no camera also remains recoverable; it no longer forces Demo mode.
- Same-camera recovery restores exposure, gain, readout mode, pixel format, ROI, background, and alignment reference when compatible. Unsafe background/reference state is cleared with a warning.

**Right panel sections:**

| Section | Controls |
|---------|----------|
| **Results** | Metric dropdown (D4σ / FWHM / 1/e²) + unit selector. Displays Centroid, Major/Minor, rotation angle θ, ellipticity, peak, power, and R² (Gaussian fit only). |
| **Alignment** | Set Ref records current beam centroid + widths + peak. Delta (Δ) shows real-time displacement from reference — position, size, and angle — useful for two-beam alignment and focus finding. The overlay dropdown switches the large image text between ΔXY, ΔSize, and Δθ. Target X/Y places a manual crosshair. |
| **Camera** | Exp (us) + Auto Exp — exposure control with auto-exposure to ~90% of dynamic range |
| **Background** | Bg Capture / Clear for dark-frame subtraction. Thr (threshold) zeroes pixels below the given value *after* dark-frame subtraction — suppresses residual noise for cleaner D4σ and centroid. |
| **FPS** | Cam / UI / Plot frame rates |
| **Profiles / Histogram** | Collapsible X/Y slice profiles and intensity histogram |

**Settings panel** (toggle via header ⚙ button, 4 tabs):
- **Camera:** pixel format, readout config (sCMOS), gain, exposure limits, config save/load
- **ROI:** center CX/CY + W/H in px, validated against sensor
- **Display:** colormap, max px
- **Analysis:** compute checkboxes (D4σ, FWHM, Gaussian fit), analysis resolution, pixel size, delta font

## Usage guide

### Daily beam profiling workflow

1. Start the app: `python live_profiler_web.py --camera 3` (omit `--camera` to pick from a list at runtime from the header bar)
2. Click **Auto Exp** — exposure converges to ~90% of the sensor's dynamic range
3. Block the laser, click **Bg** in Background to capture a background frame at the same exposure, then unblock. Background subtraction is now active
4. If D4σ is noisy, set **Thr** (threshold, next to Background controls) to suppress residual background noise — e.g. 3–5 counts. This zeroes out low-level pixels *after* dark-frame subtraction and improves D4σ accuracy. Threshold max auto-adjusts to the camera's bit depth (255 @ 8-bit, 4095 @ 12-bit, 65535 @ 16-bit)
5. The unit defaults to µm (pixel size auto-detected from camera model). Switch to px or mm with the dropdown next to Results
6. Read beam widths from the Results panel. Switch the **metric dropdown** (D4σ / FWHM / 1/e²) to compare different width measures. Enable Gaussian fit in Settings → Analysis to see 1/e² and R²

### Beam alignment with the reference overlay

The **Alignment** section records a reference beam for alignment and focus:

- **Set Ref:** With the first beam visible, click **Set Ref** to record its position, size, and angle. The Ref info line shows the recorded values.
- **Alignment by position:** Switch to the second beam — the Delta (Δ) line shows real-time displacement (Δx, Δy) and size difference (ΔMaj, ΔMin, Δθ). Adjust until all deltas approach zero.
- **Focus finding:** Set Ref on a well-focused beam, then adjust focus — watch ΔMaj/ΔMin to minimize beam size.
- **Manual target:** Enter Target X/Y coordinates to place a fixed crosshair.
- **Overlay mode:** Use the Alignment overlay dropdown to choose the large image text: ΔXY, ΔSize, or Δθ. Manual targets only define position, so ΔSize and Δθ show N/A.
- Click **Clear** to remove the reference. The delta font size is adjustable in **Settings → Analysis** → _Delta font_.

### Physical unit measurement

- The unit dropdown (px / µm / mm) converts all spatial results in real-time
- Pixel size is set in **Settings** → _Pixel size (µm)_
- Known camera models (e.g. MV-CS200-10UM → 2.4 µm) are auto-detected; unknown models default to px units — set the pixel size manually in Settings

## Project structure

```
beam_profiler/               # Core library
├── _camera_base.py          # Shared base class, dataclasses, factory
├── camera.py                # Import facade + backward-compat re-exports
├── camera_hikvision.py      # Hikvision MVS backend
├── camera_photometrics.py   # Teledyne PVCAM backend
├── beam_analysis.py         # Centroid, Gaussian fit, D4σ, FWHM
└── utils.py                 # Pixel format conversion utilities
live_profiler_web.py         # NiceGUI browser-based profiler (primary UI)
```

## License

MIT
