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
| **1/e² diameter** | Full elliptical Gaussian diameter (4σ) on major/minor axes |
| **FWHM** | Horizontal and vertical slice through centroid |
| **Ellipticity** | Minor / major axis ratio (always ≤ 1) |

## Calculation definitions and processing pipeline

This section distinguishes the intended measurement contract from the current
implementation. Known deviations are tracked in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)
and are not hidden by the documentation.

### Data, coordinates, and units

- A camera frame is a 2D array of ADC counts. Supported MVS monochrome formats
  preserve their native count values and enter the application as `float32`.
  This includes legacy `Mono10Packed` and `Mono12Packed`. Earlier versions
  mixed bits between adjacent pixels in these formats. Recheck measurements
  made with those versions before comparing them with new results.
  Recognized MVS high-bandwidth (HB) formats go through SDK decompression
  first. HB monochrome uses the native ADC range.
- Non-monochrome MVS formats use a best-effort SDK conversion to Mono8. Bayer
  sampling and wavelength-dependent color response are not calibrated. Converted
  frames show a `COLOR: mono` badge with a sampling/spectral-response warning.
- `x` is the image column, `y` is the image row, and the top-left pixel of the
  active ROI is local coordinate `(0, 0)`.
- Hovering over the image shows the ROI-local pixel in the **Cursor** section.
  Position follows the Results unit and also includes integer px coordinates
  when µm or mm is selected. `Gray Value` is the full-resolution
  acquisition-frame ADC count before colormapping, JPEG encoding, background
  subtraction, thresholding, or rolling averaging. The readout clears when the
  pointer leaves the image.
- Core positions and widths are in pixels. The UI multiplies them by pixel pitch
  for µm and by pixel pitch / 1000 for mm. These physical units describe the
  **camera sensor plane only**; no imaging magnification is included.
- Known camera models use the `PIXEL_SIZE_UM` table. Unknown models initially
  display px and have no assumed pitch. Physical units remain unavailable until
  a verified finite positive pitch is entered. Manual values are cached per camera identity.
  The field keeps the entered precision. A nonpositive value leaves the previous
  pitch in place. Clearing the field switches the display back to px.

### Per-frame processing order

For each new camera frame, the live analysis worker performs these steps:

1. Atomically read the newest raw pixels, metadata, acquisition generation and
   publication sequence. Unchanged publications are skipped without copying pixels. The full-resolution raw maximum supplies `Peak`.
2. If the frame is wider than **Analysis resolution** (512 px by default), resize
   it with OpenCV `INTER_AREA`, preserving aspect ratio subject to integer rounding
   and a minimum height of one pixel.
3. Match the saved dark frame by camera identity and sensor ROI coordinates.
   Crop a covering capture to the current ROI, then resize it to the analysis
   shape with `INTER_AREA`. During ROI changes an incompatible capture is retained
   but not subtracted; the status requests recapture. Equal shapes alone do not match.
4. Convert the analysis image to `float64`, replace NaN and ±Inf with zero, and
   clamp negative input values to zero.
5. If a dark frame is active, subtract it pixel by pixel and clamp negative
   residuals to zero.
6. Calculate `Power (a.u.)` from this pre-threshold, background-subtracted image
   and multiply it by the full/analysis pixel-count ratio. Then apply the user
   threshold in absolute ADC counts: values below the threshold become zero.
7. Calculate centroid, D4σ, horizontal/vertical FWHM, and optionally
   the 2D Gaussian fit from this thresholded analysis image.
8. Restore signal centers with `(coordinate + 0.5) * axis_scale - 0.5`, using
   the actual x/y scale separately. Widths retain the existing x-scale conversion;
   the no-signal sentinel and angle definitions are unchanged.
9. Display the raw frame, its histogram, and raw X/Y slices through the live
   centroid at every analysis resolution, even when rolling averaging is enabled.
   An all-black frame places every pixel in the first bin and sets the histogram peak to zero.

If a change in bit depth lowers the ADC maximum below **Thr**, the app warns
and reduces both the displayed and applied threshold to the new maximum.
For example, 1500 becomes 255 when switching from 12 to 8 bits. Values already
in range stay unchanged.

Dark capture requires 10 distinct new frames; timeout fails without averaging cached
frames. Clear invalidates a pending capture immediately. Background subtraction is
physically comparable only while acquisition conditions remain compatible. Exposure,
gain, readout and pixel-format changes retain the capture with `Bg: ON (stale)`.

### Rolling measurement average

Enable **Average** in **Settings → Analysis** to display the mean of the most
recent unique analyzed frames. The window is configurable from 2 to 1000 frames
(10 by default). During warm-up, the compact `AVG n/N` badge beside Results
shows the available sample count; **Reset** starts a new window immediately.

The average covers centroid, all width metrics, axis angles, ellipticity, Peak,
Power, and valid Gaussian R² values. Axis angles use a 180°-periodic circular
mean, so values around 0°/180° average correctly. Invalid Gaussian fits are
excluded from Gaussian width, angle, and R² averages. The displayed image,
histogram, and X/Y profiles remain the latest raw frame, while Results, the beam
overlay, Alignment deltas, and Set Ref use the averaged measurements.

The window resets after camera or measurement-setting changes, including
exposure, gain, auto exposure, ROI, readout/pixel format, background, threshold,
Gaussian computation, and camera-config loading. Metric, unit, colormap, and
reference changes do not reset it. Averaging is for responsive relative
comparison; it does not add calibration or metrology-grade accuracy.

### Mathematical definitions

Let the processed analysis image be `I(x, y)` and let
`P = Σx,y I(x, y)`.

**Centroid.** For nonzero `P`, the first-moment centroid is

```text
cx = Σ(x I) / P
cy = Σ(y I) / P
```

If `P` is zero, the implementation returns the geometric image center.

**D4σ.** The implementation forms the intensity-weighted central covariance
matrix

```text
C = [[Σ((x-cx)² I)/P, Σ((x-cx)(y-cy) I)/P],
     [Σ((x-cx)(y-cy) I)/P, Σ((y-cy)² I)/P]]
```

The major/minor diameters are returned as `4√λmajor` and `4√λminor`, where the
λ values are the eigenvalues of `C`. The angle belongs to the major axis.

**FWHM.** The algorithm rounds the centroid to a pixel, takes the horizontal row
and vertical column through that pixel, and defines half height as
`(slice_max + slice_min) / 2`. It uses the first and last samples at or above
half height and linearly interpolates both outer crossings. FWHM is therefore
reported as X/Y slice width, not as ellipse major/minor width.

**2D Gaussian.** The optional fit uses

```text
I_fit = A exp(-(a dx² + 2b dx dy + c dy²)) + offset
```

with a Levenberg-Marquardt fit initialized from the centroid and the clockwise
major-axis direction and widths of the second-moment ellipse. If
the long dimension exceeds 256 px, the fitter samples every
`max_dimension // 256` pixels; dimensions from 257 through 511 therefore still
use stride 1. It skips weak signals when peak `< 20` counts or peak `< 3 ×` the
image median. Fit failure, including a quadratic form that does not describe
a closed ellipse, falls back to the moment estimate with `R² = 0`.
Internally, Gaussian widths remain `2σ`, i.e. 1/e² radii/half-widths. The UI
explicitly displays the corresponding full `1/e²` diameters (`4σ`).

**Ellipticity.** The displayed value is the smaller D4σ width divided by the
larger one, or 1 when both widths are zero.

**Angle.** Internally, Gaussian and D4σ angles are radians. The UI displays
degrees with 0° horizontal to the right, positive clockwise in image
coordinates, normalized to `[0°, 180°)`.

### Peak, Power, display, and limitations

- `Peak` is the maximum raw full-resolution ADC count, suitable for saturation
  awareness. It is not affected by background subtraction, threshold, or
  analysis downsampling.
- `Power (a.u.)` is the pre-threshold, background-subtracted analysis-image sum
  multiplied by the full/analysis pixel-count ratio. It is not watts or joules
  and is not normalized for exposure, gain, quantum efficiency, wavelength, or
  repetition rate.
- The main image, X/Y profiles, and histogram show raw counts even when background subtraction
  and thresholding affect the reported measurements.
- Saturation and beam clipping at an ROI/sensor edge can bias every metric,
  especially D4σ. The live status row reports them independently:
  - `SAT WARN` means at least one full-resolution raw pixel has reached the
    current ADC full scale.
  - `EDGE WARN` means the background-subtracted, thresholded analysis signal
    reaches at least 5% of its peak on an ROI or sensor edge. This is a
    conservative indication of possible clipping, not proof of it.
  Both warnings leave all measurement values visible.
- For pulsed beams, the user is responsible for trigger synchronization,
  repetition rate, and choosing an exposure that integrates an appropriate
  number of pulses. The program does not align exposure to pulse periods.
- Compare Peak and Power only under compatible camera and analysis settings.

## Features (`live_profiler_web.py`)

**Header bar:** Camera selector (brand, index, serial) + Refresh · Reconnect · connection status · Settings toggle · Quit

- **Refresh** rescans every installed camera backend without interrupting a healthy stream. Enumeration failures are reported separately from an empty device list.
- Each tab has its own Settings panel and pending camera selection. **Reconnect**
  uses the selection in the tab you clicked. A successful switch updates all tabs.
  MVS checks the selected serial or MAC again before applying settings.
  While a camera is open, PVCAM lists names without opening additional handles.
  On connection it checks the name and reads the serial before restoring saved state.
  If a handle cannot be released, the app keeps it and blocks new opens until release succeeds.
- **Quit** shuts down the shared server even if the browser closes at the same time.
- If acquisition stops or repeated SDK errors occur, the app rescans and reconnects the same serial-number/MAC camera at 0, 5, 15, 30, and 60 seconds. It never silently switches to another camera. Detection and every recovery attempt are logged to the shell.
- After five failures, the status remains **Disconnected** and manual Refresh/Reconnect stays available. Starting with no camera also remains recoverable; it no longer forces Demo mode.
- All browser pages share one analysis service and camera session. Refreshing a page
  does not reset measurements. Obsolete results are discarded after settings or
  connection changes; a retained image is explicitly marked stale. Failed camera
  stop retains ownership and requires a confirmed stop before reconnect or SDK cleanup.
- Same-camera recovery restores exposure, gain, readout mode, pixel format, ROI, background, and alignment reference when compatible. Unsafe background/reference state is cleared with a warning.
- Clearing the background or reference during a pending connection takes effect
  on the outgoing camera, including when you reconnect to that same camera.
- Manual camera switching keeps a separate in-memory state for each camera with a unique serial-number/MAC identity. A camera opens with no reference or background the first time it is selected; returning to it restores only its own acquisition settings, alignment reference, and compatible background. Restored state shows a warning because the setup may have changed, and a restored background is labelled `Bg: ON (restored)` until it is captured again or cleared. State is not retained for cameras with missing or ambiguous identity.

**Right panel sections:**

Camera and Background stay side by side at normal workspace widths. Exposure limits
and background status sit in their own group headers; controls adapt to the available
width before the groups stack on very narrow panels.

| Section | Controls |
|---------|----------|
| **Results** | Metric dropdown (D4σ / FWHM / 1/e²) + unit selector. Displays Centroid, Major/Minor, rotation angle θ, ellipticity, peak, power, and R² (Gaussian fit only). A compact `AVG n/N` badge appears while rolling averaging is enabled. |
| **Cursor** | While the pointer is over the image, displays its ROI-local position in the Results unit (plus px for µm/mm) and the full-resolution raw ADC count. Clears on pointer leave or when no valid frame is available. |
| **Alignment** | Set Ref records current beam centroid + widths + peak. Delta (Δ) shows real-time displacement from reference — position, size, and angle — useful for two-beam alignment and focus finding. The overlay dropdown switches the large image text between ΔXY, ΔSize, and Δθ. Target X/Y places a manual crosshair. |
| **Camera** | Exp (us) + Auto Exp — targets 90% of ADC full scale and accepts 85–95%; acquisition pauses during adjustment. No signal, exposure limits, capture failures, and iteration limits are reported separately instead of as success. |
| **Background** | Bg Capture / Clear for dark-frame subtraction. Exposure, gain, readout, or pixel-format changes retain the dark frame but label it `Bg: ON (stale)` until recaptured or cleared. Thr (threshold) zeroes pixels below the given value *after* dark-frame subtraction. |
| **FPS / warnings** | Cam / UI / Plot frame rates plus independent `SAT` and `EDGE` live-frame reliability states and a `COLOR: mono` warning for converted color/Bayer frames |
| **Profiles / Histogram** | Collapsible X/Y slice profiles and intensity histogram |

**Settings panel** (toggle via header ⚙ button, 4 tabs):
- **Camera:** pixel format, readout config (sCMOS), gain, exposure limits, config save/load (`runtime/camera_config.cfg`; acquisition pauses briefly during the SDK operation; actual hardware settings are read back and synchronized to all pages even after a partial load failure)
- **ROI:** center CX/CY + W/H in px, validated against sensor
- **Display:** colormap, max px
- **Analysis:** compute checkboxes (D4σ, FWHM, Gaussian fit), analysis resolution, pixel size, delta font, and rolling-average enable/window/reset controls

All tabs share the active width metric, threshold and analysis settings.
Refreshing preserves the selected metric, including **1/e²**. At least one
width metric must stay enabled. If you disable the active one, Results uses
the first enabled option in the order D4σ, FWHM, 1/e².

**Gain Index** on PVCAM starts at 1. MVS **Gain** is in dB. Empty exposure,
gain, threshold, resolution, averaging-window and font fields revert to their
current values. An incomplete ROI is rejected before any camera write.

## Usage guide

### Daily beam profiling workflow

1. Start the app: `python live_profiler_web.py --camera 3` (omit `--camera` to pick from a list at runtime from the header bar)
2. Click **Auto Exp** — exposure targets 90% of ADC full scale and succeeds within 85–95%. A blocked/absent beam restores the previous exposure; an unreachable target or camera error is shown as a warning/error rather than success
3. Block the laser, click **Bg** in Background to capture a background frame at the same exposure, then unblock. Background subtraction is now active
4. If D4σ is noisy, set **Thr** (threshold, next to Background controls) to suppress residual background noise — e.g. 3–5 counts. This zeroes out low-level pixels *after* dark-frame subtraction and improves D4σ accuracy. Threshold max auto-adjusts to the camera's bit depth (255 @ 8-bit, 4095 @ 12-bit, 65535 @ 16-bit)
5. Known models default to µm using their model pitch. Unknown models remain in px until a verified pixel size is entered. Use the dropdown next to Results to select available units
6. Read beam widths from the Results panel. Switch the **metric dropdown** (D4σ / FWHM / 1/e²) to compare different width measures. Enable Gaussian fit in Settings → Analysis to see 1/e² and R²
7. For a steadier readout, enable **Average** in Settings → Analysis, choose the frame window, and watch `AVG n/N` fill. Use **Reset** before starting a new comparison.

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
├── analysis_service.py      # Shared analysis jobs and versioned publications
├── camera_session.py        # Camera operations, background provenance and state
├── measurement_statistics.py # Rolling scalar measurement average
├── server_shutdown.py       # WebSocket shutdown during application exit
└── utils.py                 # Pixel format conversion utilities
tests/                       # Standard-library unittest suite
live_profiler_web.py         # NiceGUI browser-based profiler (primary UI)
AGENTS.md                    # Agent-only repository contract
KNOWN_ISSUES.md              # Confirmed gaps; not an autonomous backlog
runtime/                     # Ignored local configs, captures, exports, logs
```

## License

MIT
