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

## Starting on Windows

### Using the portable build

1. [Download the latest Windows x64 build (.7z)](https://github.com/lga1153/vibeBeamProfiler/releases/latest/download/VibeBeamProfiler-windows-x64.7z). On Windows 11 24H2 or later, right-click it and choose **Extract All**. If that option is unavailable, use [7-Zip](https://www.7-zip.org/). Extract to a writable folder and keep `app/` next to the EXE.
2. Double-click **`VibeBeamProfiler.exe`**. The browser opens automatically and the terminal shows the server status. Python, uv and an internet connection are unnecessary on the receiving machine.
3. To try synthetic data without a camera, open PowerShell in that folder and run `.\VibeBeamProfiler.exe --demo`. Install the appropriate vendor drivers for real hardware.

If the browser closes, press **O** in the original terminal to reopen the running server.
Use **Quit** in the browser or **Q** in the dashboard and keep the terminal open until the app exits.

### From source

Double-click **`VibeBeamProfiler.cmd`** on Windows. The launcher uses the project's
`.venv\Scripts\python.exe` if present. Otherwise it uses an installed copy of uv
to run `uv run --locked`. The first run from source may need internet access.
Run `uv sync --locked` in the project root after dependency changes.

Development uses Python 3.12 with `pyproject.toml` and `uv.lock`.
Both `python live_profiler_web.py` and `uv run live_profiler_web.py` remain supported.

### Camera SDKs (install only what you need)

Install the SDK for each camera family you use. Demo and idle mode work without a camera SDK.
If the console lists a backend as unavailable, check its driver and runtime.
Hikvision MVS requires both the Python bindings and the 64-bit runtime DLLs.
After installation, launch from a new terminal to pick up the updated \`PATH\`.

#### Hikvision (MVS SDK)

Download and install [Hikvision MVS](https://www.hikrobotics.com/en/machinevision/service/download/?module=0) for Windows.
Set the environment variable:
```
MVCAM_COMMON_RUNENV=C:\Program Files (x86)\MVS\Development
```
No additional Python package needed (the MVS Python bindings ship with the SDK).

#### Teledyne Photometrics (PVCAM)

1. Install the [PVCAM driver](https://www.teledynevisionsolutions.com/products/pvcam-sdk-amp-driver/)
2. PyVCAM ships in the portable build. For a source checkout, uv installs it.

The PVCAM runtime DLLs are bundled with the driver; no environment variable needed.

## Quick start

The examples assume an activated project environment. Replace `python live_profiler_web.py`
with `.\VibeBeamProfiler.cmd` or `.\VibeBeamProfiler.exe` to use the same options with either launcher.

```
# Browser mode. Restore the last camera or stay idle.
python live_profiler_web.py

# Start a specific device from the current zero-based Available list
python live_profiler_web.py --camera 1

# Use synthetic data (no camera needed)
python live_profiler_web.py --demo

# Use a specific server port
python live_profiler_web.py --port 8090

# Start the server and open the browser later
python live_profiler_web.py --no-browser

# Plain log output
python live_profiler_web.py --no-tui

# Native window, requires a separate pywebview installation
python live_profiler_web.py --native

# Check the version and options
python live_profiler_web.py --version
python live_profiler_web.py --help
```

The terminal displays the local URL (typically `http://127.0.0.1:8080`). If
port 8080 is busy, browser mode automatically tries ports 8081 through 8179.
An explicitly specified `--port` is used strictly and reports an error if it
is already occupied. Native mode continues to choose an available port
automatically unless `--port` is specified. The locked environment and the
portable builds omit optional pywebview. Browser mode is the default.

On first use, select a device in **Available**, click **Connect**, then click
**Start**. In subsequent sessions, **Settings → Camera → Restore last camera at
startup** is on by default. The app records the last camera you successfully
opened and its latest Active or Standby state in `runtime/user_settings.json`.
If you open B while A is streaming, B is the startup target, even if B stays
in standby. Normal **Quit** preserves this choice. Disconnecting that device
or using **Disconnect All** clears it.

Without `--camera`, the app opens at most one device. Its backend and serial
number or MAC must match uniquely in the passive scan. First use, disabled
restore, a missing or invalid record, an unavailable device, or an uncertain
identity leaves the app idle. An explicit `--camera N` takes priority and
starts that device. A failed selection never falls back to index 0.
`--demo` takes precedence over both, skips hardware discovery and leaves
real-camera preferences untouched. Startup never loads an SDK snapshot,
background or reference from disk.

### Status console and logs

The interactive Windows dashboard updates once per second. **Web UI** shows whether a
page has control. **Acquisition** counts new frames published by the current source.
**Analysis** counts results accepted for the current configuration. Each row shows
the rate per second and the time since the last update. Rates reset on a source switch.
`Idle` means there is no active source. `Waiting` means the first update is pending.
The dashboard never scans for or opens cameras.

| Key | Action |
| --- | --- |
| **O** | Open the running server on its actual port. Take over manually if another page has control. |
| **L** | Open `runtime/logs/` to inspect past events in a text editor. |
| **Q** | Request a clean shutdown. If release fails, the handle is retained. Check the connection and retry. |

The panel shows up to six recent events. Redirected input or output, unsupported
terminals, windows smaller than 58 columns by 17 lines and `--no-tui` use plain
logs without dashboard shortcuts. Logs are written asynchronously to
`runtime/logs/profiler-<port>.log` or `profiler-native.log` for an automatic native port.
Each file rolls at about 10 MiB with up to five backups. If the writer falls behind
and the queue fills, the app skips records and reports the count. Logs can include
device identifiers. Review them before sharing.

### Building the Windows x64 archive

**Publishing on GitHub** is manual. Once the workflow is on the default
branch, select **Actions → Publish Windows x64 → Run workflow** and choose
the branch to publish. Unit tests run locally.

The workflow builds, verifies and uploads the archive before replacing the
entire `latest` release, including its notes and attachments. It points the
`latest` tag at the selected commit and publishes the new release with the
version from `pyproject.toml` in its title. The download filename stays
`VibeBeamProfiler-windows-x64.7z`. This also applies when the version changes.
Other releases are untouched. The repository must allow updates to this tag
and release.

**Local build** requires uv and [7-Zip](https://www.7-zip.org/) on Windows x64.
Install 7-Zip in its default location or put `7z.exe` on `PATH`.
Run the following command from the project root.

```powershell
uv run --no-project --managed-python --python 3.12 tools/build_windows.py
```

The only output is `dist/VibeBeamProfiler-<version>-windows-x64.7z`.

The script prepares an isolated environment with `uv sync --locked` and uses
uv-managed CPython and the Windows launcher bundled with pip. It omits dependency
test data, JavaScript source maps and unused components such as OpenCV video I/O
plugins. Before replacing the output file, it extracts the new archive and
checks the launcher, analysis, JPEG encoding and SVG plots in that copy.
When changing dependencies or adding features, review the file
filters in `tools/build_windows.py` and test the extracted build.
It excludes the project's `.venv/`, `runtime/`, camera settings and vendor SDKs.
On launch, the extracted app creates its own `runtime/` beside the EXE.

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

### Choosing and switching cameras

**Available** lists detected devices. **Connected** lists sessions, including
any awaiting recovery or release. Its count shows how many handles the app
holds. The badge identifies the active camera. Selecting an item alone never
opens a camera or starts acquisition.

| Action | Effect |
| --- | --- |
| **Refresh** (circular arrow) | Rescan all backends without opening handles. A scan error is reported separately from an empty list. PVCAM may supply only a name. Cached serials are hints until checked on the open handle. |
| **Connect** | Open the selected available device, verify its identity and read its settings. It enters **Standby** and can still be unavailable to other applications. Repeat for additional devices. |
| **Start** | Stream the selected connected camera. The previous source must stop first and retains its handle. A failed start leaves other cameras in standby. |
| **Stop** | Stop the selected camera and retain its connection. No automatic restart follows a manual stop. |
| **Reconnect** (sync icon) | Release and retry the selected session. The original identity must be verified before restoring settings. |
| **Disconnect** | Cancel retries and release the selected camera. Releasing the active camera leaves the others in standby. |
| **Disconnect All** | Attempt every release and return to **Idle** when all succeed. You can connect again without restarting. |

Exposure, gain, ROI, pixel format, readout and configuration controls apply
to the active camera. When none is streaming they apply to the selected
standby device. **Auto Exp** and **Bg** need an active source. Connecting or
releasing a standby device leaves live measurements and the average intact.
Starting a new acquisition clears the previous image, plots and statistics.
Readouts appear only after a new frame has been analyzed.

### Main page and recovery

- The first connected browser page controls the app. A second page only
  offers **Take over**. The old page loses control immediately, including
  queued commands and **Quit**. An SDK call already underway completes with
  readback or cleanup. The new page reflects the actual state.
- Reloading, closing or taking over a page preserves camera connections,
  acquisition and measurements. Unsubmitted edits and display size belong
  to that page. Monitoring continues with no browser open. Use **Quit** to
  release all devices and stop the server.
- Only unexpected loss of an active stream triggers retries, at 0, 5, 15,
  30 and 60 seconds. Each attempt requires a unique match to the original
  serial or MAC. Identity conflicts stop retries. If recovery ends, use
  **Refresh** and **Reconnect**, or disconnect the old session and select
  a device manually. A name alone cannot authorize automatic recovery.
- If stopping fails, another source cannot start. If release fails, the
  original handle stays listed and blocks reopening that camera and SDK
  cleanup. Retry **Stop**, **Disconnect** or **Disconnect All** after
  checking the connection. If identity verification and release both fail,
  the app blocks further opens on that backend until the unverified handle
  is released. The runtime logs include driver and retry details.
- Each verified camera has separate in-memory settings, pixel pitch, background
  and reference. Reopening it in the same process attempts to restore compatible
  state. Check the optical setup when you see `Bg: ON (restored)`. Incompatible
  data is cleared with a warning. Clearing a background or reference during
  recovery also applies to the recovered session.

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
- **Camera** includes startup restore, pixel format, sCMOS readout, gain, exposure limits and explicit SDK **Save** / **Load** using `runtime/camera_config.cfg`. Acquisition pauses for SDK file operations. Hardware settings are read back even after a partial failure.
- **ROI:** center CX/CY + W/H in px, validated against sensor
- **Display:** colormap, max px
- **Analysis:** compute checkboxes (D4σ, FWHM, Gaussian fit), analysis resolution, pixel size, delta font, and rolling-average enable/window/reset controls

The active metric, threshold and analysis settings persist across refreshes
and takeovers, including **1/e²**. At least one
width metric must stay enabled. If you disable the active one, Results uses
the first enabled option in the order D4σ, FWHM, 1/e².

**Gain Index** on PVCAM starts at 1. MVS **Gain** is in dB. Empty exposure,
gain, threshold, resolution, averaging-window and font fields revert to their
current values. An incomplete ROI is rejected before any camera write.

## Usage guide

### Daily beam profiling workflow

1. Launch the profiler. If idle, select **Available → Connect**. Select the desired camera in **Connected** and click **Start** if it is in standby.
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
- Click **Clear** to remove the reference. **Settings → Analysis → Delta font** sets the maximum overlay text size. Long labels shrink to fit the image.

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
├── application.py           # Process lifecycle and health monitor
├── status_console.py        # Read-only status, Windows terminal and shortcuts
├── runtime_log.py           # Asynchronous rotating logs and recent events
├── application_state.py     # Per-camera state, readbacks and image snapshots
├── preferences.py           # Startup selection and persistent intent
├── camera_session.py        # Connections, source switching and release
├── camera_recovery.py       # Health policy and identity-checked retries
├── camera_controls.py       # Hardware commands and temporary stream pauses
├── camera_operations.py     # Driver calls, configuration and readback
├── control.py               # Exclusive page control
├── measurements.py          # Active source and versioned analysis results
├── presentation.py          # Units, measurements, reference deltas and warnings
├── image_rendering.py       # Raw image, JPEG and SVG overlays
├── plots.py                 # Profiles and histogram
├── web_ui.py                # Page lifetime and takeover
├── profiler_view.py         # Main page actions, drafts and rendering
├── web_widgets.py           # NiceGUI layout and widgets
├── measurement_statistics.py # Rolling scalar measurement average
├── server_shutdown.py       # WebSocket shutdown during application exit
└── utils.py                 # Pixel format conversion utilities
tests/                       # Standard-library unittest suite
live_profiler_web.py         # NiceGUI browser-based profiler (primary UI)
VibeBeamProfiler.cmd         # Windows launcher for a source checkout
tools/build_windows.py       # Windows x64 portable 7z builder
.github/workflows/windows.yml # Manual Windows build and release
AGENTS.md                    # Agent-only repository contract
runtime/                     # Ignored local configs, captures, exports, logs
```

## License

MIT
