# VibeBeamProfiler

Low-cost laser beam profiler using industrial cameras. Real-time 2D Gaussian
fit, D4σ width, alignment overlay, and dark-frame subtraction — all in a
browser.

> **Algorithm review** — Codex (GPT-6.3 Astra Max) reviewed the beam analysis
> algorithms and their implementation and checked the results using synthetic
> images. With proper experimental procedures and the
> [measurement conditions](#experimental-and-measurement-conditions) described
> below, the **beam centroid and principal-axis D4σ beam widths** calculated
> by the profiler follow the corresponding definitions in
> [ISO 11146-1:2021](https://www.iso.org/standard/77769.html).
>
> The profiler is intended for alignment and relative comparisons and has
> not been calibrated for metrology.

Supported cameras: Hikvision USB3/GigE (MVS SDK) · Teledyne Photometrics
PCIe sCMOS (PVCAM/PyVCAM) · Windows USB video cameras (DirectShow) · GenTL cameras

[中文说明](README.md)

## Starting on Windows

### Using the portable build

1. [Download the latest Windows x64 build (.7z)](https://github.com/lga1153/vibeBeamProfiler/releases/latest/download/VibeBeamProfiler-windows-x64.7z). On Windows 11 24H2 or later, right-click it and choose **Extract All**. If that option is unavailable, use [7-Zip](https://www.7-zip.org/). Extract to a writable folder and keep `app/` next to the EXE.
2. Double-click **`VibeBeamProfiler.exe`**. The browser opens automatically and the terminal shows the server status. Python, uv and an internet connection are unnecessary on the receiving machine.
3. To try synthetic data without a camera, open PowerShell in that folder and run `.\VibeBeamProfiler.exe --demo`. Install the appropriate vendor drivers for real hardware.

Only one instance of VibeBeamProfiler can run on a Windows computer at a time.
Source launches, portable builds and `--demo` share this limit, even across different
ports or installation folders. A second launch reports the conflict and exits before
port selection or camera SDK initialization. The running instance stays active.
`--help` and `--version` remain available.
If the browser closes, press **O** in the original dashboard or open the URL in the
original terminal. If a page already has control, the new page still requires **Take over**.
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
After installation, launch from a new terminal to pick up the updated `PATH`.

If an SDK fails to initialize, the app reports the error and skips that backend
for the rest of the session. Other initialized backends remain available.
Restart the app after fixing the driver. **Refresh** only updates the device list.

#### Hikvision (MVS SDK)

Download and install [Hikvision MVS](https://www.hikrobotics.com/en/machinevision/service/download/?module=0) for Windows.
Set the environment variable:
```
MVCAM_COMMON_RUNENV=C:\Program Files (x86)\MVS\Development
```
No additional Python package needed (the MVS Python bindings ship with the SDK).
When opening the camera the app requests **TriggerMode Off**. If triggering
remains enabled, the app reports an error and closes the connection even if
the driver reported success. This avoids repeated timeouts and retries.
Before switching from automatic to manual exposure or gain, the app verifies
that the corresponding camera auto mode switched off.
Each configuration readback in the web app checks **TriggerMode**, **ExposureAuto**
and **GainAuto**. If any of these are enabled,
the app names the setting and keeps acquisition stopped.
Live acquisition temporarily switches a single-frame or finite-burst camera
to **Continuous** and restores the previous mode on stop. If the app cannot
verify the switch, streaming stays stopped. Single automatic exposure trials
do not require a switch to continuous mode.
Frames with packet loss reported by MVS are excluded from measurements,
background capture and automatic exposure. Packet loss and conversion failures
count as acquisition errors. If MVS cannot release a frame buffer, the worker
stops and the app handles the fault.
Supported unsigned monochrome formats include **Mono10Packed** and **Mono12Packed**.
For `Mono8_Signed`, switch to an unsigned format in the camera utility before
profiling. The app discards truncated frames and unexpected decoder output.

On some MVS cameras, `FrameSpecInfo` overwrites the first sensor pixels with
exposure, gain or other data. This occurred on the MV-CS200-10UM in Mono8,
Mono10Packed, Mono12Packed and Mono12. For streaming and automatic exposure,
the app temporarily disables enabled frame information fields and restores
their switches and selector after the driver confirms acquisition has stopped.
It restores the selector even if all switches were already off.
On reopening the device, MVS may reset the selector to Timestamp. This only
changes which switch is selected for inspection.
If a field cannot be disabled, acquisition stays stopped. If restoration
fails, retry **Stop**. The first image row stays intact and the app does
not write nonvolatile settings. If the SDK separately reports a nonzero
frame exposure, frames with a substantial mismatch are discarded. A zero
exposure field means the information is unavailable.

#### Teledyne Photometrics (PVCAM)

1. Install the [PVCAM driver](https://www.teledynevisionsolutions.com/products/pvcam-sdk-amp-driver/)
2. PyVCAM ships in the portable build. For a source checkout, uv installs it.

The PVCAM runtime DLLs are bundled with the driver; no environment variable needed.
The host must deliver uncompressed, single-sample pixels with a storage width
matching PyVCAM. Camera-side compression is fine if the driver decompresses
the data. The app leaves compression settings unchanged. Older drivers without
host format nodes keep their existing read path. Header-only and invalid ROIs
are excluded from measurements and automatic exposure.

#### Generic USB video cameras

On Windows, select a USB video device such as a UVC webcam under `usb` in
**Available**. **Refresh** only lists devices. **Connect** opens the selected
device in its default DirectShow mode. The driver must deliver video that
DirectShow can convert to RGB24. The driver controls exposure, gain, hardware
ROI and pixel format, so the corresponding controls are disabled. A device
path identifies a manual selection. Without a verified serial or MAC, you
must select the camera again after a restart or unplugging it. If the old
session is still listed, click **Disconnect**, then **Refresh**. For USB3
Vision industrial cameras, use the vendor backend or GenTL.

Video frames are converted to 8-bit gray. The camera may already have applied
auto exposure, resizing, compression or color processing. Readouts and exported
arrays represent those gray levels. Use them for viewing and alignment. Keep
units in px unless you have verified the output pixel spacing.

#### GenICam (GenTL)

**The Windows portable build includes `harvesters` and `genicam`.** Install
the camera vendor's 64-bit GenTL producer (`.cti`), then double-click
`VibeBeamProfiler.exe`. The app normally finds the `.cti` automatically.
Ordinary USB video cameras use DirectShow and need no GenTL producer.

**For source checkouts**, also run these commands in PowerShell at the
project root. Keep `--extra gentl` on subsequent syncs.

```powershell
uv sync --locked --extra gentl
.\.venv\Scripts\python.exe live_profiler_web.py
```

At startup and on **Refresh**, the app enumerates vendor SDKs first, then
searches the directories in `GENICAM_GENTL64_PATH` in order for `.cti` files.
Separate absolute directories with semicolons on Windows. Use only trusted
vendor directories because discovery executes native code. Unused producers
are probed in separate processes so a failing probe does not hide other
devices. Refresh does not open cameras or interrupt an active stream.

- When both routes uniquely identify the same camera, **Available** shows
  the vendor entry once. Cameras missing from the vendor SDKs still appear
  under `gentl`, even when other cameras use native drivers.
- On **Connect** or `--camera N`, if the native SDK cannot create or open a
  handle, the app can try GenTL for that camera after confirming release.
  Identity mismatches, failed cleanup and acquisition errors never trigger
  a backend switch. Startup restore and automatic recovery still require
  the original backend and a unique matching identity.
- To select a single producer, pass `--gentl-cti "C:\Vendor\GenTL\Producer.cti"`
  or set `VIBEBEAM_GENTL_CTI` to the full file path. The command line takes
  precedence. This disables automatic producer discovery and keeps separate
  `gentl` entries available for diagnostics. Disconnect a camera before
  switching it to a different backend.

The backend supports one image stream with a verifiable frame size and format.
Supported formats are Mono8/10/12/14/16, Mono10Packed, Mono12Packed, Mono10p,
Mono12p and RGB8/BGR8 (converted to grayscale). It requests continuous
acquisition and turns off triggering and camera-side auto exposure and auto
gain where available. Controls depend on writable GenApi nodes. Mono8,
Mono10, Mono12 and both Packed formats were tested on the MV-CS200-10UM
with `MvProducerU3V.cti` from MVS 4.7.1.4.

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

By default, only this computer can access the app. To control it from another
computer on a trusted network, run `python live_profiler_web.py --allow-lan`.
This listens on every IPv4 interface. The app has no login, so anyone who can
reach the port can take control. The option cannot be combined with `--native`.

On first use, select a device in **Available** and click **Connect** to start
acquisition. If A is running, connecting B verifies B first, then stops A
and keeps it connected. B starts only after A has stopped. To switch back,
select A in **Connected** and click **Start**.

By default, the app records the last camera you successfully opened and its
latest Active or Standby state in `runtime/user_settings.json`. What you do
before quitting determines what happens on the next normal launch.

- **Quit** preserves this camera and its state. Click **Stop** before quitting
  to restore the connection in standby.
- To start idle next time, click **Disconnect** for that camera or **Disconnect All**
  before quitting. Disconnecting another camera leaves the startup record intact.
  The app keeps manual pixel pitches.

An existing `"restore_last_camera": false` setting still applies. A damaged device
record will not turn startup restore back on when you connect manually.
The settings file accepts UTF-8 with or without a BOM. Duplicate fields
invalidate a device record. An explicit opt-out survives conflicting camera
records in the same file.

Without `--camera`, the app opens at most one device. Its backend and serial
number or MAC must match uniquely in the passive scan. First use, disabled
restore, a missing or invalid record, an unavailable device, or an uncertain
identity leaves the app idle. An explicit `--camera N` takes priority and
starts that device. A failed selection never falls back to index 0.
`--demo` takes precedence over both, skips hardware discovery and leaves
real-camera preferences untouched.

Automatic startup restore remembers the device and its Active or Standby
state. Exposure, gain, binning and ROI come from the camera when it opens. An explicit
`--camera N` requests a 10 ms exposure, gain 0 on MVS or GenTL or gain index 1
on PVCAM, and a full-frame ROI where supported. Generic USB video uses the
driver defaults. Neither startup path loads
an SDK snapshot, background or reference from disk.

When restoring by MAC, the app checks each address even if a serial number
has become available. Multiple matches on the same backend prevent automatic
opening. A recorded serial number must still match that exact serial.
An MVS serial number that cannot be decoded as UTF-8 is unavailable for
identity checks. A unique, verified MAC can still identify the device.

### Status console and logs

The interactive Windows dashboard updates once per second. **Web UI** shows whether a
page has control. **Acquisition** counts new frames published by the current source.
**Analysis** counts results accepted for the current configuration. Each row shows
the rate per second and the time since the last update. Rates reset when you
switch sources or restart acquisition.
`Idle` means there is no active source. `Waiting` means the first update is pending.
The dashboard never scans for or opens cameras.
If SDK cleanup fails after all handles have been released, the shutdown
log identifies the affected backend.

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

The script prepares an isolated environment with `uv sync --locked --extra gentl` and uses
uv-managed CPython and the Windows launcher bundled with pip. It omits dependency
test data, JavaScript source maps and unused components such as OpenCV video I/O
plugins. Before replacing the output file, it extracts the new archive and
checks the launcher, GenTL backend initialization, analysis, JPEG encoding
and SVG plots in that copy.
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

### Experimental and measurement conditions

The statement above applies to the stigmatic and simple astigmatic beams
covered by ISO 11146-1. The profiler uses intensity-weighted first moments for
the centroid and second central moments for the widths along the two principal
axes. Check the following conditions when taking measurements.

- **Exposure and sampling** — Keep the camera within its linear response range
  and avoid saturation. Sample the beam adequately even along its minor axis.
  In **Full ROI** mode, increase **Analysis px** to check whether the measured
  widths change appreciably.
- **Beam coverage and integration** — The sensor, camera ROI and integration
  window must each capture the beam, including faint tails that contribute
  appreciably to the second moments. Keep other spots and stray light out of
  the integration region.
- **Background and threshold** — Block the beam and click **Bg** without
  changing exposure, gain, readout mode or pixel format. Unblock the beam and
  vary **Thr** slightly to check whether residual background or loss of the
  beam tails appreciably shifts the centroid or changes the widths.
- **Pulsed beams** — Set trigger timing and exposure for the repetition rate
  so each exposure records the intended number of pulses.

### Data, coordinates, and units

- A camera frame is a 2D grayscale array. Supported MVS monochrome formats
  preserve their native count values and enter the application as `float32`.
  This includes legacy `Mono10Packed` (0–1023) and `Mono12Packed` (0–4095).
  Both store two pixels per three bytes, with a layout different from
  `Mono10p` and `Mono12p`. The profiler reads counts directly from the packed bytes.
  On an MV-CS200-10UM with MVS SDK 4.7.1.4, converting `Mono10Packed` to
  `Mono16` put the upper eight bits in positions 15–8 and the lower two in
  positions 5–4. Shifting that SDK result right by six loses the lower two bits.
  After a format switch, frames whose pixel type
  differs from the camera readback are excluded from analysis and automatic
  exposure. Earlier versions mixed bits between adjacent pixels in these formats. Recheck measurements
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
  acquisition-frame value before colormapping, JPEG encoding, background
  subtraction, thresholding, or rolling averaging. Converted color frames show
  gray levels in place of sensor counts. After a window or pane resize,
  the crosshair and readout follow the pixel under the stationary pointer.
  The readout clears when the pointer leaves the image.
- Core positions and widths use acquisition-frame pixels. **Native pixel size (µm)**
  is the pitch of a single sensor pixel. On each axis, the output pixel spacing
  equals the native pitch times the binning and decimation factors on that axis.
  When both axes have the same spacing, results, cursor positions, alignment
  differences and profiles use that spacing for µm and divide by 1000 for mm.
  For example, with the MV-CS200-10UM's 2.4 µm pitch and either 2×2 binning or
  2×2 decimation, 50 px corresponds to 240 µm. Only px is available when
  the two spacings differ or the pitch is unknown. Physical units describe the
  **camera sensor plane only** and exclude imaging magnification.
  In mm, positions, references and alignment differences use four decimal
  places and Results widths use five. This retains the same detail as the µm
  readout. Display precision does not imply measurement accuracy.
- **Settings → Analysis → Native pixel size (µm)** shows the pitch and its source.
  A verified **Manual** value takes priority. On each connection or reconnection,
  the app reads pitch once through the current camera handle. It never opens a
  second connection to look up pitch. Both Hikrobot MVS and generic GenTL read the
  [GenICam](https://www.emva.org/wp-content/uploads/GenICam_SFNC_v2_8.pdf#page=51)
  nodes `SensorPixelWidth` and `SensorPixelHeight` in µm. `PixelSize` reports bits per pixel.
  **PVCAM** reports centre spacing through `PARAM_PIX_SER_DIST` and `PARAM_PIX_PAR_DIST`
  in nm, which the app converts to µm. Two valid but unequal pitches display
  **X ≠ Y** and keep automatic measurements in px.
- If either reading is missing or invalid, the app looks up the exact model in
  `PIXEL_SIZE_UM` (**Model**). Examples include 2.4 µm for the MV-CS200-10UM and
  4.8 µm for the [MV-CU013-A0UM](https://www.hikrobotics.com/cn2/source/vision/video/2026/3/26/机器视觉标准产品手册-V.121.CN.26Q1.1（阅读版）.pdf#page=11).
  **Unknown** keeps measurements in px. Generic USB video (DirectShow) skips
  detection because the video driver can resize the image.
- Manual input must be finite and positive. The field keeps the entered precision.
  The app saves manual values in `runtime/user_settings.json` by backend and
  verified serial number or MAC. Clear the field to remove the override and
  restore the automatic result for this connection. Manual values in Demo, on
  generic USB video, and on unidentified cameras apply only to the current session.

### Per-frame processing order

**Settings → Analysis** defaults to **Adaptive** for one nearly round spot. Choose **Full ROI**
to measure the entire field, for example the combined distribution of several
spots. Neither mode changes the camera ROI. Consider setting a new measured
reference after changing modes.

1. Read the latest raw pixels, metadata, acquisition generation and publication
   sequence once per frame. `Peak` and saturation always use the original raw ROI.
   Frames with dimensions different from the current ROI readback count as
   acquisition errors and are excluded from analysis and background capture.
2. Match the dark frame by camera identity and sensor coordinates, cropping a
   covering capture to the current ROI. Incompatible captures are retained but
   excluded until recaptured or compatible again. Matching shapes alone are insufficient.
3. **Adaptive** keeps native pixels. **Full ROI** uses OpenCV `INTER_AREA` to
   resize the frame and dark image if the frame exceeds **Analysis px** (default
   512 wide). The scaled height is rounded down to at least one pixel.
4. Replace nonfinite inputs with zero, clamp negative inputs and subtract any
   active dark frame pixel by pixel. Adaptive uses the signed residual for
   localization. For measurement, clamp negative residuals, calculate `Power`
   across the field, then zero pixels strictly below **Thr**. The comparison
   retains equality and uses the stored residual without rounding Thr down.
   The same rule applies to secondary spots and edge warnings. Thr starts at 0
   for cameras. The synthetic `--demo` starts at 12 counts for its 5-count
   pedestal and 2-count noise standard deviation.
5. Measure the intensity centroid, D4σ, X/Y FWHM and optional Gaussian fit in
   the selected region. Adaptive adds back the window origin. After resizing,
   Full ROI restores signal centers with `(coordinate + 0.5) * axis_scale - 0.5`
   separately for each axis. X and Y FWHM use the width and height ratios,
   respectively. For example, resizing 2048×23 to 512×5 gives factors of 4 and
   4.6. For D4σ and valid Gaussian fits, scale the whole ellipse along X and Y
   before recovering the principal axes and angle. Ellipticity uses the restored
   D4σ minor-to-major ratio. Scaling cannot recover lost detail. Increase
   **Analysis px** to cross-check small spots.
6. The image, histogram and X/Y slices through the live centroid use raw counts
   even while averaging. An all-black frame puts every pixel in the first
   histogram bin and sets the peak to zero. Nonfinite values do not contribute
   to the histogram, peak or saturation counts. Profiles plot them at zero and the cursor
   reports the raw reading as unavailable.

### Adaptive integration window

- Locate the spot independently for each frame. Estimate background `b` and
  noise standard deviation `s` from a regular sample of the signed residual
  (up to 128 points per axis) using the median and `1.4826 × MAD`. If MAD is
  zero, use adjacent differences to estimate noise. This estimate is for
  localization only. It never raises Thr or subtracts an extra offset from the measurement.
- Search the unsmoothed native grid at `b + max(6s, 0.1 × (peak − b))` for
  eight-connected regions of at least nine pixels spanning at least two rows
  and two columns. At least one pixel must pass Thr. If an isolated bright
  pixel pushed the cutoff too high, retry once using the highest value below
  the cutoff.
- Estimate the initial centroid and projected widths from the largest region
  by pixel count, subtracting `b` from its intensities. If several regions
  qualify, recheck connectivity halfway between `b` and the detection cutoff.
  Treat them as one spot only if they connect and all fit in the initial
  window. This avoids flagging noisy fragments near the edge of a broad spot.
  The recheck does not change integration weights.
- Each iteration computes OpenCV intensity moments on the same
  frame with dark correction and Thr applied in the current rectangle.
  Center the next rectangle on the centroid and round its origin and side
  lengths to integer pixels. The sides are `2 × Dx` and `2 × Dy`, using the
  sensor-axis projections `Dx = 4√Cxx` and `Dy = 4√Cyy`. The rectangle stays
  aligned with the sensor regardless of ellipticity and angle. Displayed D4σ
  diameters remain ordered by principal axis. The axis angle can be sensitive
  to noise when the spot is nearly round.
- Stop when the integer box stays fixed. From the second iteration onward,
  also stop if the Euclidean centroid shift is below **0.05 px** and both
  projected widths change by less than **0.5%** each. Limit the search to
  **six iterations**. FWHM and the Gaussian fit use the final measured window.
  The fit retains its own sampling stride.

### Window status and troubleshooting

`Adaptive · 2/6` beside **Results** means the window settled in two iterations.
Hover for the size and origin or the reason for rejection. `Skipped 3/30` means
three rejected measurements in the last 30 analyzed frames. Hover for the
breakdown. Changing sources or analysis settings, or resetting Average, clears
the history. This counter does not measure dropped camera frames.

| Status | Meaning and action |
| --- | --- |
| `Unstable · 6/6` | The window was still changing after six iterations on the same frame. Hover for the last shift and largest relative width change. Check residual background, stray light and faint wings before adjusting Thr. |
| `ROI limit` | The proposed window extends past the camera ROI. Check background-driven expansion, recenter the beam or enlarge the ROI. This is independent of `EDGE WARN`. |
| `Multiple spots` | Separate bright regions were detected. Isolate one with the camera ROI or choose Full ROI to include the whole field. |
| `Sparse signal` | Too few connected pixels or too small a window. Check noise, hot pixels and spot sampling. |
| `Weak signal` | No clear peak above background noise or no signal passing Thr within the window. Check exposure, background and Thr. |
| `No signal` | No positive pixels remain after background subtraction and Thr. The original no-signal placeholder values are retained. |

These frames do not enter the rolling average. **Set Ref** is disabled, existing
references stay visible and the live measurement overlay and alignment deltas
are hidden. Unavailable spot metrics show `—` except for the `No signal`
placeholders. Raw images, profiles, histograms and live Peak and Power keep
updating. Profiles on rejected frames use the last trial center if available,
or the placeholder center otherwise. The next frame starts a fresh search.

**Convergence indicates a stable window.** Second moments weight distant
pixels by squared distance. A larger window can admit more positive background
residuals, increasing the width and expanding the next window even with a
stationary beam. Recapture the dark frame at the same exposure and gain before
adjusting Thr in small steps. Excessive Thr can remove faint wings. The corners
of the rectangle can collect substantial background on an elongated, tilted spot
and overestimate its minor diameter. A weak satellite, overlapping
spots or a broad halo can escape the multiple-spot warning. If that light
belongs in your measurement, compare with Full ROI and check the effect of
analysis resolution on small spots.

**Thr** is a nonnegative absolute count and may exceed the current full scale.
Within a run, switching cameras, changing bit depth or restarting acquisition
preserves the current value. For example, 1500 stays at 1500 after switching
from 12 to 8 bits, excluding even saturated pixels. With Thr set to 255,
pixels equal to 255 after background subtraction still pass. Thr leaves the
raw image, Peak, Power and saturation checks unchanged.

Click **Bg** to start a capture. `Bg: Capturing` appears while the app waits for
10 distinct new frames. A timeout fails the capture. **Clr** immediately cancels
the wait and clears the background, even during the first capture. Stopping,
switching cameras or quitting interrupts the wait. An incomplete capture, a
size mismatch with the ROI or nonfinite pixels leave the previous background
intact. Background subtraction is physically comparable only while
acquisition conditions remain compatible. Exposure,
gain, readout and pixel-format changes retain the capture with `Bg: ON (stale)`.

### Rolling measurement average

Enable **Average** in **Settings → Analysis** to display the mean of the most
recent unique accepted frames. The window is configurable from 2 to 1000 frames
(10 by default). During warm-up, the compact `AVG n/N` badge beside Results
shows the available sample count; **Reset** starts a new window immediately.

The average covers centroid, all width metrics, axis angles, ellipticity, Peak,
Power, and valid Gaussian R² values. Axis angles use a 180°-periodic circular
mean, so values around 0°/180° average correctly. Invalid Gaussian fits are
excluded from Gaussian width, angle, and R² averages. The displayed image,
histogram, and X/Y profiles remain the latest raw frame, while Results, the beam
overlay, Alignment deltas, and Set Ref use the averaged measurements.

The window resets after camera or measurement-setting changes, including
exposure, gain, auto exposure, ROI, readout/pixel format, integration mode, background, threshold,
and Gaussian computation. Metric, unit, colormap, and
reference changes do not reset it. Averaging is for responsive relative
comparison; it does not add calibration or metrology-grade accuracy.

### Mathematical definitions

Let `I(x, y)` be the processed pixels in the integration region and
`P = Σx,y I(x, y)`. This sum normalizes the moments. The displayed `Power`
uses the entire field before thresholding.

**Centroid.** For nonzero `P`, the first-moment centroid is

```text
cx = Σ(x I) / P
cy = Σ(y I) / P
```

An empty frame retains the legacy placeholder `(w/2, h/2)` on the original
analysis grid of size `w × h`. If resized, both coordinates still use the
horizontal scale. This placeholder does not indicate a measured position.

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
half height and linearly interpolates both outer crossings. Even a single
sample above half height can have a crossing on each side. Treat such narrow
peaks as undersampled. FWHM describes X/Y slice widths.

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
Live and reference angles use one decimal place. Angles that round to 180.0°
display as the equivalent 0.0°.

### Peak, Power, display, and limitations

- `Peak` is the maximum raw full-resolution ADC count, suitable for saturation
  awareness. It is not affected by background subtraction, threshold, or
  analysis downsampling.
- `Power (a.u.)` sums nonnegative dark-corrected counts across the entire
  camera ROI before Thr. When Full ROI uses resizing, the sum is multiplied
  by the full/analysis pixel-count ratio. It is not watts or joules
  and is not normalized for exposure, gain, quantum efficiency, wavelength, or
  repetition rate.
- The main image, X/Y profiles, and histogram show raw counts even when background subtraction
  and thresholding affect the reported measurements.
- Saturation and beam clipping at an ROI/sensor edge can bias every metric,
  especially D4σ. The live status row reports them independently:
  - `SAT WARN` means at least one full-resolution raw pixel has reached the
    current ADC full scale. For 12-bit data the limit is 4095, regardless of
    the integer type used to store the pixels or the bit depth.
  - `EDGE WARN` means the background-subtracted, thresholded analysis signal
    reaches at least 5% of its peak on an ROI or sensor edge. This is a
    conservative indication of possible clipping, not proof of it.
  Neither warning by itself hides readouts. EDGE checks the camera ROI
  boundary, independently of the adaptive box.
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
| **Refresh** (circular arrow) | Rescan initialized backends without opening handles. A scan error is reported separately from an empty list. The pending selection clears if its serial or MAC no longer matches exactly one device. PVCAM may supply only a name. Cached serials are hints until checked on the open handle. |
| **Connect** | Open the selected device, verify its identity, read its settings and start streaming. The previous source stays connected in **Standby**. If a stop cannot be confirmed, the new camera will not start. If the new camera fails to start and can be stopped safely, it stays selected in standby so you can retry **Start**. |
| **Start** | Stream the selected connected camera. The previous source must stop first and retains its handle. A failed start leaves other cameras in standby. |
| **Stop** | Stop the selected camera and retain its connection. No automatic restart follows a manual stop. |
| **Reconnect** (sync icon) | Release and retry the selected session. The original identity must be verified before restoring settings. **Stop** during reconnection leaves the camera in standby if it connects. **Disconnect** or **Disconnect All** cancels the remaining steps and releases the handle once any driver call in progress finishes. |
| **Disconnect** | Cancel retries and release the selected camera. Releasing the active camera leaves the others in standby. |
| **Disconnect All** | Attempt every release and return to **Idle** when all succeed. You can connect again without restarting. |

Exposure, gain, binning, ROI, pixel format and readout controls apply
to the active camera. When none is streaming they apply to the selected
standby device. **Auto Exp** and **Bg** need an active source. Releasing
a standby device leaves live measurements and the average intact.
Starting a new acquisition clears the previous image, plots and statistics.
Readouts appear only after a new frame has been analyzed.

Click the slider icon at the right of the exposure or gain field to open its slider.
Click the icon again, click outside or press Esc to close it. While you drag,
the popup previews the target and the input keeps showing the current readback.
Releasing the slider submits a changed value once. For precise control, type a
value or use the up and down arrow keys, then leave the field.
The app briefly pauses live acquisition, writes the setting, then reads it back
before restarting so old frames cannot enter the new average. Standby cameras
stay idle. Both controls follow the actual readback. The app checks MVS gain
against the camera's limits before writing.
If an **Auto Exp** write fails, the app attempts to
restore the original exposure and reports the final readback. Auto exposure
retries frames with the wrong ROI size or nonfinite pixels before making an
adjustment. A mismatched exposure readback after restoration is reported as a
failure.

During **Auto Exp**, pressing **Stop**, switching sources, reconnecting or
disconnecting the active camera, or quitting cancels further trials. Once the
driver confirms the current grab has stopped, the app attempts to restore
and verify the exposure from before **Auto Exp**. MVS and PVCAM request
at most 250 ms per trial frame poll. Driver cleanup can take additional time.
During regular acquisition, **Stop** keeps the current exposure. Refreshing
or taking over the page leaves automatic exposure running.

Auto exposure assumes steady light and an approximately linear relationship
between peak signal and exposure time. It allows for ADC rounding at low
counts. PVCAM uses the current camera tick
and skips increases predicted to exceed 95% of full scale. If adjacent
ticks are too dim and too bright, it rechecks the lower tick. At the iteration
limit, the controller prefers measured peaks at or below 95%. When the
driver omits its step size, the app rechecks the actual exposure before
capturing. If a further increase would exceed the estimated limit, the app
keeps the measured lower setting and warns you. Manual PVCAM entries still
round down to whole ticks. Light fluctuations or nonlinear response can
still saturate a trial frame. Check the final **Peak** and **SAT** indicators.
If the final exposure differs from the trial exposure, the automatic exposure
result marks the trial peak as unavailable. Even on long PVCAM exposures, a
one-microsecond tick difference counts as a different setting.

If stopping fails, retry **Stop**. The app checks the settings again after
confirming the stop. It verifies exposure, gain, ROI, pixel format, bit depth
and any known or requested readout port, speed and gain indices. If those
checks fail, the app displays `Readback failed`, keeps acquisition stopped and
retains the last confirmed settings. Check the connection and use **Reconnect**.
Missing optional readout labels do not block acquisition or mark the background stale.
PVCAM uses the minimum valid tick count when the initial exposure is zero.
The two limits are read independently, so a missing bound leaves the other in
effect. An unavailable upper limit does not shorten a known long exposure.
Negative, fractional or nonfinite tick counts for the exposure or its limits
cause a readback error.

### Main page and recovery

- The first connected browser page controls the app. A second page only
  offers **Take over**. The old page loses control immediately, including
  queued commands and **Quit**. An SDK call already underway completes with
  readback or cleanup. The new page reflects the actual state.
  Expired requests cannot prevent acquisition from resuming after a settings
  change or consume an automatic reconnection attempt.
- Reloading, closing or taking over a page preserves camera connections,
  acquisition and measurements. Unsubmitted edits and display size belong
  to that page. Monitoring continues with no browser open. Use **Quit** to
  release all devices and stop the server.
- Stream monitoring and **Bg** use both the exposure time and the reported
  frame rate when waiting for a new frame. This accommodates low frame rates
  at short exposures. When the rate is unknown, only exposure time is used.
  After a stalled stream, frame timeout or repeated errors, the app checks
  the active camera again before disconnecting. If frames have resumed normally,
  it keeps the connection. Persistent faults trigger retries at 0, 5, 15,
  30 and 60 seconds. Each attempt requires a unique match to the original
  serial or MAC. Identity conflicts stop retries. If recovery ends, use
  **Refresh** and **Reconnect**, or disconnect the old session and select
  a device manually. A name alone cannot authorize automatic recovery.
  If a PVCAM name now has a different serial, the app rejects the connection
  and drops the stale hint. Disconnect the old session, click **Refresh**
  and select the replacement manually.
- If stopping fails, another source cannot start. If release fails, the
  original handle stays listed and blocks reopening that camera and SDK
  cleanup. Retry **Stop**, **Disconnect** or **Disconnect All** after
  checking the connection. If identity verification and release both fail,
  the app blocks further opens on that backend until the unverified handle
  is released. The runtime logs include driver and retry details.
- Each verified camera has separate in-memory settings, display unit, background
  and reference. Reopening it in the same process attempts to restore compatible
  state. When a serial becomes available later, settings saved under a MAC
  require a unique match and verification of that MAC on the open handle.
  On reconnection the app restores writable binning before the ROI. If restoring
  binning fails, it skips the old crop to avoid applying it to a different grid.
  It checks the final exposure, gain, binning, ROI, pixel format,
  bit depth and recorded readout indices. If acquisition fails to restart,
  the next attempt still uses the pre-fault settings and checks the original
  background and alignment reference for compatibility.
  If startup fails and the driver cannot confirm a stop, retry **Stop**.
  On success the app reads the settings again and applies the same checks
  to the pixel pitch, background and reference. The camera stays in standby
  until you click **Start**.
  If valid settings differ from the saved values, the app reports the
  differences, uses the actual settings and clears the incompatible background.
  A failed ROI restore also clears the alignment reference.
  A change in binning, decimation or image reversal clears the background
  and alignment reference even when the ROI is unchanged. The status line
  identifies active sampling and reversal modes and shows the effective
  spacing or `px only` when binning or decimation is enabled.
  Check the optical setup when you see `Bg: ON (restored)`. Incompatible
  data is cleared with a warning. Clearing a background or reference during
  recovery also applies to the recovered session.

### Zooming and navigating the live image

- Roll the wheel over the image to zoom around the pointer. **Fit** shows the
  entire camera ROI. The maximum **32×** is relative to Fit. Drag with the left
  button to pan. Double-click the image or click **Fit** to return to the full
  view. Ctrl + wheel remains available for browser zoom.
- While zoomed in, the lower-right overview shows the entire acquired frame.
  The cyan box marks the visible area. Click or drag in the overview to move
  across the frame. Use the triangle button to collapse or expand the overview.
- The browser previews the change immediately, then replaces it with detail
  from the raw frame. Above native resolution, pixels are enlarged with nearest
  neighbor sampling. Both views use the live raw peak across the entire camera
  ROI as the color maximum (at least 1 count). Sharp peaks may look dimmer in
  Fit than with the previous scaling based on the downsampled peak.
- Zoom belongs to the current page. Cursor and Target coordinates retain the
  camera ROI origin. Gray Value still samples the raw pixel. Measurements,
  averaging, references, profiles, histogram and SAT / EDGE warnings keep
  their original scope. A spot outside the visible area can still affect the
  readings or trigger a warning. A new acquisition, a hardware ROI change,
  a reload or a takeover restores Fit.

### Right panel sections

Camera and Background stay side by side at normal workspace widths. Exposure limits
and background status sit in their own group headers; controls adapt to the available
width before the groups stack on very narrow panels.
On narrower panels, Δθ appears below the width differences to fit longer readings.
When you widen the panel, the window height limits how tall the plots can grow
to keep the camera status row in view.

| Section | Controls |
|---------|----------|
| **Results** | Select a metric (D4σ / FWHM / 1/e²) and unit. Shows [window status](#window-status-and-troubleshooting), centroid, widths, rotation θ, ellipticity, peak, power and R² (Gaussian fit only). `AVG n/N` appears when averaging is enabled. |
| **Cursor** | While the pointer is over the image, displays its ROI-local position in the Results unit (plus px for µm/mm) and the full-resolution pixel value. Clears on pointer leave or when no valid frame is available. |
| **Alignment** | Set Ref records current beam centroid + widths + peak. Delta (Δ) shows real-time displacement from reference — position, size, and angle — useful for two-beam alignment and focus finding. The overlay dropdown switches the large image text between ΔXY, ΔSize, and Δθ. Target X/Y places a manual crosshair. |
| **Camera** | **Exp (us)** sets the exposure (integration time). The header shows the range in microseconds. Click the field's slider icon for a **Log scale**. Equal distances change the time by the same factor. **Auto Exp** pauses acquisition and targets 90% of ADC full scale, accepting 85–95%. It reports no signal, exposure limits, capture failures and iteration limits separately. |
| **Background** | Bg Capture / Clear for dark-frame subtraction. Exposure, gain, readout, or pixel-format changes retain the dark frame but label it `Bg: ON (stale)` until recaptured or cleared. Thr (threshold) zeroes pixels below the given value *after* dark-frame subtraction. |
| **FPS / warnings** | Cam / UI / Plot frame rates plus independent `SAT` and `EDGE` live-frame reliability states and a `COLOR: mono` warning for converted color/Bayer frames |
| **Profiles / Histogram** | Raw X/Y profiles and a 64-bin intensity histogram. The histogram counts every pixel in the camera ROI and shows counts on a log scale. Each panel collapses independently. |

**Reading the frame rates**

The main UI and diagnostic plots each target about 20 FPS. Each plot update takes the latest
analysis and skips older frames. If an analysis error clears the display, the page discards
plots still rendering from before the error. If the next frame has not arrived, the preview
checks again once after about 10 ms. After decoding, the browser updates the image, overlay,
**Results** and **Alignment** readings together. Diagnostic plots refresh independently.
For large images, workers count pixels in parallel. The histogram
assigns each raw pixel to a bin before storing the bin number (0–63) in a byte. High-bit-depth
and fractional inputs retain the same bin boundaries. Raw frames and measurements are unchanged.

- **Cam** estimates the camera rate from the acquisition sequence numbers of analyzed frames.
  The terminal shows **Acquisition** and **Analysis** separately. The synthetic Demo source
  targets about 30 FPS.
- **UI** counts UI loop iterations. **Plot** counts complete sets of X/Y profiles and a histogram
  rendered by the server per second. The server skips unchanged frame and unit combinations.
  The browser can reuse identical charts.
- If **Plot** stays low, check **Acquisition** and **Analysis** first. Long exposures, sensor
  readout and analysis time can limit the supply of new frames. Short-term readings vary with
  the sampling window and system scheduling.

**Settings panel** (toggle via header ⚙ button, 4 tabs)
- **Camera** shows pixel format, the gain field and the gain range in the first row.
  The exposure range appears next to the exposure control in the main view.
  Click the icon in the gain field to open its slider. On MVS and GenTL, the **Gain** slider
  defaults to steps of 0.1 and keeps the exact camera limits at both ends. The field accepts
  two decimal places, and the arrow keys adjust the value by 0.01.
  The field, range and slider show the camera's gain unit when available.
  MVS reads the unit once from the camera's GenICam XML on each connection and caches it
  until disconnect. The gain value and limits still update on each configuration readback.
  PVCAM **Gain Index** uses integer steps. **Readout** lists the port, speed, gain and bit depth.
  The readout menu shows numeric indices when labels are unavailable. It skips modes
  without valid port, speed and gain indices.
  - **Binning** in the second row offers equal horizontal and vertical hardware factors.
    MVS and GenTL list factors writable on both axes. PVCAM uses the driver's
    list or offers 1×1, 2×2 and 4×4 for arbitrary binning. The menu is disabled
    in Demo, on generic USB cameras, during decimation or when no alternative is available.
  - Changing the factor immediately resets the crop to the new full frame and clears
    the background and alignment reference. The app pauses live acquisition and
    resumes after readback. Standby cameras remain idle. If the write fails,
    the app tries to restore the previous binning and ROI and shows the actual readback.
  - Enter the ROI center (CX/CY), width and height in output pixels in the same
    row and click **Set ROI**. The app checks the sensor bounds. MVS rounds each
    offset and dimension down to a valid step from its own minimum. Click **Full**
    to restore the full frame at the current factor. On the MV-CS200-10UM this is
    2736×1824 at 2×2 and 1368×912 at 4×4. If the readback differs from the aligned
    target, the app reports a failure and shows the actual offsets and dimensions.
    On MVS, CX/CY use camera coordinates. With **Reverse X/Y**, the background,
    reference and **EDGE** indicators use positions in the flipped full frame.
    Acquisition stays stopped if the app cannot verify the full extent of a
    reversed axis. On PVCAM, ROI offsets and dimensions use output pixels
    after binning. The app supports one rectangular ROI.
- **Display** controls the colormap and preview size. By default, the preview follows the window.
  Change **Max px** and leave the field to set a preview width limit. Leaving the value
  unchanged keeps automatic sizing. Reload the page to restore automatic sizing after
  a change. This setting leaves the camera ROI, measurements and histogram unchanged.
  **Show ellipse**, **Show axes** and **Show centroid** independently control the outline,
  crossed axes and center ring for both the live beam and the **Set Ref** reference.
  All three default to on. **Show axes** draws the major and minor axes for D4σ and 1/e²
  or the horizontal and vertical spans for FWHM. Hiding these marks leaves the cursor,
  manual target crosshair and delta text visible.
  **Show integration window** appears only in **Adaptive** mode and defaults to off.
  A dashed blue box on the live image marks the last area integrated on the current frame,
  even with averaging enabled. If the window fails to converge, the box shows the last
  attempt. No box appears if integration never started. All four switches control the
  live image and the Quick Save PNG without changing measurements. The app saves changes
  to these switches automatically in `runtime/display.json` and restores them on startup.
  All cameras and Demo share these settings. **Full ROI** hides the integration window
  switch and keeps your choice for the next time you use **Adaptive**.
- **Analysis** includes Adaptive and Full ROI modes, metric selection, pixel size, delta font and averaging controls. **Analysis px** is editable only in Full ROI. Cropping or resetting the ROI preserves that camera's limit. Narrower frames use their native width.
- **Quick Save** selects readouts and plots for the PNG, with independent options for raw data and metadata.

**Display and analysis preferences** survive restarts. The app saves them automatically
in `runtime/display.json`. Numeric inputs commit when they lose focus.

- All cameras and Demo share **Colormap**, **Overlay**, **Delta font**, the Results width metric
  and the D4σ, FWHM and Gauss switches under **Compute**. Live Gauss and Quick Save fitting are independent.
- Each camera remembers the Results unit, integration mode, **Analysis px**, **Average** and **Frames**.
  Matching requires the same backend and a verified serial number or MAC address. Generic USB video
  and unidentified cameras keep these choices for the current connection only. Demo has its own
  choices. Analysis options set with no camera connected become defaults for new cameras.
- Unknown or unequal pixel spacing keeps readings in px. Each launch starts with empty averaging
  history and fresh defaults for **Thr**, background and reference. Changing these preferences
  does not write to camera hardware.

The active metric, threshold and analysis settings persist across refreshes
and takeovers, including **1/e²**. At least one
width metric must stay enabled. If you disable the active one, Results uses
the first enabled option in the order D4σ, FWHM, 1/e².

**Gain Index** on PVCAM starts at 1. Slider icons are hidden when there is no
adjustable range. If an exposure or gain limit is unavailable, the input
range still includes the current value.
Leaving a field unchanged never writes a setting or pauses acquisition.
PVCAM rechecks the time unit after readout changes and displays **Exp (us)**
in microseconds. If a previously available time unit disappears or successive
reads disagree on the host bit depth or gain index, the app reports a
readback failure and keeps acquisition stopped. Reconnect to check the settings again.
If the driver has no exposure set on a new connection, acquisition starts at
the shortest supported positive exposure.
PVCAM sequences accept at most 4,294,967,295 exposure ticks. The camera
may impose a lower limit. If sequence startup fails, the app requests an
abort. If it cannot confirm the stop, it retains the handle. Retry **Stop**.
PVCAM continuous acquisition uses batches of 1 to 1000 frames sized for a 256 MiB
pixel budget. For example, 2048×2048 16-bit images use 32 frames per batch.
The next batch starts as soon as the last frame has been read.
During continuous acquisition, PVCAM polls for up to 250 ms at a time to
check for a stop request. Each frame still has the full exposure time plus
two seconds for readout.

Empty exposure, gain, threshold, resolution, averaging-window and font fields
revert to their current values. An incomplete ROI is rejected before any camera
write.

## Usage guide

### One-click Quick Save

Click **Quick Save** in the toolbar while a frame is visible. Acquisition
continues while the app writes `runtime/captures/Beam_date_time_microseconds.png`
on the computer running the profiler. A notification shows the filename.
The 1920×1080 PNG reproduces the current zoom, colormap, units and readouts
in a layout without browser controls. If the displayed frame has expired or
the source changed, the app asks you to retry to avoid saving a different frame.

The PNG uses the ellipse, axes, centroid and integration window settings from the
frame on screen when you click. Hiding the ellipse in **Display** still lets you
save D4σ readouts. Turning off **Quick Save → Alignment** omits the reference beam,
manual target and alignment deltas from the PNG. **Quick Save** controls the
readouts, plots and companion files independently.

**Settings → Quick Save** remembers your choices in `runtime/quick_save.json`.
By default the PNG includes centroid, D4σ, angle, ellipticity, FWHM, peak,
relative power, Gaussian 1/e² diameters, fit angle, R², fit center, amplitude,
offset, alignment if set, profiles and histogram. When averaging is on,
readouts follow the displayed average. The image, plots and fit parameters
marked `single` use the current frame. If live Gaussian
fitting is off, the app fits just the saved frame without changing live
settings or the averaging window. Unavailable fits show `N/A`. Clear all PNG
options to keep only the image, header and footer.

Both companion files are off by default. Enable either or both to save
the same frame under the same base name.

- **Raw data (.npy)** saves the entire camera ROI as a 2D grayscale array
  before background subtraction, thresholding, resizing or colormapping.
  Read with `numpy.load(path, allow_pickle=False)` and index as `[y, x]`.
  Color inputs are saved after grayscale conversion.
- **Metadata (.json)** records the save time, frame ID, camera and analysis
  settings, integration status, single-frame measurements, averages when
  available and display units. Positions and widths use px, angles use radians,
  and Gaussian `gauss_wx/wy` are radii. Check `accepted` and `gaussian_valid` before
  use. The PNG settings control the visible readouts. JSON includes all
  parameters computed for that frame.

### Daily beam profiling workflow

1. Select a camera in **Available** and click **Connect** to start streaming. For an existing standby session, select the camera in **Connected** and click **Start**.
2. Click **Auto Exp** — exposure targets 90% of ADC full scale and succeeds within 85–95%. A blocked/absent beam restores the previous exposure; an unreachable target or camera error is shown as a warning/error rather than success
3. Block the laser, click **Bg** in Background to capture a background frame at the same exposure, then unblock. Background subtraction is now active
4. If the window is unstable or D4σ is noisy, check background and exposure first. Adjust **Thr** in small steps and check how much the width changes. Excessive Thr can underestimate width. Check the current threshold after switching cameras or bit depth.
5. A known pitch defaults to µm when both output spacings match. Use the dropdown next to Results to select available units. An unknown pitch keeps measurements in px.
6. Read beam widths from the Results panel. Switch the **metric dropdown** (D4σ / FWHM / 1/e²) to compare different width measures. Enable Gaussian fit in Settings → Analysis to see 1/e² and R²
7. For a steadier readout, enable **Average** in Settings → Analysis, choose the frame window, and watch `AVG n/N` fill. Use **Reset** before starting a new comparison.

### Beam alignment with the reference overlay

Live and reference marks follow the metric selected in **Results**. By default, D4σ and 1/e²
each show their own ellipse. A missing Gaussian fit leaves only the centroid
for that mark. FWHM shows horizontal and vertical spans centered on the centroid,
matching the width markers on the profiles. A manual target keeps its full crosshair.

The **Alignment** section records a reference beam for alignment and focus:

- **Set Ref** records the centroid, widths, angle, and peak shown in **Results** when you click. With rolling averaging enabled, it records the displayed averages. After switching cameras or changing analysis settings, wait for the new readings to appear. If the displayed frame has expired, the previous reference stays in place and the page asks you to try again.
- **Alignment by position:** Switch to the second beam — the Delta (Δ) line shows real-time displacement (Δx, Δy) and size difference (ΔMaj, ΔMin, Δθ). Adjust until all deltas approach zero.
- **Focus finding:** Set Ref on a well-focused beam, then adjust focus — watch ΔMaj/ΔMin to minimize beam size.
- Enter **Target X/Y** to place a fixed crosshair. When you leave a field, alignment uses the nonnegative integer pixel coordinates shown in the inputs. The reference shows only the target position. Widths, angle, and peak stay blank.
- **Overlay mode:** Use the Alignment overlay dropdown to choose the large image text: ΔXY, ΔSize, or Δθ. Manual targets only define position, so ΔSize and Δθ show N/A.
- Click **Clear** to remove the reference. **Settings → Analysis → Delta font** sets the maximum overlay text size. Long labels shrink to fit the image.

### Physical unit measurement

- The unit dropdown (px / µm / mm) converts all spatial results in real-time
- Enter the native pitch in **Settings** → **Analysis** → **Native pixel size (µm)**. The app applies the binning and decimation factors automatically.
- Check the source in the field. Manual values take priority, followed by GenICam or PVCAM readings and then the model table. If the source is **Unknown**, verify the native pitch before entering it.

### Saving a preview from Python

With a connected camera, `camera.save_image("runtime/spot.png")` saves the latest
frame as an 8-bit grayscale preview. The destination directory must exist.
Unicode paths are supported. The extension selects the encoder. Peaks above
255 are scaled to 255. Negative and nonfinite values appear black. Use
`camera.get_latest_frame()` for the acquired grayscale array. With no frame, no file is
written. Encoding or writing failures raise an exception and preserve the
previous file.

`camera.get_latest_frame()` can return the same frame repeatedly. With
`timeout` in seconds, timed reads return each frame at most once and return
`None` if no new frame arrives. Independent readers can keep their own
`snapshot.token` and call `camera.get_frame_snapshot(after_token=token, timeout=1)`.
Reopening a camera discards pixels from the previous handle. If you enabled
exposure checks with `expect_frame_format`, `auto_exposure()` uses the final
exposure readback when resuming acquisition and stays stopped if verification fails.
A camera already in standby stays in standby with the updated check for its next start.

`camera.get_status().summary()` includes MVS gain even at zero, the gain index
on PVCAM and temperatures at or below freezing. MVS shows the unit from
`gain_unit` when available. The Python status field
`temperature_c` is `None` for an unavailable reading and `0.0` for a measured 0 °C.

When controlling a camera directly from Python, stop continuous acquisition
before starting an independent single-frame grab. MVS reports failed trigger
settings and software trigger commands as exceptions. On PVCAM, pass the name
or value of a supported trigger mode to `set_trigger_mode(True, source)`.

## Project structure

```
beam_profiler/               # Core library
├── _camera_base.py          # Shared base class, dataclasses, factory
├── _file_output.py          # Stage local writes before replacing existing files
├── camera.py                # Import facade + backward-compat re-exports
├── camera_hikvision.py      # Hikvision MVS backend
├── camera_photometrics.py   # Teledyne PVCAM backend
├── camera_gentl.py          # GenTL backend and camera controls
├── _gentl_discovery.py      # Automatic discovery and producer selection
├── _gentl_producer.py       # GenTL interfaces and isolated enumeration
├── _gentl_transport.py      # Image streaming and pixel decoding
├── camera_usb.py            # USB video cameras and _directshow.py
├── quick_save.py            # Snapshot options and same-frame file output
├── capture_rendering.py     # PNG image, readouts and diagnostic plots
├── beam_analysis.py         # Centroid, Gaussian fit, D4σ, FWHM
├── integration.py           # Native spot detection, moments and adaptive integration
├── analysis_service.py      # Shared analysis jobs and versioned publications
├── application.py           # Process lifecycle and health monitor
├── status_console.py        # Read-only status, Windows terminal and shortcuts
├── runtime_log.py           # Asynchronous rotating logs and recent events
├── application_state.py     # Per-camera state, readbacks and image snapshots
├── display_preferences.py   # Display choices and per-source analysis settings
├── single_instance.py       # Prevent simultaneous launches
├── preferences.py           # Startup selection and manual pixel pitches
├── camera_session.py        # Connections, source switching and release
├── camera_recovery.py       # Health policy and identity-checked retries
├── camera_controls.py       # Hardware commands and temporary stream pauses
├── camera_operations.py     # Driver calls, configuration and readback
├── control.py               # Exclusive page control
├── measurements.py          # Active source and versioned analysis results
├── presentation.py          # Units, measurements, reference deltas and warnings
├── image_rendering.py       # Raw crops, color mapping, encoding and SVG overlays
├── beam_image.js            # Live image preview, zoom, pan and overview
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
