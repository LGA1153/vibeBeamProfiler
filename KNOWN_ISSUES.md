# Known Issues

This file preserves confirmed implementation gaps across agent sessions. It is
not an autonomous backlog: do not implement, prioritize, or combine an item with
another task unless the user explicitly selects it.

When an item is fixed and verified, mark it `Resolved` with the validating test
or remove it as part of the same requested change.

## CALC-001 — D4sigma major/minor order is reversed

- **Status:** Resolved
- **Type:** Calculation semantics
- **Previous behavior:** `d4sigma_width` applied `np.linalg.eigvalsh`, then assigned
  the smaller eigenvalue to `wx` and the larger eigenvalue to `wy`, while the
  public result contract and UI call `wx` the major axis.
- **Impact:** The displayed D4sigma Major/Minor names are swapped for an
  elliptical beam. The reported angle is not paired consistently with the named
  width.
- **Evidence:** A synthetic axis-aligned Gaussian with `sigma_x=10` and
  `sigma_y=3` returns approximately `(12, 40, 0)` instead of major-first
  `(40, 12, 0)`.
- **Related locations:** `beam_profiler/beam_analysis.py::d4sigma_width`,
  `live_profiler_web.py::update_loop`.
- **Target semantics:** Return and display `4*sqrt(lambda_major)` before
  `4*sqrt(lambda_minor)`, with the angle belonging to the major eigenvector.
- **Resolution:** The eigenvalues are now returned major-first while the angle
  remains paired with the major-axis direction.
- **Validation:** `tests.test_beam_analysis.TestD4SigmaSemantics` covers
  axis-aligned and rotated elliptical Gaussian frames.

## CALC-002 — Radian values are labelled as degrees

- **Status:** Resolved
- **Type:** Calculation display
- **Previous behavior:** `BeamResult` stores Gaussian and D4sigma angles in
  radians. Overlay geometry and delta-angle text convert them to degrees, but the
  Results and reference-width labels append a degree symbol directly.
- **Impact:** Absolute angles in several UI fields are numerically wrong by a
  factor of 180/pi and may use inconsistent equivalent ellipse angles.
- **Evidence:** Search `live_profiler_web.py` for direct formatting of
  `gauss_theta`, `d4sigma_theta`, and `theta_val` with `°`.
- **Related locations:** `live_profiler_web.py::update_loop`,
  `live_profiler_web.py::make_svg_overlay`.
- **Target semantics:** Convert radians to degrees and normalize the image-space
  clockwise major-axis angle to `[0, 180)`.
- **Resolution:** All absolute UI angles now use one normalized conversion, D4σ
  mode uses the D4σ angle, and angle deltas use the minimum modulo-180 distance.
- **Validation:**
  `tests.test_beam_analysis.TestAngleAndGaussianDisplaySemantics` covers angle
  normalization, boundary wrapping, and normalized SVG rotation.

## CALC-003 — Peak and Power depend on analysis processing

- **Status:** Resolved
- **Type:** Scalar semantics
- **Previous behavior:** `analyze_frame` computed both scalars from the prepared,
  thresholded analysis image. The live worker may first downsample that image and
  does not compensate its sum for the reduced pixel count. The UI label is
  `Power`, without `(a.u.)`.
- **Impact:** Power changes with threshold and Analysis resolution. Peak can miss
  a full-resolution hot or saturated pixel. Neither value follows the agreed
  display contract.
- **Evidence:** `_analysis_worker` resizes before `analyze_frame`; `analyze_frame`
  assigns `peak=np.max(img)` and `power=np.sum(img)` after `_prepare`.
- **Related locations:** `live_profiler_web.py::_analysis_worker`,
  `beam_profiler/beam_analysis.py::_prepare`,
  `beam_profiler/beam_analysis.py::analyze_frame`.
- **Target semantics:** Peak is the full-resolution raw ADC maximum. Power (a.u.)
  is the pre-threshold, background-subtracted analysis-image sum multiplied by
  the full/analysis pixel-count ratio; it remains uncalibrated and unnormalized
  for exposure or gain.
- **Resolution:** The live worker now supplies the full-resolution raw frame;
  Peak uses its maximum and Power uses the pre-threshold analysis sum with the
  exact pixel-count ratio. The UI label is `Power (a.u.)`.
- **Validation:** `tests.test_beam_analysis.TestScalarSemantics` covers the
  full-resolution peak, background subtraction, threshold independence, and
  pixel-area compensation.

## CALC-004 — Gaussian UI width is a radius, not the target diameter

- **Status:** Resolved
- **Type:** Width semantics
- **Previous behavior:** Gaussian conversion returned `2*sigma`, the 1/e^2 radius
  (half-width), while the UI presents a generic Major/Minor width.
- **Impact:** Users can interpret the value as a full beam diameter and obtain a
  factor-of-two error.
- **Evidence:** `_abc_to_widths_theta` returns `2*sigma`; README currently calls
  the value a half-width.
- **Related locations:** `beam_profiler/beam_analysis.py::_abc_to_widths_theta`,
  `BeamResult.gauss_wx/gauss_wy`, Results and Alignment labels.
- **Target semantics:** Keep the internal radius if useful, but display an
  explicitly labelled full 1/e^2 diameter in the user interface.
- **Resolution:** Internal Gaussian values remain 1/e^2 radii. Results,
  references, and deltas now show explicitly labelled doubled diameters, while
  the SVG overlay uses the radius directly.
- **Validation:**
  `tests.test_beam_analysis.TestAngleAndGaussianDisplaySemantics` covers the
  retained internal radius and Gaussian/D4σ overlay dimensions.

## DATA-001 — Profile source changes with analysis downsampling

- **Status:** Resolved
- **Type:** Data-flow consistency
- **Observed behavior:** `analyze_frame` creates profiles from the processed
  image. `_analysis_worker` replaces them with raw full-resolution slices only
  when the camera frame was downsampled for analysis.
- **Impact:** Changing Analysis resolution can change whether background and
  threshold are visible in the X/Y profiles, even for the same acquisition.
- **Evidence:** Compare `analyze_frame` profile assignment with the
  `if small is not frame` branch in `_analysis_worker`.
- **Related locations:** `beam_profiler/beam_analysis.py::analyze_frame`,
  `live_profiler_web.py::_analysis_worker`, `_update_profiles`.
- **Target semantics:** Main image, histogram, and X/Y profiles consistently use
  the raw acquisition frame; processed data is reserved for measurement results.
- **Resolution (2026-10-05):** The application analysis service always derives X/Y slices from the same raw full-resolution frame through its live centroid, including demo and averaging.
- **Validation:** `TestAnalysisGeometry.test_profiles_are_always_raw_at_live_centroid`; Edge/Firefox demo profiles at 1080p and 4K.


## CAL-001 — Unknown cameras retain a guessed pixel pitch

- **Status:** Resolved
- **Type:** Spatial calibration
- **Observed behavior:** Unknown models default to px display but retain
  `pixel_size_um=2.4`. Selecting a physical unit without entering a verified
  pitch therefore uses the guessed value.
- **Impact:** An unknown camera can produce plausible but incorrect micrometre or
  millimetre results.
- **Evidence:** State initialization and unknown-model reconnect logic assign
  `pixel_size_um=2.4` while setting `display_unit='px'`.
- **Related locations:** `live_profiler_web.py::build_app`, `PIXEL_SIZE_UM`, unit
  conversion callbacks.
- **Target semantics:** Unknown pitches have no physical value. Keep output in px
  until the user supplies a verified pitch.
- **Resolution (2026-10-05):** Unknown pitch is None; physical unit selection and conversion require a verified finite positive value. Manual values are cached by stable camera identity.
- **Validation:** `TestCalibrationAndColor` covers unknown pitch, invalid input, and per-device calibration isolation; unknown-pitch demo remained in px in both browsers.


## WARN-001 — Color/Bayer conversion has no physics warning

- **Status:** Resolved
- **Type:** Measurement warning
- **Observed behavior:** Non-monochrome MVS frames may be converted to Mono8 and
  analyzed without identifying the Bayer pattern or warning about channel
  response.
- **Impact:** A monochromatic laser can produce sampling texture or width bias
  because color-filter pixels have different spectral responses.
- **Evidence:** The Hikvision fallback converts non-mono formats to
  `PixelType_Gvsp_Mono8`; no matching UI warning exists.
- **Related locations:** `beam_profiler/camera_hikvision.py::_convert_frame_to_numpy`,
  `beam_profiler/utils.py::BAYER_PATTERNS`.
- **Target semantics:** Keep best-effort conversion, but warn that quantitative
  results from color/Bayer cameras are unvalidated.
- **Resolution (2026-10-05):** Hikvision carries color-to-mono conversion metadata into the atomic frame; the status row displays COLOR: mono with a sampling/spectral-response warning.
- **Validation:** `TestCalibrationAndColor.test_only_converted_color_frames_warn`. Real hardware was monochrome; no color/Bayer optical validation claimed.


## WARN-002 — Acquisition changes do not warn about stale background

- **Status:** Resolved
- **Type:** Measurement warning
- **Observed behavior:** Exposure and gain changes retain the dark frame. Recovery
  clears it for incompatible geometry/format, but ordinary setting changes do
  not warn that the saved background was captured under different conditions.
- **Impact:** Offset and dark-current subtraction can be wrong while the UI still
  reports background subtraction as active.
- **Evidence:** Exposure/gain callbacks update the camera directly without
  checking or annotating `state['dark_frame']`.
- **Related locations:** `live_profiler_web.py` exposure/gain, pixel-format, and
  readout callbacks plus background state handling.
- **Target semantics:** Retain the background, as requested, but show a visible
  warning until it is recaptured or cleared.
- **Resolution:** Exposure, gain, readout, pixel-format, and camera-config
  changes retain the dark frame, mark it as `Bg: ON (stale)`, and issue one
  warning. Recapturing or clearing the background removes the stale state;
  per-camera reconnect snapshots preserve it.
- **Validation:** `tests.test_camera_recovery.TestGuiReconnect` covers
  automatic-exposure invalidation and reconnect preservation.

## WARN-003 — Saturation and beam clipping are not detected

- **Status:** Resolved
- **Type:** Measurement warning
- **Previous behavior:** The application reports widths and centroid without
  warning when pixels saturate or significant beam intensity reaches an ROI or
  sensor boundary.
- **Impact:** Peak, centroid, FWHM, Gaussian, and especially second-moment widths
  can look valid while being biased by saturation or truncation.
- **Evidence:** No saturation or edge-energy check exists in the analysis result
  or UI update path.
- **Related locations:** `beam_profiler/beam_analysis.py::analyze_frame`,
  `live_profiler_web.py::update_loop`.
- **Target semantics:** Continue displaying values but add a clear reliability
  warning for saturation or likely edge clipping.
- **Resolution:** `SAT` now counts full-scale pixels in the full-resolution raw
  frame, while `EDGE` independently identifies analysis-image edges reaching
  at least 5% of the processed peak. The live FPS/status row shows both states
  without suppressing results or averaging the warning state.
- **Validation:** `tests.test_beam_analysis.TestMeasurementWarnings` covers ADC
  full scales, background/threshold processing, no-signal behavior, edge
  direction and UI content. `tests.test_measurement_statistics` verifies that
  averaged presentation retains the latest frame warnings.

## STATE-001 — Config load does not resynchronize application state

- **Status:** Resolved
- **Type:** Camera/UI state
- **Observed behavior:** Loading an SDK feature file can change exposure, gain,
  ROI, pixel format, trigger, or readout state. Acquisition is restarted, but the
  corresponding UI fields, cached camera profile, background compatibility, and
  alignment-reference compatibility are not refreshed as one transaction.
- **Impact:** The camera can operate with settings different from those displayed
  by the web UI, and image-dependent state may be interpreted under stale
  geometry or photometric assumptions.
- **Evidence:** The Load callback calls `_load_camera_config` and reports success
  without rebuilding the state performed by `_apply_connected_camera`.
- **Related locations:** `live_profiler_web.py::_load_camera_config`, nested
  `_load_config`, `_apply_connected_camera`, and background/reference state.
- **Target semantics:** After a successful load, query the complete camera state,
  update controls and cached profile atomically, then retain or clear/warn about
  background and reference state using the same compatibility policy as
  reconnect.
- **Resolution (2026-10-05):** Camera operations serialize through the session controller; success and partial failure both trigger full hardware readback and page synchronization before analysis resumes.
- **Validation:** `TestSessionOperations` tests actual GUI load callbacks with successful and rejected loads plus partial ROI/exposure changes. MV-CS200-10UM temporary same-device config round-trip matched saved settings.


## THREAD-001 — Conditional import can terminate the analysis worker

- **Status:** Resolved
- **Type:** Analysis startup and recovery
- **Observed behavior:** `build_app` imports `max_value_for_bit_depth` inside
  `if mgr and not state.get('_initialized')`, shadowing the module-level import
  throughout that function. If this branch is skipped, `_analysis_worker`
  accesses an unbound closure variable when it receives a frame.
- **Impact:** Starting without a camera and connecting later cannot produce
  analysis results through that worker. A page refresh after initialization
  creates another affected worker. The exception terminates the worker without
  an analysis-health indication or restart.
- **Evidence:** In-memory reproduction on 2026-10-05 built a disconnected page,
  captured its worker target, supplied a fake camera with an 8x8 float32 frame
  and frame number 1, and invoked the target. It raised `NameError` at the
  `raw_adc_max_value` calculation before calling `analyze_frame`.
  An independent reproduction on the same date confirmed this exception with
  both `_initialized=False` and `_initialized=True` shared state.
- **Related locations:** `live_profiler_web.py::build_app`, nested
  `_analysis_worker`, conditional `max_value_for_bit_depth` import.
- **Target behavior:** Use the unconditional module-level import. Analysis
  failures must be visible and must not silently leave a connected camera with
  a permanently stopped analysis worker.
- **Verification needed:** Exercise disconnected startup followed by an actual
  analyzed fake frame, and rebuild the page with `_initialized=True`.
- **Resolution (2026-10-05):** Analysis and its imports moved out of the build_app closure into AnalysisService; later connection cannot encounter the former unbound closure variable.
- **Validation:** `TestAnalysisLifecycle.test_disconnected_application_then_connected_frame` and repeated real build_app integration process a fake camera frame.


## THREAD-002 — Every page build creates another analysis worker

- **Status:** Resolved
- **Type:** Worker ownership and lifecycle
- **Observed behavior:** Every `build_app` invocation unconditionally starts a
  daemon analysis thread. The thread handle remains local, while its stop flag,
  camera, results, and counters belong to shared application state. There is no
  page-disposal cleanup or application-level single-worker guard.
- **Impact:** Page rebuilds and additional tabs create workers against the same
  state. Workers that remain alive can duplicate analysis and compete to publish
  results and update counters. THREAD-001 currently causes some of these workers
  to exit on their first frame; fixing that exception alone does not fix ownership.
- **Evidence:** In-memory reproduction on 2026-10-05 intercepted
  `threading.Thread.start`, called `build_app` twice with the same disconnected
  shared state, and observed two `_analysis_worker` targets. Browser refresh and
  resource growth were not measured.
  A separate reproduction on the same date actually started the threads and
  built three pages with shared demo state: live analysis-worker counts were
  1, 2, and 3. All were stopped after the check. This demonstrates lifecycle
  accumulation, not sustained duplicate processing of real-camera frames;
  THREAD-001 limits that inference for the current implementation.
- **Related locations:** `live_profiler_web.py::build_app`, nested
  `_analysis_worker`, `main::index`, `main::cleanup_camera`.
- **Target behavior:** One application-owned analysis worker serves all pages;
  page creation and disposal do not create additional analysis workers. Shutdown
  explicitly stops and joins the owned worker.
- **Verification needed:** Repeated page builds and multiple clients retain one
  worker and do not multiply analysis or frame counters; shutdown joins it.
- **Resolution (2026-10-05):** One application session owns one idempotently started analysis worker, shared demo acquisition, and one recovery timer. Pages own display geometry/cursor/FPS; page creation does not reset averages.
- **Validation:** `TestAnalysisLifecycle.test_repeated_page_builds_reuse_worker_and_can_analyze`, `TestSessionOperations.test_connected_page_refresh_preserves_published_average`; Edge two-tab/refresh acceptance.


## STATE-002 — In-flight analysis can republish obsolete results

- **Status:** Resolved
- **Type:** Analysis publication consistency
- **Observed behavior:** `_analysis_worker` retains a manager and frame while
  analysis runs, then writes `_latest_result` and `_latest_frame` without checking
  whether the manager or measurement configuration has changed. The averaging
  generation check does not guard these result assignments.
- **Impact:** Disconnect, reconnect, camera switching, or settings changes can be
  followed by publication of a result computed under obsolete conditions.
- **Evidence:** In-memory reproduction on 2026-10-05 bound the shadowed import
  solely to isolate this issue from THREAD-001. A patched `analyze_frame` cleared
  `state['mgr']` and `_latest_result` and stopped the loop before returning its
  result. The worker nevertheless republished that result. Hardware switching
  and settings-change interleavings were not exercised.
- **Related locations:** `live_profiler_web.py::build_app::_analysis_worker`,
  nested `_record_average_result`, `reconnect`, and `_auto_recover`.
- **Target behavior:** Capture camera/acquisition identity and measurement
  generation with each task; discard obsolete work before publishing. Publish
  the frame, result, and associated statistics as one consistent snapshot.
- **Verification needed:** Pause analysis, disconnect or replace the manager or
  change measurement settings, then release analysis and verify that its old
  result cannot replace current state.
- **Resolution (2026-10-05):** Jobs and published result/average pairs carry configuration tokens. State changes invalidate publication; stale work cannot enter the average. UI suppresses obsolete measurements/deltas and marks retained imagery/plots stale.
- **Validation:** `TestAnalysisLifecycle.test_old_work_cannot_publish_after_state_change` gates analysis across disconnect, replacement, threshold change and statistics reset.


## DATA-002 — Separate frame and metadata reads can identify different frames

- **Status:** Resolved
- **Type:** Acquisition snapshot consistency and avoidable copying
- **Observed behavior:** `_analysis_worker` calls `get_latest_frame` and
  `get_latest_frame_info` separately. Each getter locks independently, allowing a
  new publication between them. It also copies the full image before checking
  whether the frame number has already been analyzed.
- **Impact:** Pixels from one frame can be associated with another frame number,
  undermining new-frame detection and statistics deduplication. Polling without
  a new frame still copies the full image, adding avoidable memory traffic.
- **Evidence:** In-memory reproduction on 2026-10-05 published frame 1 through
  `BaseCamera._publish_frame`, read its pixels, published frame 2, then read the
  metadata. The returned pixels belonged to frame 1 and the metadata to frame 2.
  Copy-before-deduplication is confirmed by inspection; performance impact has
  not been benchmarked.
- **Related locations:** `beam_profiler/_camera_base.py::BaseCamera` frame
  getters and `_publish_frame`, `beam_profiler/camera_hikvision.py` frame getters,
  `live_profiler_web.py::build_app::_analysis_worker`.
- **Target behavior:** Retrieve pixels, metadata, and acquisition sequence as one
  atomic snapshot. Avoid copying pixels when no new snapshot is available.
- **Verification needed:** Force publication during a read and verify snapshot
  consistency; repeated polls of an unchanged sequence must not copy its image.
- **Resolution (2026-10-05):** FrameSnapshot binds pixels, metadata, acquisition generation and publication sequence under one camera lock. Unchanged reads skip copying independently of SDK frame-number resets.
- **Validation:** `TestFrameSnapshots`; real MV-CS200-10UM full/ROI/thin frames had matching metadata shapes and distinct tokens across restart.


## STATE-003 — Background capture can commit after its context has changed

- **Status:** Resolved
- **Type:** Camera operation and background-state coordination
- **Observed behavior:** `capture_bg` launches a separate thread without the
  shared camera operation lock. It retains the original manager, then installs
  the captured background and clears stale reasons without validating current
  camera identity, acquisition settings, or a later clear-background action.
  It also updates page controls directly from that thread.
- **Impact:** A late capture can replace background state after a camera switch,
  settings change, or explicit clear, and can incorrectly mark that background
  as current.
- **Evidence:** Static inspection on 2026-10-05. The worker sleeps, calls
  `mgr.capture_dark_frame`, and unconditionally commits a non-None result. These
  interleavings have not yet been reproduced with fault injection or hardware.
- **Related locations:** `live_profiler_web.py::build_app::capture_bg`, nested
  `clear_bg`, `_clear_background_stale`, and `_camera_operation_lock` handling.
- **Target behavior:** Coordinate capture with camera operations, validate its
  identity/settings and cancellation generation before committing, and dispatch
  UI updates through the page event loop. An explicit clear invalidates pending
  captures.
- **Verification needed:** Delay a fake capture across settings changes, camera
  replacement, background clearing, and page disposal; obsolete results must not
  overwrite current state or update a disposed page.
- **Resolution (2026-10-05):** Background capture owns the camera operation lock, requires distinct new frames, and validates settings/identity/cancellation before committing. Clear invalidates pending work; completion survives page disposal without updating deleted controls.
- **Validation:** `TestBackgroundGeometry` and `TestSessionOperations` cover timeout, unique averaging, delayed clear/switch/settings, native-call cancellation and page disposal; real 10-frame background capture passed.


## THREAD-003 — Stop paths discard thread handles without confirming exit

- **Status:** Resolved
- **Type:** Acquisition shutdown and recovery
- **Observed behavior:** Hikvision joins with a timeout, injects `SystemExit`
  through `PyThreadState_SetAsyncExc` if the thread remains alive, joins again,
  then clears the handle without a final liveness check. Photometrics also clears
  its thread handle after a timed join without requiring confirmed termination.
- **Impact:** If an SDK call remains blocked, close or restart can overlap with a
  surviving acquisition thread. Asynchronous exception injection does not
  establish that the SDK call or thread has finished.
- **Evidence:** Static inspection on 2026-10-05 confirms both paths. A blocked
  SDK call and resulting overlap have not been reproduced; no real-camera or
  Photometrics hardware validation was performed for this finding.
- **Related locations:** `beam_profiler/camera_hikvision.py::stop_streaming`,
  `_force_stop_thread`, `close`; `beam_profiler/camera_photometrics.py::stop_streaming`.
- **Target behavior:** Distinguish requested stop from confirmed termination.
  Retain ownership and report failure when a worker cannot stop; prevent unsafe
  close/reopen overlap and use supported SDK cancellation where available.
- **Verification needed:** Fake blocked acquisition and stop timeouts must leave
  a tracked failure state and prevent a second acquisition worker. Validate
  backend-specific cancellation separately on available authorized hardware.
- **Resolution (2026-10-05):** Both backends retain unconfirmed acquisition workers and reject restart/close; forced SystemExit injection was removed. The session retains failed-stop managers. Shutdown awaits native operations, joins analysis/acquisition, and avoids SDK finalization on unconfirmed stop.
- **Validation:** `TestConfirmedStop` tests both fake backends; `test_stop_failure_retains_manager_until_confirmed_close` and cancellation tests verify session ownership. Real Hikvision repeated start/stop passed; Photometrics is fake-backend-only.


## STATE-004 — Moving an equal-sized ROI retains background from the old position

- **Status:** Resolved
- **Type:** Background geometry compatibility
- **Observed behavior:** Ordinary ROI changes update the current ROI without
  recording or checking the sensor coordinates where the dark frame was
  captured. `_analysis_worker` checks background geometry only when array
  shapes differ. An equal-sized ROI at a different sensor position therefore
  continues to use the old ROI's background without a compatibility warning.
- **Impact:** Background subtraction uses unrelated sensor pixels, potentially
  biasing Power, centroid, and widths. This is separate from STATE-003: it does
  not require a pending background capture or a concurrent operation.
- **Evidence:** Static inspection and an isolated-worker synthetic reproduction
  on 2026-10-05. A 16x16 background of 10 ADC counts from an old ROI was supplied
  with a new ROI at `(32, 32)` and a 16x16 frame of 30 counts. The worker retained
  the old background and returned Power = 5120 a.u.; a matching background of
  30 counts would yield zero. Real-camera background variation and the complete
  browser ROI-change sequence were not exercised.
- **Related locations:** `live_profiler_web.py::build_app::capture_bg`, nested
  `apply_roi`, `reset_roi`, and `_analysis_worker` background matching.
- **Target behavior:** Associate backgrounds with their capture ROI in sensor
  coordinates. Use a background only for matching pixels; crop a compatible
  full-sensor background when possible, otherwise invalidate incompatible
  subtraction and visibly request recapture.
- **Verification needed:** Capture at one ROI and move to another of identical
  size; the old background must not be silently subtracted. Cover full-sensor
  background cropping, ROI-local backgrounds, and return to full sensor.
- **Resolution (2026-10-05):** BackgroundSnapshot records camera identity and sensor ROI. Only a containing capture may be cropped; equal-size moved ROIs cannot subtract the old position. Incompatible captures remain stored with recapture status.
- **Validation:** `TestBackgroundGeometry` covers moved ROI, containment crop, different identity and captured photometric conditions.


## CAMERA-001 — Hikvision ROI writes report success despite SDK rejection

- **Status:** Resolved
- **Type:** Camera parameter write validation
- **Observed behavior:** `HikvisionCamera.set_roi` ignores the Boolean results
  of its offset and size writes, then returns the requested, increment-aligned
  tuple without reading the actual ROI. The UI treats that tuple as the applied
  ROI. Hardware minimum dimensions are not enforced by this method.
- **Impact:** Rejected or partially applied writes leave camera geometry and
  application geometry inconsistent while the operation appears successful.
  Background matching and reference-coordinate transformations can then use
  incorrect geometry.
- **Evidence:** A mock rejecting all six writes still returned
  `(100, 100, 640, 480)`. On 2026-10-05, the Hikvision backend with MVS 4.7.1.4 and
  USB3 `MV-CS200-10UM`, serial `DA6924989`, reproduced the mismatch: from a valid
  640x480 ROI, requesting width 4 (increment 4, hardware minimum 32) returned
  `(0, 0, 4, 480)` while hardware readback remained 640x480. The browser success
  notification was established by code inspection, not a browser test.
- **Related locations:** `beam_profiler/camera_hikvision.py::set_roi`,
  `set_int_param`, and `live_profiler_web.py::build_app::apply_roi`.
- **Target behavior:** Validate supported bounds, check every SDK write, and
  read back actual geometry. Report rejection and synchronize any partially
  changed hardware state instead of presenting the request as applied.
- **Verification needed:** Cover size/offset rejection, minimum dimensions,
  increment alignment, partial writes, and successful hardware readback; verify
  that failed operations do not publish requested geometry as actual geometry.
- **Hardware record:** Local, untracked
  `runtime/hardware_audit_20261005_010238/report.json`, `below_minimum_roi`.
  Original settings were restored and read back equal to the saved snapshot.
  No `MV-CU013-A0UM` camera was opened and no nonvolatile configuration was
  written. Photometrics was not tested for this finding.
- **Resolution (2026-10-05):** Hikvision validates ROI bounds/minima/increments, checks every write and returns actual readback. Failed or partial changes resynchronize actual settings; incompatible references are cleared after partial failure.
- **Validation:** `TestRoiWrites` and partial-operation tests; real width=4 now raises Width must be at least 32 and leaves the previous ROI unchanged.


## CALC-005 — Analysis downsampling shifts reported centroid coordinates

- **Status:** Resolved
- **Type:** Analysis-to-sensor coordinate conversion
- **Observed behavior:** After area downsampling, `_analysis_worker` restores
  centroid and Gaussian-center coordinates by multiplication alone. It omits
  the pixel-center offset. It also uses the width-derived scale for both axes,
  although truncating the resized height can produce a different vertical scale.
- **Impact:** Changing Analysis resolution can move the reported center of a
  stationary beam and produce an artificial displacement from a saved reference.
- **Evidence:** On 2026-10-05, an isolated-worker reproduction used a 2048x2048
  float32 Gaussian with center `(1024, 1024)`, amplitude 200, and sigma 20 px.
  Analysis widths 2048, 512, and 256 returned centers `(1024, 1024)`,
  `(1022.5, 1022.5)`, and `(1020.5, 1020.5)`, respectively. The extracted worker
  used an explicitly supplied helper import to isolate it from THREAD-001.
  No illuminated-beam hardware validation was performed; the real camera's
  nearly black frames are not evidence of optical measurement accuracy.
- **Related locations:** `live_profiler_web.py::build_app::_analysis_worker`,
  image resize and result-coordinate scaling.
- **Target semantics:** Replace multiplication-only center mapping with
  pixel-center-aware mapping, `(coordinate + 0.5) * scale - 0.5`, using each
  axis's actual original/resized dimension ratio. Preserve ROI-local pixel
  coordinates. This dedicated numerical correction requires approval before
  implementation; registering the issue does not authorize calculation changes.
- **Verification needed:** Synthetic centered and off-center beams across
  resolutions, integer and noninteger scale ratios, unequal axis ratios, and
  Gaussian-center output. Check reference deltas within justified resampling
  tolerance, without changing width or no-signal definitions incidentally.
- **Resolution (2026-10-05):** Signal centroids and valid Gaussian centers use pixel-center restoration (coordinate + 0.5) * actual_axis_scale - 0.5 separately for x/y. Existing width scaling, angle definitions and no-signal sentinel remain unchanged.
- **Validation:** `TestAnalysisGeometry` covers centered/off-center Gaussians, 2048/512/256 widths, unequal noninteger axis scales, Gaussian fit centers and no-signal behavior.


## THREAD-004 — Thin ROIs resize to zero height and terminate analysis

- **Status:** Resolved
- **Type:** Analysis geometry validation and worker failure handling
- **Observed behavior:** `_analysis_worker` resizes to
  `(analysis_width, int(height * analysis_width / width))` without guarding
  against zero height. OpenCV raises when the resulting height is zero. No
  worker exception boundary handles the failure, and the health checker only
  monitors camera acquisition, not analysis-worker liveness.
- **Impact:** A supported ROI can continue delivering camera frames while
  analysis stops and the UI retains old measurements without an analysis-fault
  indication.
- **Evidence:** A synthetic 4096x8 frame at analysis width 256 raised an OpenCV
  resize assertion. On 2026-10-05, the Hikvision backend with MVS 4.7.1.4 and USB3
  `MV-CS200-10UM`, serial `DA6924989`, accepted a 5472x4 ROI and delivered three
  distinct frames of that shape. Passing a captured frame through the extracted
  current worker at analysis width 256 reproduced the zero-height resize
  exception. The full browser freeze was not exercised. The exception occurs
  before the conditional-import access described in THREAD-001.
- **Related locations:** `live_profiler_web.py::build_app::_analysis_worker`,
  nested `_check_camera_health` and `update_loop`.
- **Target behavior:** Ensure positive analysis dimensions for every supported
  ROI, using actual resize dimensions for coordinate conversion (CALC-005).
  Surface analysis failures and provide recovery without silently retaining a
  stopped worker behind a healthy acquisition status.
- **Verification needed:** Minimum-height and minimum-width ROIs, resize targets
  that previously rounded to zero, recovery after an analysis exception, and
  continued publication after returning to normal geometry. Exercise supported
  thin ROIs on the authorized camera separately from browser error handling.
- **Hardware record:** Local, untracked
  `runtime/hardware_audit_20261005_010238/report.json`, `thin_roi`,
  `thin_roi_acquisition`, and `thin_roi_worker`. Original settings were restored
  and read back equal to the saved snapshot. No `MV-CU013-A0UM` camera was opened
  and no nonvolatile configuration was written. Photometrics was not tested.
- **Resolution (2026-10-05):** Analysis dimensions are at least one pixel; frame errors are reported without terminating the service, and the next new valid frame clears the error.
- **Validation:** `TestAnalysisGeometry.test_thin_roi_and_no_signal_sentinel` and error-recovery lifecycle test; actual 5472x4 MV-CS200-10UM frames analyzed successfully at Analysis width 256.


## Repair verification record (2026-10-05)

- All 14 items selected for this repair are resolved; earlier issue evidence is retained above.
- 118 standard-library unittest tests pass (baseline: 87). No new dependency or test framework.
- Real hardware: Hikvision MVS / MV-CS200-10UM / DA6924989, USB3; full frame,
  640x480, 5472x4, invalid ROI rejection, background, stop/restart and temporary
  config load/readback passed. Original ROI, Mono8, 5000 us, gain 0 and readout
  were restored and verified. Three connected MV-CU013-A0UM cameras were not opened.
- Browser demo: Edge 154 and Firefox 156, 1920x1080 and 3840x2160, default splitter
  and collapsed Settings. Image, controls, readouts, plots and status fit with no
  page scrolling. Edge two-tab/refresh shared current results and reference state.
  Dedicated browser test processes needed sandbox escape; no Windows elevation
  was required for camera debugging. No browser dependency was installed.
- Local evidence: runtime/repair_unittest.log, runtime/repair_hardware/report.json,
  runtime/edge_browser_report.json, runtime/firefox_browser_report.json and screenshots.
- Limits: camera input was nearly dark (0-1 ADC). Illuminated-beam accuracy,
  physical unplug/replug, color/Bayer optics and real Photometrics hardware were
  not validated. Recovery and failure behavior were exercised with fake backends.

## SERVER-001 - Concurrent browser close and Quit can interrupt server shutdown

- **Status:** Open (new observation outside the selected 14-item repair)
- **Type:** Server transport shutdown race
- **Observed behavior:** In the local Firefox automation, clicking Quit and then
  immediately closing the browser caused uvicorn's wsproto shutdown path to send
  CloseConnection(code=1012) to a connection already in CLOSED state. The server
  printed LocalProtocolError and exited with code 1.
- **Evidence:** Trace ended in uvicorn/protocols/websockets/wsproto_impl.py:188
  and wsproto/connection.py:118. This was observed in demo mode; no real camera
  was open. Exact scheduling and behavior on other browsers are not established.
- **Control check:** Keeping Firefox open for three seconds after Quit produced
  clean server exit code 0 with no exception (runtime/demo_shutdown.log).
- **Impact:** Simultaneous application/browser shutdown can produce a traceback
  and bypass the usual server lifespan sequence. Atexit camera cleanup remains
  registered; camera cleanup during this transport race has not been validated.
- **Next diagnosis:** Reproduce the close timing deterministically and check the
  installed NiceGUI/uvicorn/wsproto transport lifecycle before choosing a fix.
  No dependency change or transport rewrite was included in this repair.

## UI-001 - Camera and Background wrap prematurely in the daily workspace

- **Status:** Resolved (2026-10-05 follow-up)
- **Observed behavior:** The user reported Background below Camera. The original
  wrapping flex row was unchanged by the 14-issue repair, but its intrinsic control
  widths forced the entire Background group onto another row in narrower panels.
- **Reproduction:** Demo with simulated MV-CS200-10UM display values (44-830000 us
  limits, 2.4 um pitch), default splitter, Settings collapsed, at 1706x960 CSS pixels
  reproduced stacked groups and vertical page overflow. See runtime/layout_before_1706.png.
  No camera was opened or modified for this presentation-only check.
- **Resolution:** Use two shrinkable grid groups, keep limits/status in their own
  header rows, and let inputs share remaining space. Very narrow panels may still
  stack deliberately. Measurement fields, definitions and update behavior remain unchanged.
- **Validation:** Edge and Firefox at 1706x960, 1920x1080 and 3840x2160 show both
  headings at the same vertical position, with image/readouts/controls/plots/status
  in one viewport and no page overflow. 118 unittest tests pass.
  Evidence: runtime/layout_after.json, runtime/layout_firefox_report.json,
  runtime/layout_after_*.png, runtime/layout_firefox_*.png, runtime/layout_unittest.log.
