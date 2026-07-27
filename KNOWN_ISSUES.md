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

- **Status:** Open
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

## CAL-001 — Unknown cameras retain a guessed pixel pitch

- **Status:** Open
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

## WARN-001 — Color/Bayer conversion has no physics warning

- **Status:** Deferred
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

- **Status:** Deferred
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
