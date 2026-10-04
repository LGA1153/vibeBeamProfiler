# Beam profiler repair plan and continuation record

## Authorization and invariants

The user approved implementation of all 14 unresolved issues on 2026-10-05:
12 Open issues plus deferred STATE-001 and WARN-001. The user also explicitly
approved the three numerical/display corrections below. Execute autonomously
through verification; no commits, remote synchronization, new dependencies,
nonvolatile camera writes, or unrelated product changes are authorized.

- CALC-005: multiplication-only center restoration becomes pixel-center mapping
  `(coordinate + 0.5) * original_dimension / analysis_dimension - 0.5`, separately
  for x and y. Preserve the existing no-signal sentinel and width/angle rules.
- CAL-001: unknown pixel pitch is None, not guessed 2.4 um. Physical units require
  a verified positive finite pitch; cache manual pitch by stable camera identity.
- DATA-001: display profiles always sample the raw frame through the live
  centroid, independent of background/threshold and analysis resolution.
- Preserve D4sigma/Gaussian/FWHM definitions, Gaussian diameter presentation,
  raw Peak, prethreshold area-corrected Power, angles, and existing warnings.
- Preserve live_profiler_web.py CLI and browser layout. App owns hardware and
  analysis; pages own controls and presentation. One process opens one camera.
- Use existing unittest and .venv/Scripts/python.exe; no new framework.
- Preserve pre-existing KNOWN_ISSUES.md changes from both review sessions.

## Continuation protocol

Before resuming, read AGENTS.md, this file and KNOWN_ISSUES.md, then inspect the
working diff. Trust actual code and verification evidence over chat summaries.
Update this record after each verified step, phase change, and before handoff.
Do not mark issues Resolved until their associated checks pass. Record missing
hardware/browser checks explicitly. Runtime evidence is local/untracked, so
summarize essential results here or in KNOWN_ISSUES.md as well as linking logs.

## Architecture contracts

- FrameSnapshot atomically binds pixels, metadata, acquisition generation,
  monotonic publication sequence, and timestamp. get_frame_snapshot(after_token)
  returns None without copying unchanged pixels. Retain legacy getters.
- AnalysisSettings describes an immutable measurement job. AnalysisSnapshot
  binds raw frame, result, averaging snapshot, connection and measurement versions.
- AnalysisService owns exactly one analysis thread, health and published snapshot.
  App startup/shutdown own start/stop/join, never page creation/disposal.
- CameraSessionController owns the shared operation lock, connection/measurement
  generations, background/reference state and application recovery coordination.
- BackgroundSnapshot records frame and sensor ROI plus identity, format,
  exposure, gain and readout conditions. Geometrically incompatible background
  is not subtracted; photometric changes retain it with a stale warning.
- State mutation and analysis publication check generations under the same lock;
  never hold this lock through SDK calls or numerical analysis. Camera operations
  serialize through one async operation lock and invalidate old work before
  mutation. UI controls are updated only on the page/event-loop side.
- SDK stop timeout retains the thread and manager and prevents close/reopen or
  another worker. Never inject SystemExit or finalize an SDK still in use.

## Ordered implementation and acceptance

### A. Acquisition snapshots and confirmed stop

Issues: DATA-002, THREAD-003. Status: Verified (2026-10-05).

Implement atomic snapshots with application-owned sequence independent of SDK
frame_num resets. Join and verify stop; preserve failed-stop ownership. Hikvision
uses its existing StopGrabbing cancellation. Photometrics uses bounded waits and
worker-side SDK cleanup. Propagate stop failures through close, auto exposure,
reconnect, and shutdown instead of swallowing them and proceeding. A subsequent
stop attempt may confirm completion; never start another worker while unresolved.

Acceptance: concurrent publication cannot mix pixels and metadata; unchanged
polls do not copy; restart changes acquisition identity; fake blocked threads
remain tracked and prevent restart/close. Real camera stop/start succeeds.

### B. Application-owned analysis and versioned publication

Issues: THREAD-001, THREAD-002, STATE-002, THREAD-004. Status: Verified (2026-10-05).

Extract analysis out of the page closure. One app analysis service and recovery
monitor serve all pages, including shared demo output. Capture connection and
measurement versions for each job; discard obsolete results and averages together.
Disconnect/settings mutation clear obsolete measurement snapshots. A retained
image must be explicitly stale. Ensure positive resized dimensions. Catch frame
analysis failures, log detail, show concise status and wait for the next new
frame; do not repeatedly process a bad token. Next valid publication clears error.
Shutdown explicitly stops and joins analysis.

Acceptance: disconnected startup then actual analyzed fake frame; repeated page
builds keep one service; pause analysis across disconnect/replacement/settings/
statistics reset and reject its result; exceptions recover on new frames; actual
5472x4 camera frames no longer kill analysis.

### C. Camera operations, background and loaded configuration

Issues: CAMERA-001, STATE-003, STATE-004, STATE-001. Status: Verified (2026-10-05).

Validate ROI dimensions/bounds/increments, check every SDK write and return actual
readback. Partial failures report failure and synchronize actual hardware; unknown
state suspends measurements until recovery. Coordinate exposure/gain/ROI/format/
readout/config save+load/background/reconnect through the operation controller.
Background averaging uses distinct acquisition tokens and does not accept cached
frames after timeout. Clear invalidates pending captures immediately. Capture
completion validates identity/settings/cancellation; page disposal never accesses
dead controls. Crop a covering background in sensor coordinates; otherwise stop
using incompatible background and request recapture. Preserve stale photometric
background records. Load queries complete actual configuration on success and
failure before resuming analysis, updating controls/profile/cache. Ordinary ROI
changes keep existing reference-coordinate transformation; reconnect/config load
use explicit compatibility checks for saved references.

Acceptance: rejected/minimum/partial ROI writes and actual readback; delayed
capture across clear/switch/settings/disposal; equal-size ROI movement and full
sensor cropping; config success/rejection/partial changes. Real invalid-width
request must not claim success.

### D. Approved coordinates, calibration and profile behavior

Issues: CALC-005, CAL-001, DATA-001. Status: Verified (2026-10-05).

Apply approved center mapping only to real-signal centroid and valid Gaussian
center, preserving no-signal behavior and existing width/angle conversion rules.
Use None for unknown pitch and one conversion contract. Reject nonfinite/nonpositive
input; physical-unit selection unavailable until valid pitch; maintain per-device
manual values and existing known-model defaults. Profiles always use same raw
frame and current live centroid, including demo; averaging does not change slices.

Acceptance: centered/off-center Gaussian at 2048/512/256 widths, noninteger and
unequal axis scales, Gaussian centers and no-signal; no guessed physical units;
per-device pitch isolation; raw profiles across threshold/background/resolution.

### E. Color warnings and complete integration validation

Issue: WARN-001 plus end-to-end acceptance. Status: Verified (2026-10-05).

Carry color/Bayer source and mono-conversion metadata into analysis presentation;
display compact persistent sampling/spectral-response warning without redesigning
conversion algorithms. Analysis/stop/background errors use existing status area;
detailed exceptions go to terminal. Multiple pages observe current state. Update
README.md and README_zh.md together, then issue resolutions with evidence.

Acceptance: simulated color metadata warns, mono does not. Measurement, averaging,
references, cursor, config and recovery work continuously. Default splitter and
collapsed Settings fit one viewport in Chromium and Firefox at 1920x1080 and
3840x2160, with image/readouts/plots/camera status visible and no page scrolling.

## Verification environment and baseline evidence

- Baseline before code changes: 87 unittest tests passed. Tests are run after
  each code phase using `.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- Test concurrency with Events/barriers, not nondeterministic sleep races. Include
  real application service + fake backend integration, not only extracted functions.
- Use stable entrypoint --demo for startup/UI smoke tests. No new browser library
  is installed/authorized. Existing browser protocols may be used with current
  dependencies; record any checks that cannot actually be performed.
- Edge (Chromium): C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe,
  version 154.0.4258.53. Firefox: C:\Users\LGA11\AppData\Local\Mozilla Firefox\firefox.exe,
  version 156.0.1. Both were confirmed present. Current process is not elevated;
  existing camera SDK operations worked without administrator elevation.
- Before any real-camera test, re-enumerate and require unique MV-CS200-10UM;
  previous serial DA6924989, USB3, MVS 4.7.1.4. Never open MV-CU013-A0UM.
- Snapshot settings before writes and restore/read back afterward. Config tests
  use only a temporary snapshot from the same device in the current test. Do not
  load historical snapshots or write nonvolatile settings. Never guess identity.
- Photometrics has no hardware validation; fake adapters only. Unplug/replug is
  not claimed unless actually tested. Nearly black images verify transport, not
  illuminated-beam measurement accuracy.
- Prior local hardware report: runtime/hardware_audit_20261005_010238/report.json.
  Full-frame 5472x3648 and 640x480 acquisition succeeded; width 4 below minimum 32
  falsely reported success; 5472x4 was accepted and its frame crashed old analysis.
  Settings restored equal to original (Mono8, 5000 us, gain 0, full sensor).

## Current checkpoint

Implementation and agreed verification are complete as of 2026-10-05. All 14
selected items are Resolved in KNOWN_ISSUES.md, with individual evidence. Do not
restart or repeat this repair from the old plan; use this checkpoint and the diff.
No commit or remote synchronization was performed.

- Application-owned analysis and camera-session modules are integrated; the stable
  CLI remains live_profiler_web.py. Atomic frames, versioned publication, confirmed
  thread stop/retained managers, native-call ownership and asynchronous shutdown
  coordination are covered by the standard-library tests.
- Background provenance, delayed-capture invalidation, checked ROI writes, complete
  config readback, calibration guards, center mapping, raw profiles and color
  warnings are implemented. Readback after partial ROI failure clears incompatible
  references. Restored backgrounds compare their own capture conditions.
- Page controls observe shared session revisions. Cursor/display geometry/UI and
  plot FPS belong to each page. Refresh does not mutate existing averages. Stale
  measurement values and deltas are suppressed; old image/plots are labelled stale.
- 118 unittest tests passed (baseline 87), including actual NiceGUI build/callback
  tests, page disposal, connected-page refresh, deterministic delayed-work tests,
  both fake camera stop paths, and noninteger/unequal-axis Gaussian centers.
- Real hardware passed: unique MV-CS200-10UM, serial DA6924989, USB3/MVS. Full
  5472x3648, 640x480 and 5472x4 frames acquired/analyzed; width 4 rejected before
  mutation; 10 distinct background frames; temporary current-device config saved,
  changed, loaded and read back; all stops confirmed. Original settings restored
  exactly (full ROI, Mono8, 5000 us, gain 0, unchanged readout). No MV-CU013-A0UM opened.
- Edge 154 and Firefox 156 demo tests passed at 1920x1080 and 3840x2160; no page
  overflow, visible image/readouts/controls/diagnostic plots/status. Edge refresh
  and two simultaneous viewports shared current results and reference correctly.
  Browser subprocesses required sandbox escape to start rendering; camera testing
  used ordinary non-administrator permissions. No new dependencies were installed.
- README.md and README_zh.md describe the same final behavior. Essential evidence
  is in KNOWN_ISSUES.md; runtime logs/screenshots are local and ignored.
- Manual verification boundary: real input was nearly dark (0-1 ADC), so illuminated
  beam accuracy is not verified. Physical unplug/replug, real Photometrics and
  color/Bayer optical behavior remain unclaimed, with fake-backend coverage only.

Evidence paths: runtime/repair_unittest.log; runtime/repair_hardware/report.json;
runtime/edge_browser_report.json; runtime/firefox_browser_report.json;
runtime/{edge,firefox}_{1920x1080,3840x2160}.png.

Final shutdown check: normal Quit with Firefox still connected exited cleanly
(code 0, runtime/demo_shutdown.log), and the test server/browser were stopped.
One additional observation was registered as SERVER-001: closing the browser
immediately after Quit triggered a uvicorn/wsproto duplicate-close exception.
This is outside the original 14 selected issues and remains Open; it was not
silently counted as resolved or expanded into a dependency/transport rewrite.

Follow-up UI-001 (2026-10-05): user screenshot showed Camera/Background stacking.
Reproduced with simulated real-camera display limits at 1706x960; replaced the
intrinsic-width wrapping row with shrinkable adjacent groups. Limits/status remain
inside their respective groups. Edge/Firefox 1706x960, 1080p and 4K passed one-
viewport and same-row checks; 118 tests passed. README pair and issue record updated.
No real hardware was opened for this presentation-only follow-up; test server exited
cleanly via Quit. The user's existing server must be restarted to load the UI edit.

Commit handoff authorization: the user requested coherent commits followed by push
on 2026-10-05. Preserve the verified final files while separating acquisition
lifecycle, checked ROI writes, shared session ownership, center restoration,
raw profiles, color warnings, compact layout, and repair documentation. Validate
intermediate source snapshots as well as the final tree. Runtime evidence remains
untracked. The origin URL uses a missing local SSH alias; use a per-command SSH
host override to github.com with the existing GitHub identity, without changing
user configuration or pushing with force.

Commit-series verification: all eight intermediate source snapshots passed unittest
(92, 95, 114, 116, 117, 118, 118, 118 tests respectively). Snapshot 8 matches the
verified worktree exactly apart from this documentation record. Origin/main was
fetched and matched the local starting commit e30fd5a. Per-snapshot logs live under
runtime/commit_series and are excluded from commits.
