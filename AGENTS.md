# Agent Instructions

## Repair continuation

- When continuing the authorized 14-issue repair, read `REPAIR_PLAN.md` and
  `KNOWN_ISSUES.md`, inspect the working diff, and resume from the recorded
  checkpoint. Update the plan with verification evidence and the next action
  after each completed step or before handing work back. Do not infer completion
  from a chat summary or overwrite pre-existing issue records.

## Authority and scope

- Treat this local worktree as the source of truth.
- Do not fetch, pull, rebase, push, or otherwise synchronize `origin` unless the
  user explicitly requests it.
- Preserve user changes and unrelated dirty-worktree state.
- Do not create commits unless requested. If commits are requested, keep one
  coherent bug or feature in each commit.
- Do not invent product work or advance items from `KNOWN_ISSUES.md` without an
  explicit user request.
- In Plan mode, inspect, reproduce, diagnose, and specify only. Modify files only
  after the environment enters an execution mode.

## Product intent

- This is a Windows/Python 3.12 laboratory beam-viewing and alignment tool.
- Optimize for robust operation, responsive feedback, and relative comparison.
- Do not claim ISO 11146 validation, calibration, or metrology-grade accuracy.
- Browser mode is primary. Preserve `python live_profiler_web.py` and its current
  CLI arguments even if the implementation moves into package modules.
- Target Windows desktop Firefox and Chromium on 16:9 1080p and 4K displays.
- One process opens at most one camera at a time.

## Browser UI contracts

- After every browser UI change, verify that the default daily-use workspace
  remains usable within one viewport, without horizontal or vertical scrolling,
  on the supported 16:9 1080p and 4K targets.
- The default one-viewport check uses the default splitter position with
  Settings collapsed. It includes the primary image, routine readouts and
  controls, diagnostic plots, and camera status row.
- Expanded settings, help, or other optional detail panels may introduce
  vertical scrolling.
- When space becomes insufficient, prefer responsive reflow and compacting
  secondary visualizations before hiding information, shrinking primary
  readouts, introducing fixed pixel widths, or making status elements float.
- Keep changing live values from shifting adjacent fields. Separate field names
  from values, use responsive grid tracks such as `fr` and `minmax()`, and use
  tabular numerals for numeric readouts.
- A presentation-only UI change must preserve existing measurement fields,
  grouping, visibility behavior, numerical definitions, and update behavior.
- Keep dense cursor readouts outside the image so they do not obscure alignment
  overlays. Pointer and alignment indicators must remain visible over both
  near-black backgrounds and saturated bright spots.

## Canonical workspace

- Use `pyproject.toml` and `uv.lock` as the only dependency sources.
- Install or synchronize with `uv sync`.
- Run Python through `.venv\Scripts\python.exe` when available.
- Do not add a dependency without user approval.
- Do not add Ruff, pytest, mypy, coverage gates, packaging, or release machinery
  unless explicitly requested.
- Treat `.venv/`, `camera_sdk_ref/`, and `runtime/` as local, untracked state.
- Treat `camera_sdk_ref/` as read-only vendor reference material. Never edit,
  format, or commit it. Runtime behavior of the installed SDK is authoritative.
- Store generated configs, captures, exports, and logs under `runtime/`.
- Keep code, identifiers, comments, and terminal logs in English.
- Keep `README.md` and `README_zh.md` semantically synchronized for every
  user-visible change.

## Agent-first code structure

- Optimize code for bounded model context, explicit contracts, and mechanical
  verification, not for human teaching or aesthetic preferences.
- Use complete domain names that are easy to locate with `rg`. Avoid ambiguous
  abbreviations and dynamically generated identifiers.
- Prefer explicit types, dataclasses, pure functions, and one-way dependencies.
- Make units, coordinate systems, side effects, thread ownership, and hardware
  state transitions explicit at interfaces.
- Avoid hidden control flow, deep indirection, clever metaprogramming, and tiny
  abstractions that require loading several files to understand one operation.
- Local duplication is acceptable when semantics differ. Abstract only behavior
  that must change as one unit.
- Comments and docstrings should record contracts, invariants, units, SDK quirks,
  concurrency limits, and non-obvious reasons. Do not narrate obvious statements.
- Gradually extract analysis coordination, recovery policy, state transitions,
  and presentation from `live_profiler_web.py` when a requested task touches
  those concerns. Do not perform an unrelated whole-file rewrite.
- Do not apply unrelated bulk formatting.

## Physical and numerical contracts

- The common geometry is an attenuated beam incident directly on the sensor.
- Physical units describe the sensor plane only; no optical magnification is
  included.
- Core spatial values use pixels. `x` is the column, `y` is the row, and the ROI
  top-left is the local `(0, 0)` origin.
- Unknown pixel pitches must remain in px until the user supplies a verified
  value. Never silently use a guessed pitch for physical output.
- D4sigma is the default width metric. Gaussian and FWHM remain selectable.
- Internal angles use radians. UI angles use degrees, with 0 degrees horizontal
  to the right, positive clockwise in image coordinates, normalized to
  `[0, 180)`.
- The Gaussian implementation may use a 1/e^2 radius internally. The target UI
  contract is an explicitly labelled full 1/e^2 diameter.
- Background subtraction precedes thresholding. The threshold is an absolute ADC
  count applied to the background-subtracted analysis image.
- The main image, histogram, and X/Y profiles target raw-frame display. Analysis
  metrics use the processed analysis image.
- `Peak` targets the full-resolution raw ADC maximum.
- `Power (a.u.)` is an uncalibrated relative integrated signal, not watts or
  joules. It targets the pre-threshold, background-subtracted analysis image and
  must compensate for analysis downsampling by pixel-area ratio. It is not
  normalized for exposure, gain, or spectral response.
- Auto exposure targets approximately 90% of the sensor range using the raw peak.
- Pulsed-beam repetition rate, synchronization, and pulses per exposure are the
  user's responsibility. Do not add repetition-rate automation implicitly.
- Preserve the current no-signal sentinel behavior unless a dedicated task
  changes it.
- Retain a dark frame after exposure, gain, readout, or pixel-format changes, but
  the target behavior is to warn that it may no longer be valid.
- Saturated or edge-clipped measurements target warning-only behavior: continue
  showing values while stating that they may be unreliable.
- Color/Bayer cameras are best-effort. Conversion to one channel requires a
  warning that sampling and spectral response can affect results.
- These are target contracts, not proof of current behavior. Check
  `KNOWN_ISSUES.md` before changing calculations or documenting results.
- Never change a numerical definition incidentally. State the old and new
  meanings in the plan and obtain approval for the dedicated change.

## Camera rules

- For routine real-camera regression, select the unique camera whose model is
  `MV-CS200-10UM`.
- Do not open the connected `MV-CU013-A0UM` cameras during automated work.
- If zero or multiple `MV-CS200-10UM` devices are present, do not guess; report
  the condition and request a target when real-camera validation is required.
- Keep Photometrics code best-effort compatible, but do not claim hardware
  validation when no Photometrics device is connected.
- Snapshot temporary exposure, gain, ROI, pixel-format, and readout settings
  before a test and restore them when practical.
- Never write a camera's nonvolatile configuration without explicit approval.
- Saving an SDK feature file under `runtime/` is a local snapshot, not permission
  to load it automatically.
- Automatic recovery must match the original stable serial/MAC identity and must
  never silently switch to another camera.

## Verification and handoff

- Reproduce a reported bug before changing code when feasible.
- Unit-test pure mathematics, conversions, port logic, state transitions, and
  recovery policies with the standard library `unittest` suite.
- Run `.venv\Scripts\python.exe -m unittest discover -s tests -v` after code
  changes.
- Smoke-test the stable entry point with `--demo` for UI or startup changes.
- Use the preferred real camera for acquisition-related changes when available.
- State exactly which backend/model was tested and which hardware path was not.
- Keep UI errors short and actionable; print detailed exceptions and device
  context to the terminal.
- Final reports should lead with observable behavior, then list automated tests,
  real-hardware checks, and remaining user verification.
