"""SDK-independent automatic-exposure control.

The controller operates on full-resolution raw ADC frames. Camera backends own
stream transitions and SDK calls; this module owns convergence, retry, limit,
rollback, and result semantics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from threading import Event
from typing import Callable

import numpy as np


class AutoExposureStatus(str, Enum):
    """Terminal state of one automatic-exposure operation."""

    CONVERGED = "converged"
    CANCELLED = "cancelled"
    NO_SIGNAL = "no_signal"
    TOO_BRIGHT_AT_MINIMUM = "too_bright_at_minimum"
    TOO_DIM_AT_MAXIMUM = "too_dim_at_maximum"
    CAPTURE_FAILED = "capture_failed"
    EXPOSURE_WRITE_FAILED = "exposure_write_failed"
    RESOLUTION_LIMIT = "resolution_limit"
    ITERATION_LIMIT = "iteration_limit"


@dataclass(frozen=True)
class AutoExposureResult:
    """Verified outcome and final hardware state of automatic exposure."""

    status: AutoExposureStatus
    exposure_us: float
    peak_value: float | None
    max_value: float
    iterations: int
    detail: str = ""

    @property
    def peak_fraction(self) -> float | None:
        if self.peak_value is None or self.max_value <= 0:
            return None
        return self.peak_value / self.max_value

    @property
    def converged(self) -> bool:
        return self.status is AutoExposureStatus.CONVERGED


CaptureFrame = Callable[[float, int], np.ndarray]
ApplyExposure = Callable[[float], float]


def auto_exposure_timeout_ms(
    exposure_us: float,
    *,
    readout_margin_ms: int = 2000,
) -> int:
    """Return a capture timeout covering exposure plus sensor readout."""

    exposure_ms = math.ceil(max(float(exposure_us), 0.0) / 1000.0)
    return max(1000, exposure_ms + readout_margin_ms)


def _capture_with_retries(
    capture_frame: CaptureFrame,
    exposure_us: float,
    capture_attempts: int,
    cancel: Event | None = None,
) -> tuple[np.ndarray | None, str]:
    timeout_ms = auto_exposure_timeout_ms(exposure_us)
    errors: list[str] = []
    for attempt in range(1, capture_attempts + 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            frame = capture_frame(exposure_us, timeout_ms)
            if frame is None:
                raise RuntimeError("camera returned no frame")
            if frame.size == 0:
                raise RuntimeError("camera returned an empty frame")
            if frame.ndim != 2 or not np.isfinite(frame).all():
                raise RuntimeError("camera returned an invalid or non-finite exposure frame")
            return frame, ""
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            errors.append(f"attempt {attempt}/{capture_attempts}: {message}")
    return None, "; ".join(errors)


def _readback(value: float, minimum: float = 0.0, maximum: float = math.inf) -> float:
    actual = float(value)
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError(f"invalid exposure readback: {actual:g} us")
    if not minimum <= actual <= maximum:
        raise ValueError(f"exposure readback {actual:g} us outside {minimum:g}–{maximum:g} us")
    return actual


@dataclass(frozen=True)
class _ExposureRequest:
    requested_us: float
    ceiling_us: float
    increasing: bool


class _AdjustmentCancelled(Exception):
    """Interrupt follow-up writes while retaining the last verified exposure."""

    def __init__(self, exposure_us: float):
        self.exposure_us = exposure_us


@dataclass(frozen=True)
class _ExposurePolicy:
    """Plan exposures from raw ADC peaks without calling a camera driver."""

    minimum_us: float
    maximum_us: float
    step_us: float | None
    target_peak: float
    low_peak: float
    high_peak: float
    saturation_peak: float

    def same_exposure(self, a: float, b: float, *, rel_tol: float = 1e-6) -> bool:
        """Allow readback noise without merging distinct hardware ticks."""
        if self.step_us is not None and abs(a - b) >= self.step_us / 2:
            return False
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-6)

    def plan(self, current: float, peaks: dict[float, float]) -> _ExposureRequest | None:
        """Use the latest peak at each setting. Assume steady illumination."""
        peak = peaks[current]
        if peak >= self.saturation_peak:
            requested = current * 0.25
        else:
            requested = min(current * self.target_peak / max(peak, 1.0), current * 50.0)

        ceiling = self.maximum_us
        if peak < self.low_peak:
            # At low counts ADC quantization can hide almost one count.
            # Never round up into a setting already measured as too bright.
            ceiling = min(ceiling, current * self.high_peak / max(peak, 1.0),
                          current * self.saturation_peak / max(peak + 1.0, 1.0))
            for exposure, observed in peaks.items():
                if exposure > current and observed > self.high_peak:
                    ceiling = min(ceiling, math.nextafter(exposure, 0.0))

        requested = max(self.minimum_us, min(ceiling, requested))
        if self.step_us is not None:
            tick = self._next_tick(requested, ceiling, self.step_us, peaks)
            if tick is None and peak > self.high_peak:
                # After an unexpected overshoot, recheck the previous lower
                # setting instead of assuming its earlier peak is still valid.
                tick = max((t for t, p in peaks.items() if t < current and p <= self.high_peak),
                           default=None)
            if tick is None:
                return None
            requested = tick
        return _ExposureRequest(requested, ceiling, peak < self.low_peak)

    def _next_tick(self, requested: float, ceiling: float, step: float,
                   peaks: dict[float, float]) -> float | None:
        """Choose an untried tick between measured dim and bright settings."""
        low = math.ceil(self.minimum_us / step)
        high = math.floor(ceiling / step)
        for exposure, peak in peaks.items():
            tick = round(exposure / step)
            if peak > self.high_peak:
                high = min(high, tick - 1)
            else:
                low = max(low, tick + 1)
        if low > high:
            return None
        return min(high, max(low, round(requested / step))) * step


def _apply_candidate(apply: ApplyExposure, policy: _ExposurePolicy, current: float,
                     plan: _ExposureRequest, cancel: Event | None) -> tuple[float, str]:
    """Return the verified setting and any resolution warning before capture."""
    def write(value: float) -> float:
        actual = _readback(apply(value), policy.minimum_us, policy.maximum_us)
        if cancel is not None and cancel.is_set():
            raise _AdjustmentCancelled(actual)
        return actual

    requested, ceiling = plan.requested_us, plan.ceiling_us
    actual = write(requested)
    if policy.step_us is None and actual == current:
        # A driver may round to a tick without reporting the step size.
        if plan.increasing and requested < ceiling:
            actual = write(ceiling)
        elif not plan.increasing:
            actual = write(max(policy.minimum_us, current * 0.5))

    if plan.increasing and actual > ceiling:
        if policy.step_us is None:
            actual = write((current + requested) / 2)
        if not current < actual <= ceiling:
            if actual != current:
                actual = write(current)
            if not policy.same_exposure(actual, current):
                raise ValueError("could not restore the measured lower exposure")
            return actual, "rounded exposure would exceed the estimated peak limit"

    if (actual < current < requested) or (requested < current < actual):
        raise ValueError("exposure readback moved in the opposite direction")
    if (plan.increasing and policy.step_us is None
            and policy.same_exposure(actual, current, rel_tol=1e-9)):
        # Rolling back an unchanged, valid readback can restore a clipped start.
        return current, "no finer exposure adjustment available within the peak limit"
    return actual, ""


def _rollback(apply: ApplyExposure, policy: _ExposurePolicy, original: float,
              outcome: AutoExposureResult) -> AutoExposureResult:
    """Restore and verify after cancellation, no signal or failure."""
    actual = outcome.exposure_us
    # A failed readback may follow a successful write, even on the first change.
    if (outcome.status is not AutoExposureStatus.EXPOSURE_WRITE_FAILED
            and policy.same_exposure(actual, original, rel_tol=1e-9)):
        return outcome
    try:
        actual = _readback(apply(original))
        if not policy.same_exposure(actual, original):
            raise ValueError(f"requested {original:g} us, read back {actual:g} us")
    except Exception as exc:
        if outcome.status in (AutoExposureStatus.NO_SIGNAL, AutoExposureStatus.CANCELLED):
            detail = "no signal detected" if outcome.status is AutoExposureStatus.NO_SIGNAL else outcome.detail
            outcome = replace(outcome, status=AutoExposureStatus.EXPOSURE_WRITE_FAILED, detail=detail)
        message = str(exc).strip() or type(exc).__name__
        outcome = replace(outcome, detail=f"{outcome.detail}; restore failed: {message}")
    # A trial peak cannot verify a setting after a failed write or restore.
    peak = None if outcome.status is AutoExposureStatus.EXPOSURE_WRITE_FAILED else outcome.peak_value
    return replace(outcome, exposure_us=actual, peak_value=peak)


def _iteration_limit(apply: ApplyExposure, policy: _ExposurePolicy, current: float,
                     peaks: dict[float, float], full_scale: float, iterations: int) -> AutoExposureResult:
    """Prefer a measured lower exposure over a numerically closer clipped peak."""
    best = min(peaks, key=lambda t: (
        peaks[t] > policy.high_peak, abs(peaks[t] - policy.target_peak), t))
    if not policy.same_exposure(current, best, rel_tol=1e-9):
        try:
            current = _readback(apply(best))
            if not policy.same_exposure(current, best):
                raise ValueError(f"requested {best:g} us, read back {current:g} us")
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            return AutoExposureResult(
                AutoExposureStatus.EXPOSURE_WRITE_FAILED, current, None, full_scale,
                iterations, f"failed to restore best measured exposure: {message}")
    return AutoExposureResult(AutoExposureStatus.ITERATION_LIMIT, current, peaks[best],
                              full_scale, iterations, "automatic exposure reached the iteration limit")


def run_auto_exposure(
    *,
    initial_exposure_us: float,
    exposure_limits: tuple[float, float],
    max_value: float,
    capture_frame: CaptureFrame,
    apply_exposure: ApplyExposure,
    target_fraction: float = 0.90,
    success_min_fraction: float = 0.85,
    success_max_fraction: float = 0.95,
    saturation_fraction: float = 0.98,
    max_iterations: int = 16,
    capture_attempts: int = 2,
    exposure_step_us: float | None = None,
    cancel: Event | None = None,
) -> AutoExposureResult:
    """Run automatic exposure using verified raw-frame peak measurements."""

    if not math.isfinite(max_value) or max_value <= 0:
        raise ValueError("max_value must be finite and positive")
    if not 0 < success_min_fraction <= target_fraction <= success_max_fraction < 1:
        raise ValueError("invalid automatic-exposure target band")
    if not success_max_fraction < saturation_fraction <= 1:
        raise ValueError("invalid saturation threshold")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    if capture_attempts < 1:
        raise ValueError("capture_attempts must be at least 1")
    if exposure_step_us is not None and (not math.isfinite(exposure_step_us) or exposure_step_us <= 0):
        raise ValueError("exposure step must be finite and positive")

    exp_min, exp_max = sorted(_readback(value) for value in exposure_limits)
    original = _readback(initial_exposure_us, exp_min, exp_max)
    policy = _ExposurePolicy(
        minimum_us=exp_min, maximum_us=exp_max, step_us=exposure_step_us,
        target_peak=target_fraction * max_value, low_peak=success_min_fraction * max_value,
        high_peak=success_max_fraction * max_value, saturation_peak=saturation_fraction * max_value,
    )
    outcome = _run_trials(policy, original, max_value, capture_frame, apply_exposure,
                          max_iterations, capture_attempts, cancel)
    # Stop can also arrive while evaluating the last frame or writing the best
    # measured setting. A failed write still requires an unconditional restore.
    if (cancel is not None and cancel.is_set()
            and outcome.status is not AutoExposureStatus.EXPOSURE_WRITE_FAILED):
        outcome = _cancelled(outcome.exposure_us, max_value, outcome.iterations)
    if outcome.status in (AutoExposureStatus.CANCELLED, AutoExposureStatus.NO_SIGNAL,
                          AutoExposureStatus.CAPTURE_FAILED, AutoExposureStatus.EXPOSURE_WRITE_FAILED):
        return _rollback(apply_exposure, policy, original, outcome)
    return outcome


def _cancelled(exposure: float, full_scale: float, iterations: int) -> AutoExposureResult:
    return AutoExposureResult(AutoExposureStatus.CANCELLED, exposure, None, full_scale,
                              iterations, "automatic exposure cancelled")


def _run_trials(policy: _ExposurePolicy, current: float, max_value: float,
                capture_frame: CaptureFrame, apply_exposure: ApplyExposure,
                max_iterations: int, capture_attempts: int, cancel: Event | None) -> AutoExposureResult:
    """Return the last verified trial state. The caller owns rollback."""
    peaks: dict[float, float] = {}

    for iteration in range(1, max_iterations + 1):
        if cancel is not None and cancel.is_set():
            return _cancelled(current, max_value, iteration - 1)
        frame, error = _capture_with_retries(capture_frame, current, capture_attempts, cancel)
        peak = float(np.max(frame)) if frame is not None else None
        if cancel is not None and cancel.is_set():
            return _cancelled(current, max_value, iteration)
        if peak is None:
            return AutoExposureResult(
                AutoExposureStatus.CAPTURE_FAILED, current, None, max_value, iteration, error)

        peaks[current] = peak
        if policy.low_peak <= peak <= policy.high_peak:
            return AutoExposureResult(AutoExposureStatus.CONVERGED, current, peak,
                                      max_value, iteration)
        if peak > policy.high_peak and policy.same_exposure(current, policy.minimum_us):
            return AutoExposureResult(
                AutoExposureStatus.TOO_BRIGHT_AT_MINIMUM, current, peak, max_value, iteration,
                "raw peak remains above 95% at minimum exposure")
        if peak < policy.low_peak and policy.same_exposure(current, policy.maximum_us):
            if peak < (20.0 / 255.0) * max_value or peak < 3.0 * float(np.median(frame)):
                return AutoExposureResult(
                    AutoExposureStatus.NO_SIGNAL, current, peak, max_value, iteration,
                    "no meaningful signal at maximum exposure")
            return AutoExposureResult(
                AutoExposureStatus.TOO_DIM_AT_MAXIMUM, current, peak, max_value, iteration,
                "raw peak remains below 85% at maximum exposure")

        if iteration == max_iterations:
            break
        plan = policy.plan(current, peaks)
        if plan is None:
            return AutoExposureResult(
                AutoExposureStatus.RESOLUTION_LIMIT, current, peak, max_value, iteration,
                "no remaining exposure tick within the estimated target band")

        try:
            actual, warning = _apply_candidate(apply_exposure, policy, current, plan, cancel)
        except _AdjustmentCancelled as exc:
            return _cancelled(exc.exposure_us, max_value, iteration)
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            error = f"exposure write failed: {message}"
        else:
            if warning:
                return AutoExposureResult(AutoExposureStatus.RESOLUTION_LIMIT, actual, peak,
                                          max_value, iteration, warning)
            if not policy.same_exposure(actual, current, rel_tol=1e-9):
                current = actual
                continue
            error = (f"exposure write made no progress: requested {plan.requested_us:.6g} us, "
                     f"read back {actual:.6g} us")
        return AutoExposureResult(
            AutoExposureStatus.EXPOSURE_WRITE_FAILED, current, peak, max_value, iteration, error)

    return _iteration_limit(apply_exposure, policy, current, peaks, max_value, max_iterations)
