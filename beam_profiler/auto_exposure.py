"""SDK-independent automatic-exposure control.

The controller operates on full-resolution raw ADC frames. Camera backends own
stream transitions and SDK calls; this module owns convergence, retry, limit,
rollback, and result semantics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np


class AutoExposureStatus(str, Enum):
    """Terminal state of one automatic-exposure operation."""

    CONVERGED = "converged"
    NO_SIGNAL = "no_signal"
    TOO_BRIGHT_AT_MINIMUM = "too_bright_at_minimum"
    TOO_DIM_AT_MAXIMUM = "too_dim_at_maximum"
    CAPTURE_FAILED = "capture_failed"
    EXPOSURE_WRITE_FAILED = "exposure_write_failed"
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


@dataclass(frozen=True)
class _MeasuredExposure:
    exposure_us: float
    peak_value: float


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
) -> tuple[np.ndarray | None, str]:
    timeout_ms = auto_exposure_timeout_ms(exposure_us)
    errors: list[str] = []
    for attempt in range(1, capture_attempts + 1):
        try:
            frame = capture_frame(exposure_us, timeout_ms)
            if frame is None:
                raise RuntimeError("camera returned no frame")
            if frame.size == 0:
                raise RuntimeError("camera returned an empty frame")
            return frame, ""
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            errors.append(f"attempt {attempt}/{capture_attempts}: {message}")
    return None, "; ".join(errors)


def _restore_original_exposure(
    apply_exposure: ApplyExposure,
    original_exposure_us: float,
    current_exposure_us: float,
) -> tuple[float, str]:
    if math.isclose(
        current_exposure_us,
        original_exposure_us,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        return current_exposure_us, ""
    try:
        restored = float(apply_exposure(original_exposure_us))
        return restored, ""
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        return current_exposure_us, f"restore failed: {message}"


def _write_failure_result(
    *,
    apply_exposure: ApplyExposure,
    original_exposure_us: float,
    current_exposure_us: float,
    max_value: float,
    iterations: int,
    peak_value: float | None,
    detail: str,
) -> AutoExposureResult:
    final_exposure, restore_error = _restore_original_exposure(
        apply_exposure,
        original_exposure_us,
        current_exposure_us,
    )
    if restore_error:
        detail = f"{detail}; {restore_error}"
    return AutoExposureResult(
        status=AutoExposureStatus.EXPOSURE_WRITE_FAILED,
        exposure_us=final_exposure,
        peak_value=peak_value,
        max_value=max_value,
        iterations=iterations,
        detail=detail,
    )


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
) -> AutoExposureResult:
    """Run automatic exposure using verified raw-frame peak measurements."""

    if max_value <= 0:
        raise ValueError("max_value must be positive")
    if not 0 < success_min_fraction <= target_fraction <= success_max_fraction < 1:
        raise ValueError("invalid automatic-exposure target band")
    if not success_max_fraction < saturation_fraction <= 1:
        raise ValueError("invalid saturation threshold")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    if capture_attempts < 1:
        raise ValueError("capture_attempts must be at least 1")

    exp_min, exp_max = sorted(float(value) for value in exposure_limits)
    original_exposure = min(
        exp_max,
        max(exp_min, float(initial_exposure_us)),
    )
    current_exposure = original_exposure
    target_value = target_fraction * max_value
    success_min_value = success_min_fraction * max_value
    success_max_value = success_max_fraction * max_value
    saturation_value = saturation_fraction * max_value
    measured: list[_MeasuredExposure] = []

    for iteration in range(1, max_iterations + 1):
        frame, capture_error = _capture_with_retries(
            capture_frame,
            current_exposure,
            capture_attempts,
        )
        if frame is None:
            final_exposure, restore_error = _restore_original_exposure(
                apply_exposure,
                original_exposure,
                current_exposure,
            )
            detail = capture_error
            if restore_error:
                detail = f"{detail}; {restore_error}"
            return AutoExposureResult(
                status=AutoExposureStatus.CAPTURE_FAILED,
                exposure_us=final_exposure,
                peak_value=None,
                max_value=max_value,
                iterations=iteration,
                detail=detail,
            )

        peak_value = float(np.max(frame))
        measured.append(_MeasuredExposure(current_exposure, peak_value))

        if success_min_value <= peak_value <= success_max_value:
            return AutoExposureResult(
                status=AutoExposureStatus.CONVERGED,
                exposure_us=current_exposure,
                peak_value=peak_value,
                max_value=max_value,
                iterations=iteration,
            )

        at_minimum = math.isclose(
            current_exposure,
            exp_min,
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
        at_maximum = math.isclose(
            current_exposure,
            exp_max,
            rel_tol=1e-6,
            abs_tol=1e-6,
        )

        if at_minimum and peak_value > success_max_value:
            return AutoExposureResult(
                status=AutoExposureStatus.TOO_BRIGHT_AT_MINIMUM,
                exposure_us=current_exposure,
                peak_value=peak_value,
                max_value=max_value,
                iterations=iteration,
                detail="raw peak remains above 95% at minimum exposure",
            )

        if at_maximum and peak_value < success_min_value:
            median_value = float(np.median(frame))
            no_signal_threshold = (20.0 / 255.0) * max_value
            no_signal = (
                peak_value < no_signal_threshold
                or peak_value < 3.0 * median_value
            )
            if no_signal:
                final_exposure, restore_error = _restore_original_exposure(
                    apply_exposure,
                    original_exposure,
                    current_exposure,
                )
                if restore_error:
                    return AutoExposureResult(
                        status=AutoExposureStatus.EXPOSURE_WRITE_FAILED,
                        exposure_us=final_exposure,
                        peak_value=peak_value,
                        max_value=max_value,
                        iterations=iteration,
                        detail=f"no signal detected; {restore_error}",
                    )
                return AutoExposureResult(
                    status=AutoExposureStatus.NO_SIGNAL,
                    exposure_us=final_exposure,
                    peak_value=peak_value,
                    max_value=max_value,
                    iterations=iteration,
                    detail="no meaningful signal at maximum exposure",
                )
            return AutoExposureResult(
                status=AutoExposureStatus.TOO_DIM_AT_MAXIMUM,
                exposure_us=current_exposure,
                peak_value=peak_value,
                max_value=max_value,
                iterations=iteration,
                detail="raw peak remains below 85% at maximum exposure",
            )

        if iteration == max_iterations:
            break

        if peak_value >= saturation_value:
            requested_exposure = current_exposure * 0.25
        else:
            peak_safe = max(peak_value, 1.0)
            requested_exposure = current_exposure * target_value / peak_safe
            requested_exposure = min(
                requested_exposure,
                current_exposure * 50.0,
            )
        requested_exposure = min(
            exp_max,
            max(exp_min, requested_exposure),
        )

        try:
            applied_exposure = float(apply_exposure(requested_exposure))
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            return _write_failure_result(
                apply_exposure=apply_exposure,
                original_exposure_us=original_exposure,
                current_exposure_us=current_exposure,
                max_value=max_value,
                iterations=iteration,
                peak_value=peak_value,
                detail=f"exposure write failed: {message}",
            )

        if math.isclose(
            applied_exposure,
            current_exposure,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            return _write_failure_result(
                apply_exposure=apply_exposure,
                original_exposure_us=original_exposure,
                current_exposure_us=current_exposure,
                max_value=max_value,
                iterations=iteration,
                peak_value=peak_value,
                detail=(
                    "exposure write made no progress: "
                    f"requested {requested_exposure:.6g} us, "
                    f"read back {applied_exposure:.6g} us"
                ),
            )
        current_exposure = min(exp_max, max(exp_min, applied_exposure))

    best = min(
        measured,
        key=lambda sample: (
            abs(sample.peak_value / max_value - target_fraction),
            sample.exposure_us,
        ),
    )
    if not math.isclose(
        current_exposure,
        best.exposure_us,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        try:
            current_exposure = float(apply_exposure(best.exposure_us))
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            return _write_failure_result(
                apply_exposure=apply_exposure,
                original_exposure_us=original_exposure,
                current_exposure_us=current_exposure,
                max_value=max_value,
                iterations=max_iterations,
                peak_value=best.peak_value,
                detail=f"failed to restore best measured exposure: {message}",
            )

    return AutoExposureResult(
        status=AutoExposureStatus.ITERATION_LIMIT,
        exposure_us=current_exposure,
        peak_value=best.peak_value,
        max_value=max_value,
        iterations=max_iterations,
        detail="automatic exposure reached the iteration limit",
    )
