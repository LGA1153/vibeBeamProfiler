"""Rolling statistics for scalar beam measurements.

The window stores only per-frame scalar values. Image and profile arrays remain
owned by the latest ``BeamResult`` so averaging cannot multiply frame memory
usage.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import threading
from typing import Hashable

from beam_profiler.beam_analysis import BeamResult


MIN_AVERAGE_WINDOW_SIZE = 2
MAX_AVERAGE_WINDOW_SIZE = 1000
DEFAULT_AVERAGE_WINDOW_SIZE = 10


@dataclass(frozen=True)
class _BeamStatisticsSample:
    centroid_x: float
    centroid_y: float
    gauss_wx: float
    gauss_wy: float
    gauss_theta: float
    gauss_r2: float
    d4sigma_wx: float
    d4sigma_wy: float
    d4sigma_theta: float
    fwhm_x: float
    fwhm_y: float
    peak_fluence: float
    total_power: float
    ellipticity: float

    @classmethod
    def from_result(cls, result: BeamResult) -> "_BeamStatisticsSample":
        return cls(
            centroid_x=result.centroid_x,
            centroid_y=result.centroid_y,
            gauss_wx=result.gauss_wx,
            gauss_wy=result.gauss_wy,
            gauss_theta=result.gauss_theta,
            gauss_r2=result.gauss_r2,
            d4sigma_wx=result.d4sigma_wx,
            d4sigma_wy=result.d4sigma_wy,
            d4sigma_theta=result.d4sigma_theta,
            fwhm_x=result.fwhm_x,
            fwhm_y=result.fwhm_y,
            peak_fluence=result.peak_fluence,
            total_power=result.total_power,
            ellipticity=result.ellipticity,
        )

    @property
    def has_valid_gaussian_fit(self) -> bool:
        return (
            self.gauss_r2 > 0.0
            and self.gauss_wx > 0.0
            and self.gauss_wy > 0.0
            and all(math.isfinite(value) for value in (
                self.gauss_wx,
                self.gauss_wy,
                self.gauss_theta,
                self.gauss_r2,
            ))
        )


@dataclass(frozen=True)
class AveragedBeamStatistics:
    """Immutable scalar mean for the current rolling window."""

    sample_count: int
    window_size: int
    gaussian_sample_count: int
    centroid_x: float
    centroid_y: float
    gauss_wx: float
    gauss_wy: float
    gauss_theta: float
    gauss_r2: float
    d4sigma_wx: float
    d4sigma_wy: float
    d4sigma_theta: float
    fwhm_x: float
    fwhm_y: float
    peak_fluence: float
    total_power: float
    ellipticity: float


def _mean(values) -> float:
    values = tuple(values)
    return math.fsum(values) / len(values)


def _mean_axis_angle(samples: tuple[_BeamStatisticsSample, ...],
                     attribute_name: str) -> float:
    """Mean an unoriented axis angle with a period of pi radians."""
    angles = tuple(getattr(sample, attribute_name) for sample in samples)
    sine_sum = math.fsum(math.sin(2.0 * angle) for angle in angles)
    cosine_sum = math.fsum(math.cos(2.0 * angle) for angle in angles)
    if math.hypot(sine_sum, cosine_sum) <= 1e-12:
        return angles[-1]
    return 0.5 * math.atan2(sine_sum, cosine_sum)


class RollingBeamStatistics:
    """Thread-safe, duplicate-resistant rolling mean of beam scalars."""

    def __init__(self, window_size: int = DEFAULT_AVERAGE_WINDOW_SIZE):
        self._lock = threading.Lock()
        self._window_size = self._validate_window_size(window_size)
        self._entries: deque[
            tuple[Hashable, _BeamStatisticsSample]
        ] = deque()
        self._sample_keys: set[Hashable] = set()

    @staticmethod
    def _validate_window_size(window_size: int) -> int:
        size = int(window_size)
        if not MIN_AVERAGE_WINDOW_SIZE <= size <= MAX_AVERAGE_WINDOW_SIZE:
            raise ValueError(
                f"average window must be between "
                f"{MIN_AVERAGE_WINDOW_SIZE} and {MAX_AVERAGE_WINDOW_SIZE}"
            )
        return size

    @property
    def window_size(self) -> int:
        with self._lock:
            return self._window_size

    def set_window_size(self, window_size: int) -> None:
        size = self._validate_window_size(window_size)
        with self._lock:
            if size == self._window_size:
                return
            self._window_size = size
            self._clear_locked()

    def reset(self) -> None:
        with self._lock:
            self._clear_locked()

    def _clear_locked(self) -> None:
        self._entries.clear()
        self._sample_keys.clear()

    def add(self, sample_key: Hashable,
            result: BeamResult) -> AveragedBeamStatistics | None:
        """Add one unique analyzed frame and return the updated snapshot."""
        sample = _BeamStatisticsSample.from_result(result)
        with self._lock:
            if sample_key in self._sample_keys:
                return self._snapshot_locked()
            if len(self._entries) == self._window_size:
                expired_key, _ = self._entries.popleft()
                self._sample_keys.remove(expired_key)
            self._entries.append((sample_key, sample))
            self._sample_keys.add(sample_key)
            return self._snapshot_locked()

    def snapshot(self) -> AveragedBeamStatistics | None:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> AveragedBeamStatistics | None:
        if not self._entries:
            return None

        samples = tuple(sample for _, sample in self._entries)
        gaussian_samples = tuple(
            sample for sample in samples if sample.has_valid_gaussian_fit
        )
        if gaussian_samples:
            gauss_wx = _mean(sample.gauss_wx for sample in gaussian_samples)
            gauss_wy = _mean(sample.gauss_wy for sample in gaussian_samples)
            gauss_theta = _mean_axis_angle(
                gaussian_samples, "gauss_theta"
            )
            gauss_r2 = _mean(sample.gauss_r2 for sample in gaussian_samples)
        else:
            gauss_wx = gauss_wy = gauss_theta = gauss_r2 = 0.0

        return AveragedBeamStatistics(
            sample_count=len(samples),
            window_size=self._window_size,
            gaussian_sample_count=len(gaussian_samples),
            centroid_x=_mean(sample.centroid_x for sample in samples),
            centroid_y=_mean(sample.centroid_y for sample in samples),
            gauss_wx=gauss_wx,
            gauss_wy=gauss_wy,
            gauss_theta=gauss_theta,
            gauss_r2=gauss_r2,
            d4sigma_wx=_mean(sample.d4sigma_wx for sample in samples),
            d4sigma_wy=_mean(sample.d4sigma_wy for sample in samples),
            d4sigma_theta=_mean_axis_angle(samples, "d4sigma_theta"),
            fwhm_x=_mean(sample.fwhm_x for sample in samples),
            fwhm_y=_mean(sample.fwhm_y for sample in samples),
            peak_fluence=_mean(sample.peak_fluence for sample in samples),
            total_power=_mean(sample.total_power for sample in samples),
            ellipticity=_mean(sample.ellipticity for sample in samples),
        )


def apply_averaged_statistics(
        live_result: BeamResult,
        statistics: AveragedBeamStatistics) -> BeamResult:
    """Return a presentation result with averaged scalars and live arrays."""
    return replace(
        live_result,
        centroid_x=statistics.centroid_x,
        centroid_y=statistics.centroid_y,
        gauss_wx=statistics.gauss_wx,
        gauss_wy=statistics.gauss_wy,
        gauss_theta=statistics.gauss_theta,
        gauss_r2=statistics.gauss_r2,
        d4sigma_wx=statistics.d4sigma_wx,
        d4sigma_wy=statistics.d4sigma_wy,
        d4sigma_theta=statistics.d4sigma_theta,
        fwhm_x=statistics.fwhm_x,
        fwhm_y=statistics.fwhm_y,
        peak_fluence=statistics.peak_fluence,
        total_power=statistics.total_power,
        ellipticity=statistics.ellipticity,
    )
