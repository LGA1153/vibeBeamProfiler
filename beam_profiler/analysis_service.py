"""Application-owned analysis, with explicit immutable job/publication contracts."""

from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Callable

import cv2
import numpy as np

from ._camera_base import FrameSnapshot
from .beam_analysis import BeamResult, analyze_adaptive_frame, analyze_frame, attach_profiles
from .measurement_statistics import AveragedBeamStatistics
from .utils import max_value_for_bit_depth


# Synthetic data has a 5-count pedestal and 2-count RMS noise.
DEMO_THRESHOLD = 12.0
_DEMO_INTERVAL = 1 / 30
_CAMERA_INTERVAL = 0.01


@dataclass(frozen=True)
class AnalysisSettings:
    max_width: int = 512
    threshold: float = 0.0
    gaussian: bool = False
    bit_depth: int = 8
    background: np.ndarray | None = None
    adaptive: bool = True


@dataclass(frozen=True)
class AnalysisSnapshot:
    frame_snapshot: FrameSnapshot
    result: BeamResult
    statistics: AveragedBeamStatistics | None
    configuration_token: tuple
    recent_windows: tuple[str, ...] = ()


def _scale_ellipse(major: float, minor: float, theta: float,
                   sx: float, sy: float) -> tuple[float, float, float]:
    """Restore the principal axes of an ellipse on the raw pixel grid."""
    if sx == sy or major == 0:
        return major * sx, minor * sy, theta
    # Squared axis lengths give a covariance matrix up to a common
    # factor, so S C S works for both D4σ diameters and Gaussian radii.
    c, s = math.cos(theta), math.sin(theta)
    gap = (major - minor) * (major + minor)
    xx = sx * sx * (minor * minor + gap * c * c)
    yy = sy * sy * (minor * minor + gap * s * s)
    xy = sx * sy * gap * c * s
    span = math.hypot(xx - yy, 2 * xy)
    longest = math.sqrt((xx + yy + span) / 2)
    # Use the area scale to avoid subtracting nearly equal eigenvalue terms
    # for a narrow spot. Clamp a possible rounding error on a circle.
    shortest = min(longest, sx * sy * major * minor / longest)
    return longest, shortest, math.atan2(2 * xy, xx - yy) / 2


def _restore_geometry(result: BeamResult, sx: float, sy: float, has_signal: bool) -> None:
    """Convert resized Full ROI measurements while retaining legacy placeholders."""
    if has_signal:
        result.centroid_x = (result.centroid_x + .5) * sx - .5
        result.centroid_y = (result.centroid_y + .5) * sy - .5
    else:
        # Both axes of the existing no-signal sentinel use the horizontal scale.
        sy = sx
        result.centroid_x *= sx
        result.centroid_y *= sx
    result.fwhm_x *= sx
    result.fwhm_y *= sy
    result.d4sigma_wx, result.d4sigma_wy, result.d4sigma_theta = _scale_ellipse(
        result.d4sigma_wx, result.d4sigma_wy, result.d4sigma_theta, sx, sy)
    if sx != sy:
        result.ellipticity = result.d4sigma_wy / result.d4sigma_wx if result.d4sigma_wx > 0 else 1.0

    has_fit = result.gauss_r2 > 0 and result.gauss_wx > 0 and result.gauss_wy > 0
    if has_fit:
        result.gauss_cx = (result.gauss_cx + .5) * sx - .5
        result.gauss_cy = (result.gauss_cy + .5) * sy - .5
    else:
        result.gauss_cx *= sx
        result.gauss_cy *= sx

    # Only transform the ellipse for a fit eligible for Gaussian statistics.
    if has_fit and all(math.isfinite(value) for value in (
            result.gauss_wx, result.gauss_wy, result.gauss_theta, result.gauss_r2)):
        result.gauss_wx, result.gauss_wy, result.gauss_theta = _scale_ellipse(
            result.gauss_wx, result.gauss_wy, result.gauss_theta, sx, sy)
    else:
        # Failed fits can contain nonzero moment estimates or placeholder radii.
        result.gauss_wx *= sx
        result.gauss_wy *= sx


def analyze_snapshot(frame_snapshot: FrameSnapshot,
                     settings: AnalysisSettings) -> BeamResult:
    """Analyze raw ROI pixels and report measurements in that same grid."""
    frame = frame_snapshot.frame
    height, width = frame.shape
    if height < 1 or width < 1:
        raise ValueError('Empty camera frame')
    analysis_width = max(1, min(width, settings.max_width))
    analysis_height = max(1, int(height * analysis_width / width))
    dark = settings.background
    if dark is not None and dark.shape != frame.shape:
        raise ValueError('Background geometry does not match current ROI')
    maximum = max_value_for_bit_depth(settings.bit_depth)
    if settings.adaptive:
        result = analyze_adaptive_frame(
            frame, dark, settings.threshold, settings.gaussian, maximum,
            empty_shape=(analysis_height, analysis_width))
        has_signal = result.integration.status != 'empty'
    else:
        small = frame
        if analysis_width != width:
            small = cv2.resize(frame, (analysis_width, analysis_height),
                               interpolation=cv2.INTER_AREA)
            if dark is not None:
                dark = cv2.resize(dark, (analysis_width, analysis_height),
                                  interpolation=cv2.INTER_AREA)
        result = analyze_frame(
            small, dark_frame=dark, threshold=settings.threshold,
            do_gaussian_fit=settings.gaussian, full_resolution_raw_frame=frame,
            raw_adc_max_value=maximum,
        )
        has_signal = bool(np.any(result.frame > 0))
    if analysis_width != width and (not settings.adaptive or not has_signal):
        _restore_geometry(result, width / analysis_width, height / analysis_height, has_signal)
    attach_profiles(result, frame)
    result.frame = frame
    return result


def make_demo_frame() -> np.ndarray:
    """Shared synthetic acquisition, generated once per application tick."""
    timestamp = time.monotonic()
    y, x = np.ogrid[:1024, :1280]
    center_x = 640 + 40 * math.sin(timestamp * 0.5)
    center_y = 512 + 30 * math.cos(timestamp * 0.7)
    sigma_x = 25 + 8 * math.sin(timestamp * 0.3)
    sigma_y = 20 + 6 * math.cos(timestamp * 0.4)
    cosine, sine = math.cos(timestamp * 0.2), math.sin(timestamp * 0.2)
    dx, dy = x - center_x, y - center_y
    exponent = ((cosine * dx - sine * dy) ** 2 / (2 * sigma_x ** 2)
                + (sine * dx + cosine * dy) ** 2 / (2 * sigma_y ** 2))
    # Fill the final frame directly with the pedestal and read noise.
    frame = np.empty(exponent.shape, dtype=np.float32)
    cv2.randn(frame, 5, 2)
    frame += 200 * np.exp(-exponent)
    return np.maximum(frame, 0, out=frame)


def frame_conversion_warning(metadata: dict) -> str:
    if metadata.get('color_converted_to_mono'):
        return ('Color/Bayer converted to mono: sampling and spectral response '
                'may affect measurements; quantitative results are unvalidated.')
    return ''


class AnalysisService:
    """One thread, no page/UI references; session validates every publication."""

    def __init__(self, session, analyzer: Callable = analyze_snapshot):
        self.session = session
        self.analyzer = analyzer
        self._stop = threading.Event()
        self._thread = None
        self._lifecycle_lock = threading.Lock()
        self.error = None
        self._last_acquisition = None
        self._last_token = None
        self.demo_progress: tuple[int, float | None] = (0, None)

    @property
    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lifecycle_lock:
            if self.is_alive:
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name='beam-analysis', daemon=True)
            self._thread.start()

    def stop(self, timeout=3.0):
        with self._lifecycle_lock:
            self._stop.set()
            self.session.wake_worker()
            if self._thread is not None:
                self._thread.join(timeout)
                if self._thread.is_alive():
                    raise RuntimeError('Analysis thread did not stop')
                self._thread = None

    def process_next(self, *, timeout: float = 0.0):
        """Process the latest frame, optionally waiting for a new publication."""
        job = self.session.analysis_job()
        if job is None:
            return False
        manager, configuration_token, settings = job
        if configuration_token[:2] != self._last_acquisition:
            self._last_acquisition, self._last_token = configuration_token[:2], None
        snapshot = None
        try:
            if self.session.demo:
                snapshot = FrameSnapshot(make_demo_frame(), {}, 0,
                                         self.demo_progress[0] + 1, time.monotonic())
                self.demo_progress = snapshot.sequence, snapshot.timestamp
            elif manager is not None:
                snapshot = manager.get_frame_snapshot(self._last_token, timeout=timeout, copy=False)
            # The camera or settings may have changed while waiting. Leave
            # that frame available to the next job with the new settings.
            if snapshot is None or self.session.token != configuration_token:
                return False
            self._last_token = snapshot.token
            result = self.analyzer(snapshot, settings)
            if self.session.publish(configuration_token, snapshot, result):
                self.error = None
                return True
        except Exception as exc:
            if self.session.report_analysis_error(configuration_token, str(exc)):
                if self.error != str(exc):
                    logging.getLogger(__name__).exception(
                        'Analysis failed on frame %s: %s', snapshot.token if snapshot else None, exc)
                self.error = str(exc)
        return False

    def _run(self):
        interval = _DEMO_INTERVAL if self.session.demo else _CAMERA_INTERVAL
        while self.session.wait_for_source(self._stop):
            started = time.monotonic()
            try:
                # The camera condition wakes on publication. Bound the wait
                # so a stalled source cannot delay a switch or shutdown.
                self.process_next(timeout=_CAMERA_INTERVAL)
            except Exception as exc:
                # Invalid transient settings must not kill the service itself.
                if self.error != str(exc):
                    logging.getLogger(__name__).exception('Analysis worker error: %s', exc)
                self.error = str(exc)
                self.session.report_analysis_error(self.session.token, str(exc))
            # Include waiting, generation and analysis in the frame budget.
            remaining = interval - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)
