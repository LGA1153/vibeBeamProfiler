"""Single analysis source and publication boundary shared by all camera sessions."""

from collections import deque
from dataclasses import replace
import math
import threading
import time

from .analysis_service import DEMO_THRESHOLD, AnalysisService, AnalysisSettings, AnalysisSnapshot
from .application_state import AnalysisOptions, CameraSession
from .measurement_statistics import RollingBeamStatistics
from .utils import max_value_for_bit_depth


class Measurements:
    def __init__(self, demo: bool = False):
        self.demo = demo
        self._condition = threading.Condition()
        self._ready = demo
        self.active: CameraSession | None = None
        self.options = AnalysisOptions(threshold=DEMO_THRESHOLD if demo else 0.0)
        self.statistics = RollingBeamStatistics(self.options.window_size)
        self._recent_windows = deque(maxlen=30)
        self.analysis = AnalysisService(self)
        self._snapshot: AnalysisSnapshot | None = None
        self._result_count = 0
        self._published_at: float | None = None
        self.error = ''
        self._acquisition = 0
        self._version = 0

    def wait_for_source(self, stop: threading.Event) -> bool:
        with self._condition:
            self._condition.wait_for(lambda: self._ready or stop.is_set())
            return not stop.is_set()

    def wake_worker(self) -> None:
        with self._condition:
            self._condition.notify_all()

    @property
    def token(self) -> tuple[int, int, int]:
        return (self.active.number if self.active else 0, self._acquisition, self._version)

    @property
    def bit_depth(self) -> int:
        return self.active.config.bit_depth if self.active else 8

    def invalidate(self) -> None:
        with self._condition:
            self._version += 1
            self.statistics.reset()
            self._recent_windows.clear()
            self._snapshot = None
            self.error = ''

    def select(self, source: CameraSession | None) -> str:
        """Change source only at confirmed stream boundaries."""
        with self._condition:
            self._ready = False
            self._acquisition += 1
            self.active = source
            self.invalidate()
            if source is None:
                return ''
            return self.resume()

    def pause(self) -> None:
        with self._condition:
            self._ready = False
            self.invalidate()

    def resume(self) -> str:
        with self._condition:
            warning = self.configure(threshold=self.options.threshold)
            self._ready = True
            self._condition.notify_all()
            return warning

    def configure(self, **changes) -> str:
        with self._condition:
            options = replace(self.options, **changes)
            if not math.isfinite(options.threshold) or options.max_width < 1:
                raise ValueError('Invalid analysis settings')
            warning = ''
            # A stopped or disconnected camera supplies no ADC range. Keep the
            # absolute threshold until the next active source is known.
            maximum = (max_value_for_bit_depth(self.bit_depth)
                       if self.demo or self.active else math.inf)
            if options.threshold > maximum:
                warning = (f'Threshold reduced from {options.threshold:g} to {maximum} ADC '
                           f'({self.bit_depth}-bit maximum).')
            options = replace(options, threshold=min(max(options.threshold, 0), maximum))
            if options != self.options:
                self.statistics.set_window_size(options.window_size)
                self.options = options
                self.invalidate()
            return warning

    def analysis_job(self):
        with self._condition:
            if not self._ready:
                return None
            active, options = self.active, self.options
            settings = AnalysisSettings(
                max_width=options.max_width, threshold=options.threshold,
                gaussian=options.gaussian, bit_depth=self.bit_depth,
                background=active.dark_frame if active else None,
                adaptive=options.adaptive,
            )
            return active.manager if active else None, self.token, settings

    def publish(self, token, frame_snapshot, result) -> bool:
        with self._condition:
            if not self._ready or token != self.token:
                return False
            average = None
            if self.options.average:
                average = (self.statistics.add(frame_snapshot.token, result)
                           if result.integration.accepted else self.statistics.snapshot())
            if self.options.adaptive:
                self._recent_windows.append(result.integration.status)
            self._snapshot = AnalysisSnapshot(frame_snapshot, result, average, token,
                                              tuple(self._recent_windows))
            self._result_count += 1
            self._published_at = time.monotonic()
            self.error = ''
            return True

    def latest_analysis(self) -> AnalysisSnapshot | None:
        with self._condition:
            return self._snapshot

    @property
    def result_progress(self) -> tuple[int, float | None]:
        """Count accepted results only. Invalidated results have no live timestamp."""
        with self._condition:
            return self._result_count, self._published_at if self._snapshot is not None else None

    def report_analysis_error(self, token, error) -> bool:
        with self._condition:
            if token != self.token or not self._ready:
                return False
            self._snapshot = None
            self.error = error
            return True
