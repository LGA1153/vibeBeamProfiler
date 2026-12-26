"""Application state ownership and camera-operation coordination, independent of UI."""

import asyncio
from collections import deque
from dataclasses import dataclass
import math
import threading

import numpy as np

from ._camera_base import CameraStopError
from .analysis_service import AnalysisService, AnalysisSettings, AnalysisSnapshot
from .measurement_statistics import RollingBeamStatistics
from .utils import max_value_for_bit_depth


@dataclass(frozen=True)
class BackgroundSnapshot:
    frame: np.ndarray
    camera_identity: str | None
    roi: tuple[int, int, int, int]
    pixel_format: str | None
    exposure_us: float | None
    gain: float | None
    readout: str

    def for_roi(self, camera_identity, roi):
        if camera_identity != self.camera_identity:
            return None
        x, y, width, height = roi
        bx, by, bw, bh = self.roi
        dx, dy = x - bx, y - by
        if dx < 0 or dy < 0 or dx + width > bw or dy + height > bh:
            return None
        return self.frame[dy:dy + height, dx:dx + width]


def read_camera_configuration(manager):
    """Blocking full readback; callers retain operation ownership throughout."""
    status = manager.get_status()
    if not status.width or not status.height or not status.pixel_format:
        raise RuntimeError('Camera configuration readback is incomplete')
    return {
        'manager': manager, 'status': status, 'roi': manager.get_roi(),
        'formats': manager.get_supported_pixel_formats(),
        'readout_configs': manager.get_supported_readout_configs(),
        'current_readout': manager.get_readout_config(),
        'exposure_limits': manager.get_exposure_limits(),
        'gain_info': manager.get_gain_info(),
        'reference_compatible': True, 'background_compatible': True, 'warnings': [],
    }


class _CameraOperation:
    """Event-loop lock plus analysis invalidation and actual state readback."""

    def __init__(self, session):
        self.session = session
        self._lock = asyncio.Lock()

    def locked(self):
        return self._lock.locked()

    async def __aenter__(self):
        await self._lock.acquire()
        self.session.invalidate()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        try:
            manager = self.session.state.get('mgr')
            if manager is not None:
                if isinstance(exc, CameraStopError):
                    self.session.retain_failed_stop(manager, exc)
                else:
                    try:
                        configuration = await self.session.run_io(
                            read_camera_configuration, manager)
                        if exc is not None:
                            status = configuration['status']
                            actual_roi = (status.offset_x, status.offset_y, status.width, status.height)
                            if self.session.state.get('_roi') != actual_roi:
                                self.session.state['_snap'] = None
                        self.session.apply_readback(configuration)
                    except Exception as read_error:
                        self.session.state['connection_state'] = 'disconnected'
                        self.session.state['connection_error'] = str(read_error)
                        self.session.state['status_text'] = (
                            'Camera state unavailable; reconnect. See terminal.')
                        print(f'[camera] readback failed: {read_error}', flush=True)
            self.session.invalidate()
        finally:
            self._lock.release()


class CameraSessionController:
    """Own shared measurement state; legacy dict keys remain UI adapters only."""

    def __init__(self, state):
        self.state = state
        self.lock = threading.RLock()
        self.measurement_generation = 0
        self.background_generation = 0
        self.retained_manager = None
        self.notifications = deque(maxlen=100)
        self.notification_sequence = 0
        self.operation_lock = _CameraOperation(self)
        self.statistics = state.setdefault('_average_statistics', RollingBeamStatistics(
            state.get('average_window_size', 10)))
        self.analysis = AnalysisService(self)
        state['_camera_operation_lock'] = self.operation_lock
        state.setdefault('_running', True)
        state.setdefault('_analysis_snapshot', None)
        state.setdefault('_analysis_error', None)
        state.setdefault('_background_snapshot', None)

    def configuration_token(self):
        state = self.state
        return (
            self.measurement_generation, state.get('mgr'),
            state.get('_current_device_id'), tuple(state.get('_roi') or ()),
            state.get('max_analysis_width', 512), state.get('threshold', 0.0),
            state.get('do_gaussian', False), state.get('_bit_depth', 8),
            id(state.get('dark_frame')), state.get('exposure_us'),
            state.get('gain_db'), state.get('_pixel_format'),
            repr(state.get('_readout_config')), state.get('average_enabled', False),
            state.get('average_window_size', 10),
            state.get('_average_reset_generation', 0),
            state.get('connection_state'),
        )

    async def run_io(self, callback, *args, **kwargs):
        """Keep the operation owner until an uncancellable native call completes.

        Cancelling the Python await does not cancel an SDK call. Defer cancellation
        here so its returned manager/result is still adopted and can be closed.
        Explicit operation generations decide whether that result is still usable.
        """
        task = asyncio.create_task(asyncio.to_thread(callback, *args, **kwargs))
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                print('[camera] waiting for native operation before releasing ownership', flush=True)

    def invalidate(self):
        with self.lock:
            self.measurement_generation += 1
            self.statistics.reset()
            self.state['_average_reset_generation'] = (
                self.state.get('_average_reset_generation', 0) + 1)
            self.state['_analysis_snapshot'] = None
            self.state['_latest_result'] = None
            self.state['_latest_frame'] = None
            self.state['_average_snapshot'] = None

    def notify(self, message, kind='info'):
        with self.lock:
            self.notification_sequence += 1
            self.notifications.append((self.notification_sequence, message, kind))

    def set_pixel_pitch(self, value):
        if value is not None and not valid_pixel_pitch(value):
            raise ValueError('Pixel size must be a finite positive value')
        value = float(value) if value is not None else None
        self.state['pixel_size_um'] = value
        identity = self.state.get('_current_device_id')
        if identity:
            self.state.setdefault('_pixel_pitches_by_identity', {})[identity] = value
        if value is None:
            self.state['display_unit'] = 'px'

    def set_display_unit(self, unit):
        if unit not in ('px', 'um', 'mm'):
            raise ValueError('Unknown display unit')
        if unit != 'px' and not valid_pixel_pitch(self.state.get('pixel_size_um')):
            raise ValueError('Enter a verified pixel size before selecting physical units')
        self.state['display_unit'] = unit

    def set_threshold(self, value: float | None) -> None:
        """Apply an absolute ADC threshold against the current camera range."""
        with self.lock:
            if value is None or not math.isfinite(value):
                return
            depth = self.state.get('_bit_depth') or 8
            maximum = max_value_for_bit_depth(depth)
            self.state['_thresh_max'] = maximum
            threshold = min(max(0.0, value), maximum)
            if threshold == self.state.get('threshold'):
                return
            self.state['threshold'] = threshold
            self.invalidate()
            if value > maximum:
                self.notify(
                    f'Threshold reduced from {value:g} to {maximum} ADC ({depth}-bit maximum).',
                    'warning',
                )

    def apply_connection(self, device, configuration, snapshot, known_pitches,
                         *, camera_changed=False, restored_from_cache=False):
        """Apply connection state without retaining or invoking any page controls."""
        with self.lock:
            state = self.state
            status = configuration['status']
            if (snapshot and not camera_changed and not restored_from_cache
                    and device.stable_id and device.stable_id == state.get('_current_device_id')
                    and snapshot.get('stable_id') == device.stable_id):
                # Clr and reference edits remain available while a same-device
                # open is in flight. Apply them before the compatibility checks.
                reference = state.get('_snap')
                snapshot = dict(snapshot, snap=dict(reference) if reference else None)
                if state.get('dark_frame') is None:
                    snapshot.update(dark_frame=None, background_snapshot=None,
                                    background_stale_reasons=[], background_restored_from_cache=False)
            state.update(mgr=configuration['manager'], camera_index=device.index,
                         backend=device.backend, _current_device_id=device.stable_id,
                         _current_device_info=device)
            state['_roi'] = (status.offset_x, status.offset_y, status.width, status.height)
            cleared, restored = [], []
            if snapshot and configuration['background_compatible']:
                state['dark_frame'] = snapshot.get('dark_frame')
                state['_background_snapshot'] = snapshot.get('background_snapshot')
                state['_background_stale_reasons'] = list(snapshot.get('background_stale_reasons', []))
                state['_background_restored_from_cache'] = bool(
                    state['dark_frame'] is not None and (restored_from_cache
                    or snapshot.get('background_restored_from_cache', False)))
                if restored_from_cache and state['dark_frame'] is not None:
                    restored.append('background')
            else:
                state['dark_frame'] = None
                state['_background_snapshot'] = None
                state['_background_stale_reasons'] = []
                state['_background_restored_from_cache'] = False
                if snapshot and snapshot.get('dark_frame') is not None:
                    cleared.append('background')
            if snapshot and configuration['reference_compatible']:
                state['_snap'] = snapshot.get('snap')
                if restored_from_cache and state['_snap'] is not None:
                    restored.append('alignment reference')
            else:
                state['_snap'] = None
                if snapshot and snapshot.get('snap') is not None:
                    cleared.append('alignment reference')
            if camera_changed or not snapshot:
                pitches = state.setdefault('_pixel_pitches_by_identity', {})
                pitch = pitches.get(device.stable_id, known_pitches.get(status.device_model))
                state['pixel_size_um'] = pitch
                state['display_unit'] = 'um' if valid_pixel_pitch(pitch) else 'px'
            self.apply_readback(configuration)
            state['_initialized'] = True
            state['sensor_label'] = f'Sensor: {status.sensor_width}x{status.sensor_height}'
            state['_cursor_frame_pixel'] = None
            state['_cursor_display_geometry'] = None
            self.invalidate()
            return cleared, restored

    def make_background_snapshot(self, frame):
        state = self.state
        roi = state.get('_roi') or (0, 0, frame.shape[1], frame.shape[0])
        return BackgroundSnapshot(
            frame, state.get('_current_device_id'), tuple(roi),
            state.get('_pixel_format'), state.get('exposure_us'),
            state.get('gain_db'), repr(state.get('_readout_config')),
        )

    def background_for_analysis(self):
        state = self.state
        dark = state.get('dark_frame')
        if dark is None:
            return None
        record = state.get('_background_snapshot')
        if record is None or record.frame is not dark:
            # Migrate an existing in-memory capture once, before further changes.
            record = self.make_background_snapshot(dark)
            state['_background_snapshot'] = record
        roi = tuple(state.get('_roi') or record.roi)
        matched = record.for_roi(state.get('_current_device_id'), roi)
        incompatible = matched is None
        if incompatible != state.get('_background_geometry_error', False):
            state['_background_geometry_error'] = incompatible
            state['_bg_status_dirty'] = True
        return matched

    def analysis_job(self):
        with self.lock:
            if self.operation_lock.locked() or self.retained_manager is not None:
                return None
            manager = self.state.get('mgr')
            if not self.state.get('demo') and (
                manager is None or self.state.get('connection_state') != 'connected'
            ):
                return None
            settings = AnalysisSettings(
                max_width=int(self.state.get('max_analysis_width', 512)),
                threshold=float(self.state.get('threshold', 0.0)),
                gaussian=bool(self.state.get('do_gaussian', False)),
                bit_depth=int(self.state.get('_bit_depth') or 8),
                background=self.background_for_analysis(),
            )
            return manager, self.configuration_token(), settings

    def publish(self, token, frame_snapshot, result):
        with self.lock:
            if self.operation_lock.locked() or token != self.configuration_token():
                return False
            average = None
            if self.state.get('average_enabled'):
                size = self.state.get('average_window_size', 10)
                if self.statistics.window_size != size:
                    self.statistics.set_window_size(size)
                average = self.statistics.add(
                    (self.state.get('mgr'), frame_snapshot.token), result)
            snapshot = AnalysisSnapshot(frame_snapshot, result, average, token)
            self.state['_analysis_snapshot'] = snapshot
            self.state['_latest_result'] = result
            self.state['_latest_frame'] = frame_snapshot.frame
            self.state['_average_snapshot'] = average
            self.state['_analysis_error'] = None
            self.state['_frame_count'] = self.state.get('_frame_count', 0) + 1
            return True

    def latest_analysis(self):
        with self.lock:
            snapshot = self.state.get('_analysis_snapshot')
            if (snapshot is None or self.operation_lock.locked()
                    or snapshot.configuration_token != self.configuration_token()):
                return None
            return snapshot

    def report_analysis_error(self, token, error):
        with self.lock:
            if token != self.configuration_token() or self.operation_lock.locked():
                return False
            self.state['_analysis_snapshot'] = None
            self.state['_latest_result'] = None
            self.state['_analysis_error'] = error
            return True

    def clear_background(self):
        with self.lock:
            self.background_generation += 1
            self.state['dark_frame'] = None
            self.state['_background_snapshot'] = None
            self.state['_background_geometry_error'] = False
            self.state['_background_restored_from_cache'] = False
            self.state['_background_stale_reasons'] = []
            self.state['_bg_status_dirty'] = True
            self.invalidate()

    async def capture_background(self):
        manager = self.state.get('mgr')
        if manager is None or self.state.get('demo'):
            return False
        generation = self.background_generation
        async with self.operation_lock:
            if manager is not self.state.get('mgr') or generation != self.background_generation:
                return False
            token = self.configuration_token()
            frame = await self.run_io(manager.capture_dark_frame, 10)
            with self.lock:
                if (frame is None or token != self.configuration_token()
                        or generation != self.background_generation):
                    return False
                self.state['dark_frame'] = frame
                self.state['_background_snapshot'] = self.make_background_snapshot(frame)
                self.state['_background_stale_reasons'] = []
                self.state['_background_geometry_error'] = False
                self.state['_background_restored_from_cache'] = False
                self.state['_bg_status_dirty'] = True
                return True

    def apply_readback(self, configuration):
        with self.lock:
            state = self.state
            status = configuration['status']
            # Capture legacy provenance BEFORE replacing the ROI/settings.
            self.background_for_analysis()
            record = state.get('_background_snapshot')
            for key, new, reason, captured in (
                ('exposure_us', status.exposure_us, 'exposure change', 'exposure_us'),
                # The legacy state key holds the backend's native control value.
                ('gain_db', status.gain_value, 'gain change', 'gain'),
                ('_pixel_format', status.pixel_format, 'pixel format change', 'pixel_format'),
                ('_readout_config', configuration['current_readout'], 'readout change', 'readout'),
            ):
                comparison = repr(new) if captured == 'readout' else new
                if record is not None and getattr(record, captured) != comparison:
                    reasons = state.setdefault('_background_stale_reasons', [])
                    if reason not in reasons:
                        reasons.append(reason)
                    state['_bg_status_dirty'] = True
                state[key] = new
            state['_roi'] = (status.offset_x, status.offset_y, status.width, status.height)
            state['_bit_depth'] = (
                status.bit_depth or (configuration['current_readout'] or {}).get('bit_depth') or 8
            )
            # Clamp before analysis can resume, including partial writes and camera switches.
            self.set_threshold(state.get('threshold', 0.0))
            state['_sensor_size'] = (status.sensor_width or status.width,
                                     status.sensor_height or status.height)
            state['_camera_profile'] = {
                'roi': state['_roi'], 'pixel_format': status.pixel_format,
                'bit_depth': state['_bit_depth'],
                'readout_config': configuration['current_readout'],
            }
            state['_hardware_configuration'] = configuration
            state['_hardware_revision'] = state.get('_hardware_revision', 0) + 1
            self.background_for_analysis()

    def retain_failed_stop(self, manager, error):
        self.retained_manager = manager
        self.state['connection_state'] = 'disconnected'
        self.state['connection_error'] = str(error)
        self.state['status_text'] = 'Camera stop failed; retry Reconnect. See terminal.'
        self.invalidate()

    async def open_for_reconnect(self, generation: int, open_camera, device, snapshot):
        """Own the transition until the new handle is ready or confirmed closed.

        Manual selection and shutdown may supersede a blocked SDK call. Neither
        may acquire the camera lock before the discarded handle has been closed.
        The caller must adopt a returned configuration before its next await.
        """
        async with self.operation_lock:
            if generation != self.state['_recovery_generation']:
                return None
            manager = self.state.get('mgr')
            if manager is not None or self.retained_manager is not None:
                self.state['mgr'] = None
                await self.run_io(self.close_camera, manager)
                if generation != self.state['_recovery_generation']:
                    return None
            result = await self.run_io(open_camera, device, snapshot)
            if generation != self.state['_recovery_generation']:
                await self.run_io(self.close_camera, result['manager'])
                return None
            return result

    def close_camera(self, manager):
        """Blocking; failed close keeps a strong reference and blocks new opens."""
        manager = self.retained_manager or manager
        if manager is None:
            return
        try:
            manager.stop_streaming()
            manager.close()
        except Exception as exc:
            self.retain_failed_stop(manager, exc)
            raise CameraStopError(str(exc)) from exc
        self.retained_manager = None


def get_camera_session(state):
    session = state.get('_camera_session')
    if session is None:
        session = CameraSessionController(state)
        state['_camera_session'] = session
    return session


def valid_pixel_pitch(value):
    try:
        return value is not None and math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False
