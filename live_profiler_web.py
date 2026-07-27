#!/usr/bin/env python3
"""Laser Beam Profiler — NiceGUI-based GUI.

Browser-based, Python-only UI. No HTML/JS required.

Usage:
  python live_profiler_web.py              # connect first camera
  python live_profiler_web.py --camera 3   # specific camera index
  python live_profiler_web.py --demo       # synthetic data, no camera needed
  python live_profiler_web.py --port 8090  # use a specific server port
  python live_profiler_web.py --native     # desktop window instead of browser
"""

import sys, os, time, math, asyncio, atexit, argparse, socket
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from beam_profiler.camera import (
    AutoExposureResult,
    AutoExposureStatus,
    enumerate_all_devices_with_errors,
    get_camera_class,
    available_backends,
)
from beam_profiler.beam_analysis import BeamResult, analyze_frame
from beam_profiler.measurement_statistics import (
    DEFAULT_AVERAGE_WINDOW_SIZE,
    MAX_AVERAGE_WINDOW_SIZE,
    MIN_AVERAGE_WINDOW_SIZE,
    RollingBeamStatistics,
    apply_averaged_statistics,
)
from beam_profiler.utils import max_value_for_bit_depth

# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

COLORMAPS = ['inferno', 'viridis', 'plasma', 'magma', 'gray', 'hot', 'jet']
_CM_CACHE = {}

PROJECT_ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_ROOT / 'runtime'
CAMERA_CONFIG_FILENAME = 'camera_config.cfg'

# Camera model → pixel size (µm).  Models not listed here default to 2.4 µm
# and the user must set the correct value in Settings.
PIXEL_SIZE_UM = {
    # Hikvision
    'MV-CS200-10UM': 2.4,
    # Teledyne Photometrics
    'Prime 95B': 11.0,
    'Prime BSI': 6.5,
}

RECONNECT_ATTEMPT_DELAYS = (0.0, 5.0, 15.0, 30.0, 60.0)
_DEFAULT_WEB_PORT = 8080
_WEB_PORT_SCAN_LIMIT = 100


def auto_exposure_notification(
    result: AutoExposureResult,
) -> tuple[str, str]:
    """Return a short UI message and NiceGUI notification type."""

    exposure_text = f"{result.exposure_us:.0f} us"
    peak_fraction = result.peak_fraction
    peak_text = (
        f", peak {100.0 * peak_fraction:.1f}%"
        if peak_fraction is not None
        else ""
    )
    if result.status is AutoExposureStatus.CONVERGED:
        return (
            f"Auto exposure: {exposure_text}{peak_text}",
            "positive",
        )
    if result.status is AutoExposureStatus.NO_SIGNAL:
        return (
            f"Auto exposure: no signal; restored {exposure_text}",
            "warning",
        )
    if result.status is AutoExposureStatus.TOO_BRIGHT_AT_MINIMUM:
        return (
            f"Auto exposure: still too bright at minimum {exposure_text}",
            "warning",
        )
    if result.status is AutoExposureStatus.TOO_DIM_AT_MAXIMUM:
        return (
            f"Auto exposure: target not reached at maximum {exposure_text}",
            "warning",
        )
    if result.status is AutoExposureStatus.ITERATION_LIMIT:
        return (
            f"Auto exposure: did not converge; using {exposure_text}",
            "warning",
        )
    return (
        f"Auto exposure failed; exposure is {exposure_text}",
        "negative",
    )


def image_axis_angle_degrees(theta_radians: float) -> float:
    """Return an image-space axis angle in degrees, normalized to [0, 180)."""
    angle_degrees = math.degrees(theta_radians) % 180.0
    if math.isclose(angle_degrees, 180.0, rel_tol=0.0, abs_tol=1e-12):
        return 0.0
    return angle_degrees


def image_axis_angle_difference_degrees(current_radians: float,
                                        reference_radians: float) -> float:
    """Return the smallest unsigned difference between two unoriented axes."""
    difference = abs((current_radians - reference_radians) % math.pi)
    return math.degrees(min(difference, math.pi - difference))


def measurement_warning_badge_content(
    result: BeamResult | None,
    roi: tuple[int, int, int, int] | None,
    sensor_size: tuple[int, int] | None,
) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    """Return fixed badge text, color, and tooltip for live frame warnings."""
    if result is None:
        return (
            ("SAT --", "grey-6", "No live frame is available."),
            ("EDGE --", "grey-6", "No live frame is available."),
        )

    saturated_pixel_count = result.saturated_pixel_count
    if saturated_pixel_count is None:
        saturation_badge = (
            "SAT --",
            "grey-6",
            "ADC full scale is unavailable.",
        )
    elif saturated_pixel_count > 0:
        saturation_badge = (
            "SAT WARN",
            "warning",
            f"{saturated_pixel_count} raw full-scale pixel(s); "
            "measurements may be unreliable.",
        )
    else:
        saturation_badge = (
            "SAT OK",
            "grey-7",
            "No raw pixels are at ADC full scale.",
        )

    clipped_edges = result.clipped_edges
    if not clipped_edges:
        edge_badge = (
            "EDGE OK",
            "grey-7",
            "No significant analysis signal reaches an image edge.",
        )
    else:
        roi_values = roi if roi and len(roi) == 4 else None
        sensor_values = (
            sensor_size
            if sensor_size and len(sensor_size) == 2
            else None
        )

        def _boundary_name(edge_name: str) -> str:
            if roi_values is None or sensor_values is None:
                return f"{edge_name} image edge"
            offset_x, offset_y, width, height = roi_values
            sensor_width, sensor_height = sensor_values
            at_sensor_edge = {
                "top": offset_y <= 0,
                "right": offset_x + width >= sensor_width,
                "bottom": offset_y + height >= sensor_height,
                "left": offset_x <= 0,
            }[edge_name]
            boundary_type = "sensor" if at_sensor_edge else "ROI"
            return f"{edge_name} {boundary_type} edge"

        boundary_text = ", ".join(
            _boundary_name(edge_name) for edge_name in clipped_edges
        )
        edge_badge = (
            "EDGE WARN",
            "warning",
            f"Significant analysis signal reaches the {boundary_text}; "
            "the beam may be clipped.",
        )

    return saturation_badge, edge_badge


def _map_display_image_position_to_raw_frame_pixel(
    image_x: float,
    image_y: float,
    display_width: int,
    display_height: int,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int] | None:
    """Map display-image coordinates to a full-resolution ROI pixel.

    ``image_x`` and ``image_y`` use the dimensions of the downscaled JPEG sent
    to the browser. The returned integer pixel uses the raw ROI frame, with
    ``x`` as the column and ``y`` as the row.
    """
    try:
        image_x = float(image_x)
        image_y = float(image_y)
        display_width = int(display_width)
        display_height = int(display_height)
        frame_width = int(frame_width)
        frame_height = int(frame_height)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not math.isfinite(image_x)
        or not math.isfinite(image_y)
        or display_width <= 0
        or display_height <= 0
        or frame_width <= 0
        or frame_height <= 0
    ):
        return None

    frame_x = math.floor(image_x * frame_width / display_width)
    frame_y = math.floor(image_y * frame_height / display_height)
    frame_x = min(max(frame_x, 0), frame_width - 1)
    frame_y = min(max(frame_y, 0), frame_height - 1)
    return frame_x, frame_y


def _sample_raw_frame_pixel_value(
    raw_frame: np.ndarray | None,
    frame_pixel: tuple[int, int] | None,
) -> float | None:
    """Return a finite raw ADC value at an ROI pixel, or ``None``."""
    if raw_frame is None or frame_pixel is None or raw_frame.ndim != 2:
        return None
    frame_x, frame_y = frame_pixel
    frame_height, frame_width = raw_frame.shape
    if not (0 <= frame_x < frame_width and 0 <= frame_y < frame_height):
        return None
    raw_value = float(raw_frame[frame_y, frame_x])
    return raw_value if math.isfinite(raw_value) else None


def _convert_pixels_to_display_unit(
    value_px: float,
    display_unit: str,
    pixel_size_um: float,
) -> float:
    """Convert a sensor-plane pixel value using the Results unit contract."""
    if display_unit == 'px':
        return float(value_px)
    if display_unit == 'um':
        return float(value_px) * float(pixel_size_um)
    if display_unit == 'mm':
        return float(value_px) * float(pixel_size_um) / 1000.0
    raise ValueError(f'unsupported display unit: {display_unit}')


def _format_cursor_position_values(
    frame_pixel: tuple[int, int] | None,
    display_unit: str,
    pixel_size_um: float,
) -> tuple[str, str, str]:
    """Format X, Y, and secondary px values for the Cursor panel."""
    if frame_pixel is None:
        return '--', '--', ''

    frame_x, frame_y = frame_pixel
    if display_unit == 'px':
        return f'{frame_x} px', f'{frame_y} px', ''

    display_x = _convert_pixels_to_display_unit(
        frame_x, display_unit, pixel_size_um
    )
    display_y = _convert_pixels_to_display_unit(
        frame_y, display_unit, pixel_size_um
    )
    unit_label = 'µm' if display_unit == 'um' else 'mm'
    return (
        f'{display_x:.1f} {unit_label}',
        f'{display_y:.1f} {unit_label}',
        f'({frame_x}, {frame_y} px)',
    )


def _format_cursor_gray_value(raw_value: float | None) -> str:
    """Format a raw ADC count for the Cursor panel."""
    return (
        f'{raw_value:.0f}'
        if raw_value is not None and math.isfinite(raw_value)
        else '--'
    )


def _camera_config_path(create_parent: bool = False) -> Path:
    """Return the local camera-config path, creating runtime/ on request."""
    if create_parent:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    return RUNTIME_DIR / CAMERA_CONFIG_FILENAME


def _save_camera_config(manager) -> Path:
    """Save the SDK feature file under runtime/ or raise on failure."""
    path = _camera_config_path(create_parent=True)
    was_streaming = bool(getattr(manager, 'is_streaming', False))
    if was_streaming:
        manager.stop_streaming()
    try:
        if manager.save_config(str(path)) is False:
            raise RuntimeError('camera SDK rejected the config save')
    finally:
        if was_streaming:
            manager.start_streaming()
    return path


def _load_camera_config(manager) -> Path:
    """Load the runtime SDK feature file or raise with a precise reason."""
    path = _camera_config_path()
    if not path.is_file():
        raise FileNotFoundError(f'camera config not found: {path}')
    was_streaming = bool(getattr(manager, 'is_streaming', False))
    if was_streaming:
        manager.stop_streaming()
    try:
        if manager.load_config(str(path)) is False:
            raise RuntimeError('camera SDK rejected the config load')
    finally:
        if was_streaming:
            manager.start_streaming()
    return path


def _camera_log(message: str):
    """Write a timestamped camera recovery message to the shell."""
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'{timestamp} [camera] {message}', flush=True)


def camera_stale_timeout(exposure_us: float) -> float:
    """Return a conservative no-frame timeout for the current exposure."""
    return max(5.0, 2.0 * max(float(exposure_us), 0.0) / 1_000_000.0 + 2.0)


def acquisition_fault_reason(health, exposure_us: float,
                             now: float | None = None) -> str | None:
    """Return a user-facing fault reason, or ``None`` while healthy."""
    now = time.monotonic() if now is None else now
    if not health.is_open:
        return 'camera handle is closed'
    if not health.is_streaming:
        return 'acquisition is not running'
    if not health.thread_alive:
        return 'acquisition thread stopped'
    if health.last_error and health.consecutive_errors >= 3:
        return health.last_error
    reference = health.last_frame_time or health.stream_started_time
    if reference is not None and now - reference > camera_stale_timeout(exposure_us):
        return f'no new frame for {now - reference:.1f} s'
    return None


def find_device_by_stable_id(devices, stable_id):
    """Return the unique device matching *stable_id*, or ``None``."""
    if not stable_id:
        return None
    matches = [device for device in devices if device.stable_id == stable_id]
    return matches[0] if len(matches) == 1 else None


def camera_reference_snapshot_compatible(snapshot: dict, status) -> bool:
    """Check whether a saved reference uses the current ROI coordinates."""
    roi = snapshot.get('roi')
    if not roi or tuple(roi) != (
            status.offset_x, status.offset_y, status.width, status.height):
        return False
    return True


def camera_background_snapshot_compatible(snapshot: dict, status) -> bool:
    """Check whether a saved pixel-level background can be reused directly."""
    if not camera_reference_snapshot_compatible(snapshot, status):
        return False
    pixel_format = snapshot.get('pixel_format')
    if (not pixel_format or not status.pixel_format or
            pixel_format != status.pixel_format):
        return False
    bit_depth = snapshot.get('bit_depth')
    if not bit_depth or not status.bit_depth or bit_depth != status.bit_depth:
        return False
    dark_frame = snapshot.get('dark_frame')
    if (dark_frame is not None and
            dark_frame.shape[:2] != (status.height, status.width)):
        return False
    return True


def camera_snapshot_compatible(snapshot: dict, status) -> bool:
    """Retain the legacy combined image-state compatibility check."""
    return camera_background_snapshot_compatible(snapshot, status)


def unique_device_stable_id(devices, device) -> str | None:
    """Return a cache-safe identity when exactly one listed device matches."""
    if device is None or not device.stable_id:
        return None
    matches = [
        candidate for candidate in devices
        if candidate.stable_id == device.stable_id
    ]
    return device.stable_id if len(matches) == 1 else None


def camera_state_restore_warning(restored: list[str],
                                 cleared: list[str]) -> str:
    """Describe restoring image-dependent state for the selected camera."""
    messages = []
    if restored:
        message = (
            'Restored this camera\'s ' + ' and '.join(restored) +
            '; this assumes the optical setup and acquisition conditions '
            'have not changed.'
        )
        messages.append(message)
    if cleared:
        messages.append(
            'Cleared this camera\'s incompatible ' +
            ' and '.join(cleared) + '.'
        )
    return ' '.join(messages)


def _device_label(device) -> str:
    return (f"[{device.backend}] #{device.index}: {device.model} "
            f"(S/N:{device.serial or 'unknown'})")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _get_cmap(name: str):
    if name not in _CM_CACHE:
        _CM_CACHE[name] = plt.get_cmap(name)
    return _CM_CACHE[name]

def frame_to_rgba(frame: np.ndarray, cmap_name: str = 'inferno',
                  vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Convert float32 (H,W) to RGBA uint8 via matplotlib colormap.

    By default uses fixed range 0-255 (Mono8) so dark = dark.
    Set vmin/vmax for auto-scaling.
    """
    f = np.maximum(frame, 0).astype(np.float64)
    if vmin is not None and vmax is not None:
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        # Fixed range: Mono8 default 0-255. For higher bit depths, use data max.
        vmin = 0.0
        vmax = max(float(np.max(f)), 1.0)
    f_norm = np.clip((f - vmin) / (vmax - vmin), 0, 1)
    rgba = _get_cmap(cmap_name)(f_norm)  # (H, W, 4) float64
    return (rgba * 255).astype(np.uint8)

def make_svg_overlay(result, img_w: int, img_h: int,
                     cross='lime', ellipse_c='yellow', axis_c='cyan',
                     width='1') -> str:
    """Build SVG overlay: crosshair + ellipse + major/minor axis lines.

    Coordinates are in the display image space (after downscaling).
    """
    cx = result.centroid_x
    cy = result.centroid_y
    # Use Gaussian widths if available, otherwise D4σ
    if result.gauss_r2 > 0 and result.gauss_wx > 0:
        # Gaussian widths are internal 1/e² radii (2σ).
        wm = result.gauss_wx
        wn = result.gauss_wy
        theta = result.gauss_theta
    else:
        wm = result.d4sigma_wx / 2.0
        wn = result.d4sigma_wy / 2.0
        theta = result.d4sigma_theta
    angle_deg = image_axis_angle_degrees(theta)

    # Centroid marker
    svg = (
        f'<circle cx="{cx}" cy="{cy}" r="3" fill="none" stroke="{cross}" stroke-width="{width}"/>'
    )

    # If no beam shape data (manual reference): draw full-screen crosshair
    if wm <= 0 or wn <= 0:
        sw = float(width) + 0.5
        svg += (
            f'<line x1="0" y1="{cy}" x2="{img_w}" y2="{cy}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
            f'<line x1="{cx}" y1="0" x2="{cx}" y2="{img_h}" '
            f'stroke="{cross}" stroke-width="{sw}"/>'
        )

    # Ellipse and axis lines (whenever we have valid widths)
    elif wm > 1 and wn > 1:
        svg += (
            f'<ellipse cx="{cx}" cy="{cy}" rx="{wm}" ry="{wn}" '
            f'transform="rotate({angle_deg} {cx} {cy})" '
            f'fill="none" stroke="{ellipse_c}" stroke-width="{width}"/>'
        )
        ct = math.cos(theta)
        st = math.sin(theta)
        # Major axis line
        svg += (
            f'<line x1="{cx - wm * ct}" y1="{cy - wm * st}" '
            f'x2="{cx + wm * ct}" y2="{cy + wm * st}" '
            f'stroke="{axis_c}" stroke-width="{width}" stroke-dasharray="4,3"/>'
        )
        # Minor axis line
        svg += (
            f'<line x1="{cx + wn * st}" y1="{cy - wn * ct}" '
            f'x2="{cx - wn * st}" y2="{cy + wn * ct}" '
            f'stroke="{axis_c}" stroke-width="{width}" stroke-dasharray="4,3"/>'
        )

    return svg


# ---------------------------------------------------------------------------
# NiceGUI app
# ---------------------------------------------------------------------------

def build_app(camera_index: int = -1, demo: bool = False, shared: dict | None = None):
    """Build UI widgets. Camera must be already opened via on_startup."""

    from nicegui import context, run, ui

    page_client = context.client

    def _notify(message, *, type='info'):
        """Send a notification safely from UI timers/background tasks."""
        try:
            with page_client:
                ui.notify(message, type=type)
        except Exception as exc:
            # Notifications are advisory and must never abort camera recovery.
            _camera_log(f'UI notification skipped: {exc}')

    # If shared state provided, use it; otherwise create local (for standalone test)
    if shared is not None:
        state = shared
        # _display_max_w/h set by on_connect JS measurement;
        # before it fires: show image 1:1 (no resize)
        if 'dark_frame' not in state:
            state.update({
                'dark_frame': None,
                'do_gaussian': False,   # Default: fast D4σ, toggle with 'g'
                'exposure_us': 10000.0,
                'gain_db': 0.0,
                'frame_rate': 0.0,
                'cmap': 'inferno',
                'max_analysis_width': 512,
                'exp_min': 10,
                'exp_max': 500000,
                'fps': 0.0,
                'last_fps_update': time.time(),
                'frame_times': [],
                'status_text': state.get('status_text', ''),
                'pixel_size_um': 2.4,
                'display_unit': 'px',
                'delta_overlay_mode': 'position',
                'threshold': 0.0,
                '_thresh_max': 255,
                '_latest_result': None,  # thread-safe analysis cache
                '_latest_frame': None,
                'connection_state': state.get(
                    'connection_state',
                    'demo' if state['demo'] else
                    ('connected' if state.get('mgr') else 'disconnected')),
                'connection_error': state.get('connection_error', ''),
                '_background_stale_reasons': [],
            })
        mgr = state.get('mgr')
        if mgr and not state.get('_initialized'):
            st = mgr.get_status()
            state['exposure_us'] = st.exposure_us or 10000
            state['gain_db'] = st.gain_db or 0
            state['frame_rate'] = st.frame_rate or 0
            from beam_profiler.utils import max_value_for_bit_depth
            state['_thresh_max'] = max_value_for_bit_depth(st.bit_depth or 8)
            state['status_text'] = (
                f"{st.device_model} | {st.width}x{st.height} | "
                f"{st.pixel_format} | {st.transport}"
            )
            state['_roi'] = (st.offset_x, st.offset_y, st.width, st.height)
            state['_sensor_size'] = (
                st.sensor_width or st.width,
                st.sensor_height or st.height,
            )
            state['_pixel_format'] = st.pixel_format
            state['_bit_depth'] = st.bit_depth or 8
            try:
                state['_readout_config'] = mgr.get_readout_config()
            except Exception:
                state['_readout_config'] = {}
            # Look up pixel size from camera model
            ps = PIXEL_SIZE_UM.get(st.device_model)
            if ps is not None:
                state['pixel_size_um'] = ps
                state['display_unit'] = 'um'
            # Query exposure limits via public API (works across backends)
            exp_min, exp_max = mgr.get_exposure_limits()
            exp_val = mgr.get_exposure()
            if exp_val is not None:
                state['exposure_us'] = exp_val
            state['exp_min'] = max(exp_min, 1)
            state['exp_max'] = exp_max
            state['_initialized'] = True
        state.setdefault('exp_min', 10)
        state.setdefault('exp_max', 500000)
    else:
        state = {
            'camera_index': camera_index, 'demo': demo, 'mgr': None,
            'dark_frame': None, 'do_gaussian': True,
            'exposure_us': 10000.0, 'gain_db': 0.0, 'frame_rate': 0.0,
            'cmap': 'inferno',
            'fps': 0.0, 'fps_samples': [], 'last_fps_update': time.time(),
            'frame_times': [], 'status_text': '',
            'delta_overlay_mode': 'position',
            '_background_stale_reasons': [],
        }
    state.setdefault('delta_overlay_mode', 'position')
    state.setdefault('_devices', [])
    state.setdefault('_device_errors', {})
    state.setdefault('connection_state', 'demo' if state['demo'] else
                     ('connected' if state.get('mgr') else 'disconnected'))
    state.setdefault('connection_error', '')
    state.setdefault('_recovery_generation', 0)
    state.setdefault('_camera_snapshots_by_stable_id', {})
    state.setdefault('_background_restored_from_cache', False)
    state.setdefault('_background_stale_reasons', [])
    state.setdefault('average_enabled', False)
    state.setdefault('average_window_size', DEFAULT_AVERAGE_WINDOW_SIZE)
    state.setdefault('_average_reset_generation', 0)
    state.setdefault('_average_snapshot', None)
    state.setdefault('_cursor_frame_pixel', None)
    state.setdefault('_cursor_display_geometry', None)
    state.setdefault('_sensor_size', None)
    average_statistics = state.get('_average_statistics')
    if average_statistics is None:
        average_statistics = RollingBeamStatistics(
            state['average_window_size']
        )
        state['_average_statistics'] = average_statistics
    elif average_statistics.window_size != state['average_window_size']:
        average_statistics.set_window_size(state['average_window_size'])
    operation_lock = state.get('_camera_operation_lock')
    if operation_lock is None:
        operation_lock = asyncio.Lock()
        state['_camera_operation_lock'] = operation_lock

    def _reset_average_statistics():
        """Start a new averaging generation after a measurement change."""
        state['_average_reset_generation'] = (
            state.get('_average_reset_generation', 0) + 1
        )
        average_statistics.reset()
        state['_average_snapshot'] = None

    def _background_status_text():
        dark = state.get('dark_frame')
        if dark is None:
            return 'Bg: OFF'
        if state.get('_background_stale_reasons'):
            return 'Bg: ON (stale)'
        if state.get('_background_restored_from_cache'):
            return 'Bg: ON (restored)'
        return f'Bg: ON ({dark.mean():.0f})'

    def _clear_background_stale():
        state['_background_stale_reasons'] = []
        state['_bg_status_dirty'] = True

    def _mark_background_stale(reason: str):
        if state.get('dark_frame') is None:
            return
        reasons = state.setdefault('_background_stale_reasons', [])
        first_warning = not reasons
        if reason not in reasons:
            reasons.append(reason)
        state['_background_restored_from_cache'] = False
        state['_bg_status_dirty'] = True
        if first_warning:
            _notify(
                f'Background may be stale after {reason}; recapture Bg',
                type='warning',
            )

    def _set_average_window_size(value):
        if value is None:
            size = state.get(
                'average_window_size', DEFAULT_AVERAGE_WINDOW_SIZE
            )
        else:
            size = int(value)
        size = max(
            MIN_AVERAGE_WINDOW_SIZE,
            min(MAX_AVERAGE_WINDOW_SIZE, size),
        )
        if size != state.get('average_window_size'):
            state['average_window_size'] = size
            average_statistics.set_window_size(size)
            state['_average_reset_generation'] = (
                state.get('_average_reset_generation', 0) + 1
            )
            state['_average_snapshot'] = None
        return size

    def _record_average_result(sample_key, result, reset_generation):
        """Publish an average only when the frame matches current settings."""
        if not state.get('average_enabled', False):
            return None
        if reset_generation != state.get('_average_reset_generation', 0):
            return None
        snapshot = average_statistics.add(
            sample_key, result
        )
        state['_average_snapshot'] = snapshot
        return snapshot

    # ---- FPS tracker (real camera frames, not display refresh) ----
    state['_frame_count'] = 0
    state['_fps_start'] = time.time()

    def update_fps():
        now = time.time()
        elapsed = now - state.get('_fps_start', now)
        count = state.get('_frame_count', 0)
        if elapsed > 1.0 and count > 0:
            state['fps'] = count / elapsed
            state['_frame_count'] = 0
            state['_fps_start'] = now

    # ---- Analysis (runs in bg thread so UI stays responsive) ----
    import threading as _thr

    def _analysis_worker():
        """Background thread: grab frame, analyze, cache result.
        Only re-analyzes when a NEW frame arrives (checks frame number)."""
        last_frame_num = -1
        while True:
            if not state.get('_running', True):
                break
            if state['demo']:
                time.sleep(0.1)
                continue
            mgr = state.get('mgr')
            if mgr is None:
                time.sleep(0.2)
                continue
            frame = mgr.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            # Check if this is actually a new frame from the camera
            info = mgr.get_latest_frame_info()
            fn = info.get('frame_num', -1) if info else -1
            if fn == last_frame_num:
                time.sleep(0.005)  # no new frame yet, brief sleep
                continue
            last_frame_num = fn
            average_reset_generation = state.get(
                '_average_reset_generation', 0
            )

            # Update FPS based on real new frames
            state['_frame_count'] = state.get('_frame_count', 0) + 1

            # Downscale for analysis (huge speedup for 20MP sensors)
            aw = state.get('max_analysis_width', 512)
            h, w = frame.shape
            if w > aw:
                import cv2
                scale = aw / w
                small = cv2.resize(frame, (aw, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = frame

            # Match dark frame to the current camera frame before analysis.
            # Most SDKs already return ROI-sized frames; only crop when the
            # saved background is still a full-sensor image.
            dark = state['dark_frame']
            if dark is not None:
                if dark.shape[:2] != frame.shape[:2]:
                    roi = state.get('_roi')
                    cropped = False
                    if roi is not None:
                        ox, oy, rw, rh = roi
                        h_dark, w_dark = dark.shape[:2]
                        frame_h, frame_w = frame.shape[:2]
                        roi_matches_frame = (rw, rh) == (frame_w, frame_h)
                        roi_fits_dark = ox + rw <= w_dark and oy + rh <= h_dark
                        if roi_matches_frame and roi_fits_dark:
                            dark = dark[oy:oy+rh, ox:ox+rw]
                            cropped = True
                    if not cropped and dark.shape[:2] != frame.shape[:2]:
                        state['dark_frame'] = None
                        state['_background_restored_from_cache'] = False
                        state['_background_stale_reasons'] = []
                        state['_bg_status_dirty'] = True
                        _reset_average_statistics()
                        dark = None
                if dark is not None and dark.shape[:2] != small.shape[:2]:
                    import cv2
                    dark = cv2.resize(dark, (small.shape[1], small.shape[0]),
                                      interpolation=cv2.INTER_AREA)

            result = analyze_frame(
                small,
                dark_frame=dark,
                do_gaussian_fit=state['do_gaussian'],
                threshold=state.get('threshold', 0.0),
                full_resolution_raw_frame=frame,
                raw_adc_max_value=max_value_for_bit_depth(
                    state.get('_bit_depth') or 8
                ),
            )
            # Scale results back to original coordinates
            if small is not frame:
                s = w / aw
                result.centroid_x *= s
                result.centroid_y *= s
                result.gauss_cx *= s
                result.gauss_cy *= s
                result.gauss_wx *= s
                result.gauss_wy *= s
                result.d4sigma_wx *= s
                result.d4sigma_wy *= s
                result.fwhm_x *= s
                result.fwhm_y *= s
                # Recompute slice profiles on full-res frame (fast — 2 slices)
                h_full, w_full = frame.shape
                cx_i = int(round(np.clip(result.centroid_x, 0, w_full - 1)))
                cy_i = int(round(np.clip(result.centroid_y, 0, h_full - 1)))
                result.row_profile_y = np.arange(h_full, dtype=np.float64)
                result.row_profile_values = frame[:, cx_i].astype(np.float64).copy()
                result.col_profile_x = np.arange(w_full, dtype=np.float64)
                result.col_profile_values = frame[cy_i, :].astype(np.float64).copy()

            result.frame = frame
            _record_average_result(
                (id(mgr), fn),
                result,
                average_reset_generation,
            )
            state['_latest_result'] = result
            state['_latest_frame'] = frame

    state['_running'] = True
    _worker_thread = _thr.Thread(target=_analysis_worker, daemon=True)
    _worker_thread.start()

    def demo_frame():
        t = time.time()
        w, h = 1280, 1024
        y, x = np.indices((h, w))
        cx = w / 2 + 40 * math.sin(t * 0.5)
        cy = h / 2 + 30 * math.cos(t * 0.7)
        sx = 25 + 8 * math.sin(t * 0.3)
        sy = 20 + 6 * math.cos(t * 0.4)
        th = t * 0.2
        ct, st = math.cos(th), math.sin(th)
        dx, dy = x - cx, y - cy
        a = ct * ct / (2 * sx ** 2) + st * st / (2 * sy ** 2)
        b = -st * ct / (2 * sx ** 2) + st * ct / (2 * sy ** 2)
        c0 = st * st / (2 * sx ** 2) + ct * ct / (2 * sy ** 2)
        arg = a * dx * dx + 2 * b * dx * dy + c0 * dy * dy
        frame = 200 * np.exp(-arg) + 5
        frame += np.random.normal(0, 2, (h, w))
        frame = np.maximum(frame, 0).astype(np.float32)
        result = analyze_frame(
            frame,
            dark_frame=None,
            do_gaussian_fit=True,
            raw_adc_max_value=255,
        )
        result.frame = frame
        return result

    # ---- UI construction ----
    device_map = {}
    camera_controls = []

    with ui.header(elevated=True).classes('bg-primary text-white'):
        with ui.row().classes('w-full items-center justify-between'):
            ui.label('Laser Beam Profiler').classes('text-h5')
            with ui.row().classes('gap-2 items-center'):
                ui.label('Camera:')
                devs = [] if state['demo'] else state.get('_devices', [])
                dev_opts = ['Demo (no camera)'] if state['demo'] else []
                for d in devs:
                    label = _device_label(d)
                    device_map[label] = d
                    dev_opts.append(label)
                device_select = ui.select(options=dev_opts,
                                          value=dev_opts[0] if state['demo'] else None,
                                          ).classes('w-96').props('dense dark')
                current_id = state.get('_current_device_id')
                selected = find_device_by_stable_id(devs, current_id)
                if selected is not None:
                    device_select.value = _device_label(selected)
                refresh_button = ui.button(
                    'Refresh', icon='refresh',
                    on_click=lambda: state.get('_refresh_devices', lambda: None)(),
                ).props('dense')
                reconnect_button = ui.button(
                    'Reconnect', icon='link',
                    on_click=lambda: state.get('_reconnect', lambda: None)(),
                ).props('dense')
                badge_state = state['connection_state']
                badge_text = {
                    'demo': 'Demo', 'connected': 'Connected',
                    'checking': 'Checking', 'reconnecting': 'Reconnecting',
                    'disconnected': 'Disconnected',
                }.get(badge_state, 'Disconnected')
                badge_color = {
                    'demo': 'info', 'connected': 'positive',
                    'checking': 'warning', 'reconnecting': 'warning',
                    'disconnected': 'negative',
                }.get(badge_state, 'negative')
                connection_badge = ui.badge(badge_text, color=badge_color)
                if state['demo']:
                    refresh_button.disable()
                    reconnect_button.disable()
                elif device_select.value is None:
                    reconnect_button.disable()
                ui.button(icon='settings',
                           on_click=lambda: state.get('_toggle_settings', lambda: None)()
                           ).props('dense').tooltip('Settings')
                ui.button('Quit', icon='power_settings_new', color='negative',
                           on_click=lambda: state.get('_quit', lambda: None)()
                           ).props('dense')

    # ====== Settings panel (hidden by default, toggled from header) ======
    settings_panel = ui.card().classes('w-full q-px-md q-py-sm')
    settings_panel.set_visibility(False)
    with settings_panel:
        with ui.tabs() as tabs:
            cam_tab = ui.tab('Camera')
            roi_tab = ui.tab('ROI')
            disp_tab = ui.tab('Display')
            anal_tab = ui.tab('Analysis')
        with ui.tab_panels(tabs, value=cam_tab).classes('w-full'):
            with ui.tab_panel(cam_tab):
                with ui.row().classes('items-center gap-3'):
                    ui.label('Pixel fmt:')
                    pf_select = ui.select(options={'Mono8': 'Mono8'}, value='Mono8').classes('w-36')
                    camera_controls.append(pf_select)
                    async def _on_pixel_format_change():
                        selected = pf_select.value
                        manager = state.get('mgr')
                        if (
                            selected is None
                            or manager is None
                            or state.get('backend') == 'photometrics'
                        ):
                            return
                        previous = state.get('_pixel_format')
                        if selected == previous:
                            return
                        _set_camera_controls_enabled(False)

                        def _change_pixel_format():
                            was_streaming = manager.is_streaming
                            if was_streaming:
                                manager.stop_streaming()
                            try:
                                if manager.set_pixel_format(selected) is False:
                                    raise RuntimeError(
                                        'camera rejected the pixel format'
                                    )
                                return manager.get_status()
                            finally:
                                if was_streaming:
                                    manager.start_streaming()

                        try:
                            async with operation_lock:
                                if manager is not state.get('mgr'):
                                    raise RuntimeError(
                                        'camera changed before pixel format write'
                                    )
                                status = await run.io_bound(
                                    _change_pixel_format
                                )
                            state['_pixel_format'] = status.pixel_format
                            state['_bit_depth'] = status.bit_depth or 8
                            pf_select.value = status.pixel_format
                            from beam_profiler.utils import (
                                max_value_for_bit_depth,
                            )
                            state['_thresh_max'] = (
                                max_value_for_bit_depth(state['_bit_depth'])
                            )
                            threshold_input.max = state['_thresh_max']
                            threshold_input.update()
                            state.setdefault('_camera_profile', {}).update({
                                'pixel_format': state['_pixel_format'],
                                'bit_depth': state['_bit_depth'],
                            })
                            _mark_background_stale('pixel format change')
                            _reset_average_statistics()
                            _notify(
                                f'Pixel format: {status.pixel_format}',
                                type='positive',
                            )
                        except Exception as exc:
                            pf_select.value = previous
                            _camera_log(
                                'pixel format change failed: '
                                f'{exc.__class__.__name__}: {exc}'
                            )
                            _notify(
                                'Pixel format change failed; see terminal',
                                type='negative',
                            )
                        finally:
                            if state.get('connection_state') == 'connected':
                                _set_camera_controls_enabled(True)

                    pf_select.on(
                        'update:model-value',
                        _on_pixel_format_change,
                    )
                    # Readout config (sCMOS — populated in reconnect)
                    readout_label = ui.label('Readout:')
                    readout_select = ui.select(options={}, value=None).classes('w-56')
                    camera_controls.append(readout_select)
                    readout_label.set_visibility(False)
                    readout_select.set_visibility(False)
                    async def _on_readout_change():
                        label = readout_select.value
                        cfg = state.get('_rc_map', {}).get(label) if label else None
                        manager = state.get('mgr')
                        if cfg is None or manager is None:
                            return
                        _set_camera_controls_enabled(False)

                        def _change_readout():
                            was_streaming = manager.is_streaming
                            if was_streaming:
                                manager.stop_streaming()
                            try:
                                manager.set_readout_config(
                                    port=cfg['port'],
                                    speed_index=cfg['speed_index'],
                                    gain_index=cfg['gain_index'],
                                )
                                return (
                                    manager.get_pixel_format(),
                                    manager.get_status(),
                                    manager.get_readout_config(),
                                )
                            finally:
                                if was_streaming:
                                    manager.start_streaming()

                        try:
                            async with operation_lock:
                                if manager is not state.get('mgr'):
                                    raise RuntimeError(
                                        'camera changed before readout write'
                                    )
                                new_pf, status, current_readout = (
                                    await run.io_bound(_change_readout)
                                )
                            if new_pf:
                                pf_select.set_options({
                                    new_pf['symbolic']: new_pf['symbolic']
                                })
                                pf_select.value = new_pf['symbolic']
                            bit_depth = (
                                status.bit_depth
                                or cfg.get('bit_depth', 8)
                            )
                            from beam_profiler.utils import (
                                max_value_for_bit_depth,
                            )
                            state['_thresh_max'] = (
                                max_value_for_bit_depth(bit_depth)
                            )
                            if threshold_input.max != state['_thresh_max']:
                                threshold_input.max = state['_thresh_max']
                                threshold_input.update()
                            state['_pixel_format'] = status.pixel_format
                            state['_bit_depth'] = bit_depth
                            state['_readout_config'] = current_readout
                            state['_camera_profile'] = {
                                'roi': state.get('_roi'),
                                'pixel_format': state['_pixel_format'],
                                'bit_depth': state['_bit_depth'],
                                'readout_config': current_readout,
                            }
                            _mark_background_stale('readout change')
                            _reset_average_statistics()
                            _notify(
                                f'Readout: {cfg["speed_name"]} '
                                f'{cfg["gain_name"]} '
                                f'{cfg["bit_depth"]}-bit',
                                type='positive',
                            )
                        except Exception as exc:
                            _camera_log(
                                'readout change failed: '
                                f'{exc.__class__.__name__}: {exc}'
                            )
                            _notify(
                                'Readout change failed; see terminal',
                                type='negative',
                            )
                        finally:
                            if state.get('connection_state') == 'connected':
                                _set_camera_controls_enabled(True)

                    readout_select.on(
                        'update:model-value',
                        _on_readout_change,
                    )
                    gain_step = state.get('gain_step', 0.1)
                    gain_input = ui.number('Gain', value=state['gain_db'],
                                           min=state.get('gain_min', 0),
                                           max=state.get('gain_max', 30),
                                           step=gain_step,
                                           format='%d' if gain_step >= 1 else '%.1f').classes('w-28')
                    camera_controls.append(gain_input)
                    exp_label = ui.label(f'{state.get("exp_min", 10):.0f} – '
                                         f'{state.get("exp_max", 500000):.0f} us').classes('text-grey text-caption')
                    save_cfg_btn = ui.button('Save', icon='save', on_click=lambda: _save_config()).props('flat dense')
                    load_cfg_btn = ui.button('Load', icon='folder_open', on_click=lambda: _load_config()).props('flat dense')
                    camera_controls.extend([save_cfg_btn, load_cfg_btn])
            with ui.tab_panel(roi_tab):
                with ui.row().classes('items-center gap-2'):
                    roi_x = ui.number('CX (px)', value=0, min=0, format='%d').classes('w-20')
                    roi_y = ui.number('CY (px)', value=0, min=0, format='%d').classes('w-20')
                    roi_w = ui.number('W (px)', value=0, min=0, format='%d').classes('w-20')
                    roi_h = ui.number('H (px)', value=0, min=0, format='%d').classes('w-20')
                    camera_controls.extend([roi_x, roi_y, roi_w, roi_h])
                    ui.label('(center)').classes('text-caption text-grey')
                    set_roi_btn = ui.button('Set ROI', on_click=lambda: apply_roi())
                    full_roi_btn = ui.button('Full', on_click=lambda: reset_roi())
                    camera_controls.extend([set_roi_btn, full_roi_btn])
                    ui.label('').bind_text_from(state, 'sensor_label').classes('text-grey text-caption')
            with ui.tab_panel(disp_tab):
                with ui.row().classes('items-center gap-3'):
                    ui.label('Colormap:')
                    cmap_select = ui.select(options=COLORMAPS, value=state['cmap']).classes('w-28')
                    cmap_select.on('update:model-value', lambda: state.update({'cmap': cmap_select.value}))
                    ui.label('Max px:')
                    disp_w = ui.number(value=state.get('_display_max_w', 900), min=200, max=4000,
                                       format='%d').classes('w-18')
                    def _on_disp_change():
                        v = disp_w.value
                        if v:
                            state['_display_max_w'] = v
                            state['_display_max_h'] = int(v * 0.85)
                    disp_w.on('blur', _on_disp_change)
            with ui.tab_panel(anal_tab):
                with ui.row().classes('items-center gap-3'):
                    ui.label('Analysis px:')
                    anal_w = ui.number(value=state.get('max_analysis_width', 512),
                                       min=128, max=2048, format='%d').classes('w-18')
                    ui.label('Pixel size (µm):')
                    pixel_size_input = ui.number(value=state['pixel_size_um'],
                                                 min=0.1, max=100.0, format='%.2f').classes('w-24')
                    pixel_size_input.on('blur', lambda: state.update({'pixel_size_um': pixel_size_input.value}))
                    ui.label('Delta font:')
                    delta_font_input = ui.number(value=state.setdefault('delta_font', 84),
                                                 min=12, max=200, format='%d').classes('w-18')
                    delta_font_input.on('blur', lambda: state.update({'delta_font': int(delta_font_input.value)}))
                    ui.label('Compute:')
                    with ui.row().classes('gap-1'):
                        d4_check = ui.checkbox('D4σ', value=state.get('compute_d4sigma', True))
                        fwhm_check = ui.checkbox('FWHM', value=state.get('compute_fwhm', True))
                        gauss_check = ui.checkbox('Gauss', value=state.get('do_gaussian', False))
                        def _on_gaussian_change():
                            state['do_gaussian'] = gauss_check.value
                            _reset_average_statistics()
                            _update_metric()
                        gauss_check.on(
                            'update:model-value',
                            lambda: _on_gaussian_change(),
                        )
                    d4_check.on('update:model-value',
                                lambda: state.update({'compute_d4sigma': d4_check.value}) or _update_metric())
                    fwhm_check.on('update:model-value',
                                 lambda: state.update({'compute_fwhm': fwhm_check.value}) or _update_metric())
                with ui.row().classes('items-center gap-3'):
                    ui.label('Statistics:')
                    average_check = ui.checkbox(
                        'Average', value=state['average_enabled']
                    )
                    ui.label('Frames:')
                    average_window_input = ui.number(
                        value=state['average_window_size'],
                        min=MIN_AVERAGE_WINDOW_SIZE,
                        max=MAX_AVERAGE_WINDOW_SIZE,
                        format='%d',
                    ).classes('w-20')

                    def _on_average_toggle():
                        state['average_enabled'] = bool(
                            average_check.value
                        )
                        _reset_average_statistics()

                    def _on_average_window_change():
                        size = _set_average_window_size(
                            average_window_input.value
                        )
                        if average_window_input.value != size:
                            average_window_input.value = size
                            average_window_input.update()

                    average_check.on(
                        'update:model-value',
                        lambda: _on_average_toggle(),
                    )
                    average_window_input.on(
                        'blur', _on_average_window_change
                    )
                    ui.button(
                        'Reset',
                        icon='restart_alt',
                        on_click=_reset_average_statistics,
                    ).props('flat dense')

    _settings_visible = False
    def _toggle_settings():
        nonlocal _settings_visible
        _settings_visible = not _settings_visible
        settings_panel.set_visibility(_settings_visible)
    state['_toggle_settings'] = _toggle_settings

    # ====== Main content: left-right splitter ======
    with ui.splitter(value=state.get('_splitter_pct', 65)).classes('w-full') as splitter:
        shared['_splitter'] = splitter  # so on_connect can update it
        # LEFT: 2D beam display
        with splitter.before:
            with ui.element('div').style('display:flex; justify-content:center; '
                                          'align-items:center; width:100%; height:100%'):
                beam_image = ui.interactive_image(
                    '',
                    cross='white',
                    events=['mousemove', 'mouseleave'],
                ).classes('beam-cursor-contrast').style(
                    'max-width: 100%; max-height: 100%'
                )
                ui.add_css('''
                    .beam-cursor-contrast svg > g:first-of-type > line {
                        stroke-width: 1.25px;
                        filter:
                            drop-shadow(1px 0 0 black)
                            drop-shadow(-1px 0 0 black)
                            drop-shadow(0 1px 0 black)
                            drop-shadow(0 -1px 0 black);
                    }
                ''')

                def _handle_beam_image_mouse(event):
                    event_arguments = event.args
                    if not isinstance(event_arguments, dict):
                        state['_cursor_frame_pixel'] = None
                        return
                    if (
                        not state['demo']
                        and state.get('connection_state') != 'connected'
                    ):
                        state['_cursor_frame_pixel'] = None
                        return
                    if event_arguments.get('mouse_event_type') == 'mouseleave':
                        state['_cursor_frame_pixel'] = None
                        return
                    if event_arguments.get('mouse_event_type') != 'mousemove':
                        return
                    display_geometry = state.get('_cursor_display_geometry')
                    if display_geometry is None:
                        state['_cursor_frame_pixel'] = None
                        return
                    display_width, display_height, frame_width, frame_height = (
                        display_geometry
                    )
                    state['_cursor_frame_pixel'] = (
                        _map_display_image_position_to_raw_frame_pixel(
                            event_arguments.get('image_x'),
                            event_arguments.get('image_y'),
                            display_width,
                            display_height,
                            frame_width,
                            frame_height,
                        )
                    )

                beam_image.on(
                    'mouse',
                    _handle_beam_image_mouse,
                    throttle=0.05,
                    leading_events=True,
                    trailing_events=True,
                )

        # --- callback functions (must be defined before UI that references them) ---
        def snap_overlay():
            """Set Ref — always records current beam measurement."""
            r = (state.get('_presented_result')
                 or state.get('_latest_result'))
            if r is None:
                return
            state['_snap'] = {'centroid_x': r.centroid_x, 'centroid_y': r.centroid_y,
                'gauss_wx': r.gauss_wx, 'gauss_wy': r.gauss_wy,
                'gauss_theta': r.gauss_theta, 'gauss_r2': r.gauss_r2,
                'd4sigma_wx': r.d4sigma_wx, 'd4sigma_wy': r.d4sigma_wy,
                'd4sigma_theta': r.d4sigma_theta,
                'fwhm_x': r.fwhm_x, 'fwhm_y': r.fwhm_y,
                'peak_fluence': r.peak_fluence,
                '_manual': False}
            # Clear manual target fields so they don't interfere
            ref_x_input.value = None
            ref_y_input.value = None
            ref_btn.props('color=secondary')

        def _set_manual_target():
            """Create/clear manual target crosshair from X/Y inputs."""
            rx = ref_x_input.value
            ry = ref_y_input.value
            if rx is not None and ry is not None:
                state['_snap'] = {'centroid_x': rx, 'centroid_y': ry,
                    'gauss_wx': 0, 'gauss_wy': 0, 'gauss_theta': 0, 'gauss_r2': 0,
                    'd4sigma_wx': 0, 'd4sigma_wy': 0, 'd4sigma_theta': 0,
                    'fwhm_x': 0, 'fwhm_y': 0, 'peak_fluence': 0,
                    '_manual': True}
                ref_btn.props('color=secondary')
            else:
                state['_snap'] = None
                ref_btn.props(remove='color=secondary')

        def clear_snap():
            state['_snap'] = None
            ref_btn.props(remove='color=secondary')
            ref_x_input.value = None
            ref_y_input.value = None

        async def auto_expose():
            manager = state.get('mgr')
            if manager is None:
                return
            auto_exp_btn.props('loading')
            _set_camera_controls_enabled(False)
            target_id = state.get('_current_device_id') or 'unavailable'
            initial_exposure = float(state.get('exposure_us', 0.0))
            _camera_log(f'auto exposure started: target={target_id}')
            try:
                async with operation_lock:
                    if manager is not state.get('mgr'):
                        raise RuntimeError('camera changed before operation started')
                    result = await run.io_bound(
                        manager.auto_exposure, target_pct=0.9)
                if manager is not state.get('mgr'):
                    raise RuntimeError('camera changed during operation')
                state['exposure_us'] = result.exposure_us
                exp_input.value = result.exposure_us
                if not math.isclose(
                    result.exposure_us,
                    initial_exposure,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                ):
                    _mark_background_stale('exposure change')
                _reset_average_statistics()
                state['_ae_done'] = auto_exposure_notification(result)
                peak_text = (
                    f'{result.peak_value:.1f}'
                    if result.peak_value is not None
                    else 'unavailable'
                )
                _camera_log(
                    f'auto exposure finished: target={target_id}; '
                    f'status={result.status.value}; '
                    f'exposure_us={result.exposure_us:.1f}; '
                    f'peak={peak_text}/{result.max_value:.1f}; '
                    f'iterations={result.iterations}; '
                    f'detail={result.detail or "none"}')
            except Exception as exc:
                if manager is state.get('mgr'):
                    try:
                        actual_exposure = await run.io_bound(
                            manager.get_exposure
                        )
                        if actual_exposure is not None:
                            state['exposure_us'] = float(actual_exposure)
                            exp_input.value = state['exposure_us']
                            if not math.isclose(
                                state['exposure_us'],
                                initial_exposure,
                                rel_tol=1e-9,
                                abs_tol=1e-6,
                            ):
                                _mark_background_stale('exposure change')
                    except Exception as read_exc:
                        _camera_log(
                            'failed to read exposure after auto-exposure '
                            f'error: {read_exc}'
                        )
                state['_ae_done'] = (
                    'Auto exposure failed; see terminal for details',
                    'negative',
                )
                _camera_log(
                    f'auto exposure failed: target={target_id}; '
                    f'{exc.__class__.__name__}: {exc}')
            finally:
                auto_exp_btn.props(remove='loading')
                if state.get('connection_state') == 'connected':
                    _set_camera_controls_enabled(True)

        state['_auto_expose'] = auto_expose

        def capture_bg():
            mgr = state.get('mgr')
            if mgr is None or state['demo']: return
            bg_cap_btn.props('loading')
            def _run():
                try:
                    time.sleep(0.5)
                    df = mgr.capture_dark_frame(n_frames=10)
                    if df is not None:
                        state['dark_frame'] = df
                        state['_background_restored_from_cache'] = False
                        _clear_background_stale()
                        _reset_average_statistics()
                        bg_status.set_text(_background_status_text())
                    else:
                        ui.notify('Background capture failed', type='negative')
                finally:
                    bg_cap_btn.props(remove='loading')
            _thr.Thread(target=_run, daemon=True).start()

        def clear_bg():
            state['dark_frame'] = None
            state['_background_restored_from_cache'] = False
            _clear_background_stale()
            _reset_average_statistics()
            bg_status.set_text(_background_status_text())

        def toggle_method():
            state['do_gaussian'] = not state['do_gaussian']
            _reset_average_statistics()
            _update_metric()

        # RIGHT: results, alignment, camera, tools, fps
        with splitter.after:
            with ui.column().classes('w-full gap-1 q-pa-sm'):
                # ====================== Results (2-column) ===============
                state.setdefault('display_metric', 'D4σ')
                state.setdefault('compute_fwhm', True)
                with ui.row().classes('items-center gap-2'):
                    ui.label('Results').classes('text-subtitle2 text-bold')
                    average_badge = ui.badge('').classes('text-caption')
                    average_badge.set_visibility(False)
                    metric_select = ui.select(
                        options=['D4σ', 'FWHM'],
                        value=state['display_metric'],
                    ).classes('w-20').props('dense')
                    metric_select.on('update:model-value', lambda: _update_metric())
                    unit_select = ui.select(
                        options=['px', 'µm', 'mm'],
                        value='µm' if state['display_unit'] == 'um' else state['display_unit'],
                    ).classes('w-20').props('dense')
                    unit_select.on('update:model-value',
                                   lambda: state.update({'display_unit':
                                       'um' if unit_select.value == 'µm' else unit_select.value}))
                results_labels = {}
                results_name_labels = {}

                def _add_result_readout(
                    key,
                    name,
                    *,
                    name_fraction,
                    value_fraction,
                ):
                    with ui.element('div').style(
                        'display: grid; '
                        'align-items: baseline; '
                        'column-gap: 0.25rem; '
                        'width: 100%; '
                        f'grid-template-columns: minmax(0, {name_fraction}fr) '
                        f'minmax(0, {value_fraction}fr)'
                    ).style(
                        'min-width: 0'
                    ):
                        results_name_labels[key] = ui.label(name).classes(
                            'text-caption text-grey'
                        ).style(
                            'min-width: 0; white-space: nowrap'
                        )
                        results_labels[key] = ui.label('--').classes(
                            'text-body1'
                        ).style(
                            'min-width: 0; '
                            'font-variant-numeric: tabular-nums; '
                            'white-space: nowrap'
                        )

                with ui.element('div').style(
                    'display: grid; '
                    'grid-template-columns: '
                    'minmax(0, 1.65fr) minmax(0, 0.7fr) minmax(0, 1fr); '
                    'column-gap: 1rem; '
                    'align-items: start; '
                    'width: 100%'
                ):
                    with ui.column().classes('gap-0').style(
                        'width: 100%; min-width: 0'
                    ):
                        _add_result_readout(
                            'centroid',
                            'Centroid',
                            name_fraction=1,
                            value_fraction=1.2,
                        )
                        _add_result_readout(
                            'major',
                            'Major',
                            name_fraction=1,
                            value_fraction=1.2,
                        )
                        _add_result_readout(
                            'minor',
                            'Minor',
                            name_fraction=1,
                            value_fraction=1.2,
                        )
                    with ui.column().classes('gap-0').style(
                        'width: 100%; min-width: 0'
                    ):
                        _add_result_readout(
                            'theta',
                            'θ',
                            name_fraction=0.9,
                            value_fraction=1,
                        )
                        _add_result_readout(
                            'ellipt',
                            'Ellipticity',
                            name_fraction=0.9,
                            value_fraction=1,
                        )
                    with ui.column().classes('gap-0').style(
                        'width: 100%; min-width: 0'
                    ):
                        _add_result_readout(
                            'peak',
                            'Peak',
                            name_fraction=0.95,
                            value_fraction=1,
                        )
                        _add_result_readout(
                            'power',
                            'Power (a.u.)',
                            name_fraction=0.95,
                            value_fraction=1,
                        )
                        _add_result_readout(
                            'r2',
                            'R²' if state.get('do_gaussian', False) else '',
                            name_fraction=0.95,
                            value_fraction=1,
                        )
                if not state.get('do_gaussian', False):
                    results_labels['r2'].set_text('')

                def _update_metric():
                    metric = metric_select.value
                    state['display_metric'] = metric
                    opts = []
                    if state.get('compute_d4sigma', True): opts.append('D4σ')
                    if state.get('compute_fwhm', True): opts.append('FWHM')
                    if state.get('do_gaussian', False): opts.append('1/e²')
                    metric_select.options = opts
                    metric_select.value = metric if metric in opts else opts[0]
                    metric_select.update()

                ui.separator()

                # ====================== Cursor ==========================
                ui.label('Cursor').classes('text-subtitle2 text-bold')
                with ui.element('div').style(
                    'display: grid; '
                    'grid-template-columns: '
                    'max-content max-content minmax(0, 1fr) '
                    'max-content minmax(0, 1fr) minmax(0, 1.25fr) '
                    'auto max-content minmax(0, 0.65fr); '
                    'column-gap: 0.5rem; '
                    'align-items: baseline; '
                    'width: 100%'
                ):
                    ui.label('Position').classes(
                        'text-caption text-grey'
                    )
                    ui.label('X').classes('text-caption text-grey')
                    cursor_x_value_label = ui.label('--').classes(
                        'text-body1'
                    ).style(
                        'min-width: 0; '
                        'font-variant-numeric: tabular-nums; '
                        'white-space: nowrap'
                    )
                    ui.label('Y').classes('text-caption text-grey')
                    cursor_y_value_label = ui.label('--').classes(
                        'text-body1'
                    ).style(
                        'min-width: 0; '
                        'font-variant-numeric: tabular-nums; '
                        'white-space: nowrap'
                    )
                    cursor_pixel_value_label = ui.label('').classes(
                        'text-caption text-grey'
                    ).style(
                        'min-width: 0; '
                        'font-variant-numeric: tabular-nums; '
                        'white-space: nowrap'
                    )
                    ui.separator().props('vertical')
                    ui.label('Gray Value').classes('text-caption text-grey')
                    cursor_gray_value_label = ui.label('--').classes(
                        'text-body1'
                    ).style(
                        'min-width: 0; '
                        'font-variant-numeric: tabular-nums; '
                        'white-space: nowrap'
                    )

                def _set_cursor_readout_labels(frame_pixel, raw_value):
                    cursor_x_value, cursor_y_value, cursor_pixel_value = (
                        _format_cursor_position_values(
                            frame_pixel,
                            state.get('display_unit', 'px'),
                            state.get('pixel_size_um', 2.4),
                        )
                    )
                    cursor_x_value_label.set_text(cursor_x_value)
                    cursor_y_value_label.set_text(cursor_y_value)
                    cursor_pixel_value_label.set_text(cursor_pixel_value)
                    cursor_gray_value_label.set_text(
                        _format_cursor_gray_value(raw_value)
                    )

                ui.separator()

                # ====================== Alignment ========================
                state.setdefault('delta_overlay_mode', 'position')
                with ui.row().classes('items-center gap-1'):
                    ui.label('Alignment').classes('text-subtitle2 text-bold')
                align_labels = {}
                with ui.row().classes('gap-2 items-start'):
                    with ui.column().classes('gap-0').style('min-width: 170px'):
                        align_labels['ref_centroid'] = ui.label('').classes('text-caption')
                        align_labels['ref_width'] = ui.label('').classes('text-caption')
                        align_labels['ref_peak'] = ui.label('').classes('text-caption')
                    with ui.column().classes('gap-0').style('min-width: 120px'):
                        align_labels['dx'] = ui.label('').classes('text-body1')
                        align_labels['dy'] = ui.label('').classes('text-body1')
                    with ui.column().classes('gap-0').style('min-width: 140px'):
                        align_labels['dsz_maj'] = ui.label('').classes('text-body1')
                        align_labels['dsz_min'] = ui.label('').classes('text-body1')
                    with ui.column().classes('gap-0').style('min-width: 80px'):
                        align_labels['dtheta'] = ui.label('').classes('text-body1')
                with ui.row().classes('gap-1 items-center'):
                    ref_btn = ui.button('Set Ref', icon='push_pin',
                                          on_click=snap_overlay).props('flat dense')
                    ui.button('Clear', icon='clear',
                              on_click=clear_snap).props('flat dense')
                    ui.label('Overlay:').classes('text-caption text-grey')
                    delta_overlay_select = ui.select(
                        options={'position': 'ΔXY', 'size': 'ΔSize', 'theta': 'Δθ'},
                        value=state['delta_overlay_mode'],
                    ).classes('w-24').props('dense options-dense')
                    delta_overlay_select.on('update:model-value',
                                            lambda: state.update({
                                                'delta_overlay_mode': delta_overlay_select.value
                                            }))
                    ui.label('Target:').classes('text-caption text-grey')
                    ref_x_input = ui.number('X', value=None, min=0,
                                            format='%.0f').classes('w-16')
                    ref_y_input = ui.number('Y', value=None, min=0,
                                            format='%.0f').classes('w-16')
                    ref_x_input.on('update:model-value', lambda: _set_manual_target())
                    ref_y_input.on('update:model-value', lambda: _set_manual_target())

                ui.separator()

                # ====================== Camera + Background (side by side) ===
                with ui.row().classes('items-start'):
                    with ui.column().classes('gap-1'):
                        ui.label('Camera').classes('text-subtitle2 text-bold')
                        exp_min = state.get('exp_min', 10)
                        exp_max = state.get('exp_max', 500000)
                        with ui.row().classes('gap-1 items-center'):
                            exp_input = ui.number('Exp (us)', value=state['exposure_us'],
                                                  min=exp_min, max=exp_max,
                                                  format='%.0f').classes('w-24')
                            camera_controls.append(exp_input)
                            exp_range_label = ui.label(
                                f'{exp_min:.0f}–{exp_max:.0f}').classes('text-grey text-caption')
                            auto_exp_btn = ui.button('Auto Exp', icon='tune',
                                                      on_click=auto_expose).props('flat dense')
                            camera_controls.append(auto_exp_btn)
                    ui.separator().props('vertical')
                    with ui.column().classes('gap-1'):
                        ui.label('Background').classes('text-subtitle2 text-bold')
                        with ui.row().classes('gap-1 items-center'):
                            bg_status = ui.label('Bg: OFF').classes('text-caption text-grey')
                            bg_cap_btn = ui.button('Bg', icon='dark_mode',
                                                    on_click=capture_bg).props('flat dense')
                            camera_controls.append(bg_cap_btn)
                            ui.button('Clr', icon='light_mode',
                                      on_click=clear_bg).props('flat dense')
                            ui.label('Thr:').classes('text-caption text-grey')
                            thresh_max = state.setdefault('_thresh_max', 255)
                            threshold_input = ui.number(value=state.setdefault('threshold', 0.0),
                                                        min=0, max=thresh_max, format='%.1f').classes('w-18')
                            def _on_thresh():
                                value = threshold_input.value
                                if value is None:
                                    return
                                if value != state.get('threshold', 0.0):
                                    state['threshold'] = value
                                    _reset_average_statistics()
                            threshold_input.on('blur', _on_thresh)

                # ====================== FPS =============================
                ui.separator()
                with ui.row().classes('gap-2 items-center'):
                    fps_label = ui.label('Cam: --').classes('text-bold')
                    ui_fps_label = ui.label('UI: --').classes('text-grey')
                    plot_fps_label = ui.label('Plot: --').classes('text-grey')
                    ui.separator().props('vertical').classes('h-5')
                    saturation_badge = ui.badge(
                        'SAT --', color='grey-6'
                    ).classes('text-caption').style(
                        'min-width: 5.5rem; justify-content: center'
                    )
                    saturation_tooltip = ui.tooltip(
                        'No live frame is available.'
                    )
                    saturation_tooltip.props['target'] = (
                        f'#{saturation_badge.html_id}'
                    )
                    edge_badge = ui.badge(
                        'EDGE --', color='grey-6'
                    ).classes('text-caption').style(
                        'min-width: 6rem; justify-content: center'
                    )
                    edge_tooltip = ui.tooltip(
                        'No live frame is available.'
                    )
                    edge_tooltip.props['target'] = f'#{edge_badge.html_id}'

                ui.separator()

                # X/Y slice profiles (collapsible)
                with ui.expansion(
                    'X / Y Profiles', icon='analytics', value=True
                ).props('dense').classes('w-full q-pa-none'):
                    xy_profile_plot = ui.pyplot(
                        close=False, figsize=(6, 1.35)
                    ).classes('w-full')

                # Histogram (collapsible)
                with ui.expansion(
                    'Histogram', icon='bar_chart', value=True
                ).props('dense').classes('w-full q-pa-none'):
                    hist_plot = ui.pyplot(
                        close=False, figsize=(6, 1.35)
                    ).classes('w-full')

    # Status bar
    with ui.row().classes('w-full text-grey text-caption'):
        status_label = ui.label(state['status_text'])

    # Keyboard shortcuts — use buttons in the UI instead

    # ====== Settings helper functions ======
    def _xform_ref(old_ox, old_oy, new_w, new_h):
        """Transform Ref coordinates from old ROI origin to new ROI origin."""
        snap = state.get('_snap')
        if snap is None:
            return
        st = state['mgr'].get_status()
        new_ox, new_oy = st.offset_x, st.offset_y
        rx = snap['centroid_x'] + old_ox - new_ox
        ry = snap['centroid_y'] + old_oy - new_oy
        if 0 <= rx < new_w and 0 <= ry < new_h:
            snap['centroid_x'] = rx
            snap['centroid_y'] = ry
            ref_x_input.value = rx
            ref_y_input.value = ry
        else:
            state['_snap'] = None
            ref_btn.props(remove='color=secondary')
            ref_x_input.value = None
            ref_y_input.value = None

    async def apply_roi():
        manager = state.get('mgr')
        if state['demo'] or manager is None:
            return
        cx, cy, w, h = int(roi_x.value), int(roi_y.value), int(roi_w.value), int(roi_h.value)
        sw, sh = manager.get_sensor_size()
        if w <= 0 or h <= 0:
            _notify('ROI: width and height must be > 0', type='negative')
            return
        ox, oy = cx - w // 2, cy - h // 2  # center → top-left offset
        if ox < 0 or oy < 0 or ox + w > sw or oy + h > sh:
            _notify(
                f'ROI out of bounds (sensor {sw}x{sh})',
                type='negative',
            )
            return

        def _change_roi():
            old_status = manager.get_status()
            was_streaming = manager.is_streaming
            if was_streaming:
                manager.stop_streaming()
            try:
                actual_roi = manager.set_roi(ox, oy, w, h)
            finally:
                if was_streaming:
                    manager.start_streaming()
            return old_status, actual_roi

        _set_camera_controls_enabled(False)
        try:
            async with operation_lock:
                if manager is not state.get('mgr'):
                    raise RuntimeError('camera changed before ROI write')
                old_status, actual_roi = await run.io_bound(_change_roi)
        except Exception as exc:
            _camera_log(
                f'ROI change failed: {exc.__class__.__name__}: {exc}'
            )
            _notify('ROI change failed; see terminal', type='negative')
            return
        finally:
            if state.get('connection_state') == 'connected':
                _set_camera_controls_enabled(True)

        old_ox, old_oy = old_status.offset_x, old_status.offset_y
        ox, oy, w, h = actual_roi
        _xform_ref(old_ox, old_oy, w, h)
        state['_roi'] = (ox, oy, w, h)
        state['_cursor_frame_pixel'] = None
        state['_cursor_display_geometry'] = None
        state.setdefault('_camera_profile', {})['roi'] = state['_roi']
        state['max_analysis_width'] = min(512, w)
        anal_w.value = state['max_analysis_width']
        _reset_average_statistics()
        actual_cx = ox + w // 2
        actual_cy = oy + h // 2
        if manager._roi_aligned:
            manager._roi_aligned = False
            _notify(
                f'ROI aligned to hardware: {w}x{h} '
                f'center ({actual_cx},{actual_cy})',
                type='warning',
            )
        else:
            _notify(f'ROI: {w}x{h} center ({actual_cx},{actual_cy})')

    async def reset_roi():
        manager = state.get('mgr')
        if state['demo'] or manager is None:
            return

        def _reset_camera_roi():
            old_status = manager.get_status()
            was_streaming = manager.is_streaming
            if was_streaming:
                manager.stop_streaming()
            try:
                manager.reset_roi()
            finally:
                if was_streaming:
                    manager.start_streaming()
            return old_status, manager.get_status()

        _set_camera_controls_enabled(False)
        try:
            async with operation_lock:
                if manager is not state.get('mgr'):
                    raise RuntimeError('camera changed before ROI reset')
                old_status, st = await run.io_bound(_reset_camera_roi)
        except Exception as exc:
            _camera_log(
                f'ROI reset failed: {exc.__class__.__name__}: {exc}'
            )
            _notify('ROI reset failed; see terminal', type='negative')
            return
        finally:
            if state.get('connection_state') == 'connected':
                _set_camera_controls_enabled(True)

        old_ox, old_oy = old_status.offset_x, old_status.offset_y
        roi_x.value = st.width // 2
        roi_y.value = st.height // 2
        roi_w.value = st.width
        roi_h.value = st.height
        _xform_ref(old_ox, old_oy, st.width, st.height)
        state['_roi'] = (0, 0, st.width, st.height)
        state['_cursor_frame_pixel'] = None
        state['_cursor_display_geometry'] = None
        state.setdefault('_camera_profile', {})['roi'] = state['_roi']
        state['max_analysis_width'] = 512
        anal_w.value = 512
        _reset_average_statistics()
        _notify('ROI reset to full sensor')

    def _set_camera_controls_enabled(enabled: bool):
        state['_camera_controls_enabled'] = enabled
        for control in camera_controls:
            if enabled:
                control.enable()
            else:
                control.disable()
        if enabled and state.get('backend') == 'photometrics':
            pf_select.disable()
        if enabled and not state.get('_readout_configs'):
            readout_select.disable()

    def _set_connection_state(new_state: str, detail: str = '',
                              notify_message: str | None = None,
                              notify_type: str = 'info'):
        old_state = state.get('connection_state')
        if old_state == 'connected' and new_state != 'connected':
            _reset_average_statistics()
        if new_state != 'connected':
            state['_cursor_frame_pixel'] = None
            state['_cursor_display_geometry'] = None
        state['connection_state'] = new_state
        state['connection_error'] = detail if new_state != 'connected' else ''
        text = {
            'demo': 'Demo', 'connected': 'Connected', 'checking': 'Checking',
            'reconnecting': 'Reconnecting', 'disconnected': 'Disconnected',
        }.get(new_state, new_state.title())
        badge_text = text
        if new_state == 'reconnecting' and detail:
            badge_text = f"Reconnecting {detail.split(' —', 1)[0]}"
        color = {
            'demo': 'info', 'connected': 'positive', 'checking': 'warning',
            'reconnecting': 'warning', 'disconnected': 'negative',
        }.get(new_state, 'grey')
        connection_badge.set_text(badge_text)
        connection_badge._props['color'] = color
        connection_badge.update()
        if new_state != 'connected':
            state['fps'] = 0.0
            state['_frame_count'] = 0
            state['_fps_start'] = time.time()
            state['status_text'] = f'{text}: {detail}' if detail else text
        elif detail:
            state['status_text'] = detail
        status_label.set_text(state['status_text'])
        _set_camera_controls_enabled(new_state == 'connected')
        if old_state != new_state:
            suffix = f': {detail}' if detail else ''
            _camera_log(f'state {old_state or "unknown"} -> {new_state}{suffix}')
        if notify_message and old_state != new_state:
            _notify(notify_message, type=notify_type)

    def _update_device_options(devices, preserve_id=None):
        device_map.clear()
        labels = []
        for device in devices:
            label = _device_label(device)
            device_map[label] = device
            labels.append(label)
        selected = find_device_by_stable_id(devices, preserve_id)
        selected_label = _device_label(selected) if selected else None
        device_select.set_options(labels, value=selected_label)
        if selected_label is None:
            reconnect_button.disable()
        else:
            reconnect_button.enable()

    def _on_device_selection():
        if device_select.value in device_map:
            reconnect_button.enable()
        else:
            reconnect_button.disable()

    device_select.on('update:model-value', lambda _: _on_device_selection())

    async def _refresh_devices(notify_user=True, preserve_id=None):
        if state['demo']:
            return [], {}
        if notify_user:
            refresh_button.props('loading')
            refresh_button.disable()
        _camera_log('device scan started')
        try:
            async with operation_lock:
                devices, errors = await run.io_bound(
                    enumerate_all_devices_with_errors)
            state['_devices'] = devices
            state['_device_errors'] = errors
            error_text = ('; '.join(f'{name}: {error}'
                                    for name, error in errors.items())
                          if errors else 'none')
            _camera_log(
                f'device scan finished: {len(devices)} found; '
                f'errors={error_text}')
            keep_id = preserve_id
            if keep_id is None:
                selected_info = device_map.get(device_select.value)
                keep_id = (selected_info.stable_id if selected_info else
                           state.get('_current_device_id'))
            _update_device_options(devices, keep_id)
            if notify_user:
                if errors:
                    message = '; '.join(f'{name}: {error}'
                                        for name, error in errors.items())
                    _notify(f'Camera scan warning: {message}', type='warning')
                elif devices:
                    _notify(f'Found {len(devices)} camera(s)', type='positive')
                else:
                    _notify('No cameras found', type='warning')
            return devices, errors
        finally:
            if notify_user:
                refresh_button.props(remove='loading')
                refresh_button.enable()

    state['_refresh_devices'] = _refresh_devices

    def _make_reconnect_snapshot():
        profile = dict(state.get('_camera_profile', {}))
        profile.update({
            'stable_id': state.get('_current_device_id'),
            'exposure_us': state.get('exposure_us'),
            'gain': state.get('gain_db'),
            'roi': state.get('_roi'),
            'pixel_format': state.get('_pixel_format'),
            'bit_depth': state.get('_bit_depth'),
            'readout_config': state.get('_readout_config'),
            'dark_frame': state.get('dark_frame'),
            'background_restored_from_cache': state.get(
                '_background_restored_from_cache', False),
            'background_stale_reasons': list(
                state.get('_background_stale_reasons', [])
            ),
            'snap': dict(state['_snap']) if state.get('_snap') else None,
        })
        return profile

    def _safe_close(manager):
        if manager is None:
            return
        try:
            manager.stop_streaming()
        except Exception as exc:
            print(f'Camera stop failed during reconnect: {exc}')
        try:
            manager.close()
        except Exception as exc:
            print(f'Camera close failed during reconnect: {exc}')

    def _open_camera(device, snapshot=None):
        """Blocking SDK work; called through ``run.io_bound``."""
        manager = get_camera_class(device.backend)()
        warnings = []
        reference_restore_ok = True
        background_restore_ok = True
        try:
            manager.open(device_index=device.index)
            if snapshot:
                readout = snapshot.get('readout_config') or {}
                if readout:
                    try:
                        manager.set_readout_config(
                            port=readout.get('port'),
                            speed_index=readout.get('speed_index'),
                            gain_index=readout.get('gain_index'),
                        )
                    except Exception as exc:
                        background_restore_ok = False
                        warnings.append(f'readout restore failed: {exc}')
                pixel_format = snapshot.get('pixel_format')
                if pixel_format and device.backend != 'photometrics':
                    try:
                        if manager.set_pixel_format(pixel_format) is False:
                            raise RuntimeError('camera rejected the format')
                    except Exception as exc:
                        background_restore_ok = False
                        warnings.append(f'pixel format restore failed: {exc}')
                roi = snapshot.get('roi')
                if roi:
                    try:
                        manager.set_roi(*roi)
                    except Exception as exc:
                        reference_restore_ok = False
                        background_restore_ok = False
                        warnings.append(f'ROI restore failed: {exc}')
                try:
                    if snapshot.get('exposure_us') is not None:
                        manager.set_exposure(float(snapshot['exposure_us']))
                except Exception as exc:
                    background_restore_ok = False
                    warnings.append(f'exposure restore failed: {exc}')
                try:
                    if snapshot.get('gain') is not None:
                        manager.set_gain(snapshot['gain'])
                except Exception as exc:
                    background_restore_ok = False
                    warnings.append(f'gain restore failed: {exc}')
            else:
                manager.reset_roi()

            manager.start_streaming()
            camera_status = manager.get_status()
            roi_data = manager.get_roi()
            formats = manager.get_supported_pixel_formats()
            readout_configs = manager.get_supported_readout_configs()
            current_readout = manager.get_readout_config()
            exposure_limits = manager.get_exposure_limits()
            try:
                gain_info = manager.get_gain_info()
            except Exception:
                gain_info = {'value': 0, 'min': 0, 'max': 30,
                             'step': 0.1, 'label': 'Gain', 'unit': ''}
            reference_compatible = (
                reference_restore_ok and
                (not snapshot or camera_reference_snapshot_compatible(
                    snapshot, camera_status))
            )
            background_compatible = (
                background_restore_ok and
                (not snapshot or camera_background_snapshot_compatible(
                    snapshot, camera_status))
            )
            return {
                'manager': manager,
                'status': camera_status,
                'roi': roi_data,
                'formats': formats,
                'readout_configs': readout_configs,
                'current_readout': current_readout,
                'exposure_limits': exposure_limits,
                'gain_info': gain_info,
                'reference_compatible': reference_compatible,
                'background_compatible': background_compatible,
                'warnings': warnings,
            }
        except Exception:
            _safe_close(manager)
            raise

    def _restore_reference_widgets(snapshot):
        snap = state.get('_snap')
        if snap:
            ref_btn.props('color=secondary')
            if snap.get('_manual'):
                ref_x_input.value = snap['centroid_x']
                ref_y_input.value = snap['centroid_y']
            else:
                ref_x_input.value = None
                ref_y_input.value = None
        else:
            ref_btn.props(remove='color=secondary')
            ref_x_input.value = None
            ref_y_input.value = None

    def _apply_connected_camera(device, result, snapshot=None, *,
                                camera_changed=False,
                                restored_from_cache=False):
        _reset_average_statistics()
        manager = result['manager']
        st = result['status']
        state['mgr'] = manager
        state['camera_index'] = device.index
        state['backend'] = device.backend
        state['_current_device_id'] = device.stable_id
        state['_current_device_info'] = device
        state['_roi'] = (st.offset_x, st.offset_y, st.width, st.height)
        state['_pixel_format'] = st.pixel_format
        state['_bit_depth'] = st.bit_depth or 8
        state['_readout_config'] = result['current_readout']
        state['_readout_configs'] = result['readout_configs']
        state['_sensor_size'] = (
            st.sensor_width or st.width,
            st.sensor_height or st.height,
        )
        state['sensor_label'] = f'Sensor: {st.sensor_width}×{st.sensor_height}'

        cleared = []
        restored = []
        if snapshot:
            reference_compatible = result['reference_compatible']
            background_compatible = result['background_compatible']

            if background_compatible:
                state['dark_frame'] = snapshot.get('dark_frame')
                state['_background_stale_reasons'] = list(
                    snapshot.get('background_stale_reasons', [])
                )
                state['_background_restored_from_cache'] = bool(
                    snapshot.get('dark_frame') is not None and
                    (restored_from_cache or snapshot.get(
                        'background_restored_from_cache', False))
                )
                if (restored_from_cache and
                        snapshot.get('dark_frame') is not None):
                    restored.append('background')
            else:
                state['dark_frame'] = None
                state['_background_restored_from_cache'] = False
                state['_background_stale_reasons'] = []
                if snapshot.get('dark_frame') is not None:
                    cleared.append('background')
            if reference_compatible:
                state['_snap'] = snapshot.get('snap')
                if restored_from_cache and snapshot.get('snap') is not None:
                    restored.append('alignment reference')
            else:
                state['_snap'] = None
                if snapshot.get('snap') is not None:
                    cleared.append('alignment reference')
        else:
            state['dark_frame'] = None
            state['_background_restored_from_cache'] = False
            state['_background_stale_reasons'] = []
            state['_snap'] = None

        if snapshot is None or camera_changed:
            state['_latest_result'] = None
        state['_cursor_frame_pixel'] = None
        state['_cursor_display_geometry'] = None

        bg_status.set_text(_background_status_text())
        _restore_reference_widgets(snapshot)

        from beam_profiler.utils import max_value_for_bit_depth
        state['_thresh_max'] = max_value_for_bit_depth(state['_bit_depth'])
        threshold_input.max = state['_thresh_max']
        threshold_input.update()

        state['exposure_us'] = st.exposure_us or state.get('exposure_us', 10000)
        exp_input.value = state['exposure_us']
        exp_min, exp_max = result['exposure_limits']
        state['exp_min'], state['exp_max'] = exp_min, exp_max
        exp_input.min, exp_input.max = exp_min, exp_max
        exp_input.update()
        exp_range_label.set_text(f'{exp_min:.0f}–{exp_max:.0f}')

        gain_info = result['gain_info']
        state['gain_db'] = float(gain_info.get('value', 0))
        state['gain_step'] = gain_info.get('step', 0.1)
        state['gain_min'] = gain_info.get('min', 0)
        state['gain_max'] = gain_info.get('max', 30)
        gain_input.value = state['gain_db']
        gain_input.min, gain_input.max = state['gain_min'], state['gain_max']
        step = state['gain_step']
        gain_input.precision = 0 if step >= 1 else 1
        gain_input.format = '%d' if step >= 1 else '%.1f'
        gain_input._props['step'] = step
        gain_input.update()

        roi_data = result['roi']
        roi_x.value = roi_data['offset_x'] + roi_data['width'] // 2
        roi_y.value = roi_data['offset_y'] + roi_data['height'] // 2
        roi_w.value = roi_data['width']
        roi_h.value = roi_data['height']
        formats = result['formats']
        pf_select.set_options({item['symbolic']: item['symbolic'] for item in formats},
                              value=st.pixel_format)

        readout_cfgs = result['readout_configs']
        state['_rc_map'] = {}
        if readout_cfgs:
            rc_labels = []
            for config in readout_cfgs:
                label = (f"{config['speed_name']} | {config['gain_name']} | "
                         f"{config['bit_depth']}-bit")
                rc_labels.append(label)
                state['_rc_map'][label] = config
            current = result['current_readout']
            current_label = (f"{current.get('speed_name', '')} | "
                             f"{current.get('gain_name', '')} | "
                             f"{current.get('bit_depth', '')}-bit")
            readout_select.set_options(
                rc_labels,
                value=current_label if current_label in rc_labels else rc_labels[0],
            )
            readout_label.set_visibility(True)
            readout_select.set_visibility(True)
        else:
            readout_label.set_visibility(False)
            readout_select.set_visibility(False)

        if not snapshot or camera_changed:
            pixel_size = PIXEL_SIZE_UM.get(st.device_model)
            if pixel_size is not None:
                state['pixel_size_um'] = pixel_size
                state['display_unit'] = 'um'
                pixel_size_input.value = pixel_size
                unit_select.value = 'µm'
            else:
                state['pixel_size_um'] = 2.4
                state['display_unit'] = 'px'
                pixel_size_input.value = 2.4
                unit_select.value = 'px'

        state['_camera_profile'] = {
            'roi': state['_roi'], 'pixel_format': st.pixel_format,
            'bit_depth': state['_bit_depth'],
            'readout_config': result['current_readout'],
        }
        status_text = (f"[{st.backend}] {st.device_model} | {st.width}x{st.height} | "
                       f"{st.pixel_format} | {st.transport}")
        _set_connection_state('connected', status_text)
        state['_frame_count'] = 0
        state['_fps_start'] = time.time()
        _update_device_options(state.get('_devices', []), device.stable_id)
        if device.stable_id is None and _device_label(device) in device_map:
            device_select.value = _device_label(device)
            reconnect_button.enable()
        print(f'Camera ready: {st.device_model}  S/N:{st.device_serial}  '
              f'{st.width}x{st.height}  {st.pixel_format}  {st.transport}')
        if result['warnings']:
            _notify('Connected with restore warnings: ' + '; '.join(result['warnings']),
                    type='warning')
        if restored_from_cache:
            target_id = device.stable_id or 'unavailable'
            restored_text = ', '.join(restored) if restored else 'none'
            cleared_text = ', '.join(cleared) if cleared else 'none'
            _camera_log(
                f'manual camera state restore: target={target_id}; '
                f'restored={restored_text}; '
                f'cleared={cleared_text}')
            warning = camera_state_restore_warning(restored, cleared)
            if warning:
                _notify(warning, type='warning')
        elif cleared:
            _notify('Cleared incompatible ' + ' and '.join(cleared), type='warning')

    async def reconnect(selected_device=None):
        if state['demo']:
            return
        device = selected_device or device_map.get(device_select.value)
        if device is None:
            _notify('Select a camera first', type='warning')
            return
        state['_recovery_generation'] += 1
        source_device = state.get('_current_device_info')
        source_snapshot = _make_reconnect_snapshot()
        devices = state.get('_devices', [])
        source_cache_id = unique_device_stable_id(devices, source_device)
        target_cache_id = unique_device_stable_id(devices, device)
        snapshots_by_id = state['_camera_snapshots_by_stable_id']
        if source_cache_id:
            snapshots_by_id[source_cache_id] = source_snapshot
        same_camera = bool(
            source_cache_id and target_cache_id and
            source_cache_id == target_cache_id
        )
        target_snapshot = (
            source_snapshot if same_camera else
            snapshots_by_id.get(target_cache_id)
            if target_cache_id else None
        )
        restored_from_cache = bool(not same_camera and target_snapshot)
        camera_changed = not same_camera
        identity_warnings = []
        has_source_image_state = bool(
            source_snapshot.get('snap') is not None or
            source_snapshot.get('dark_frame') is not None
        )
        if camera_changed and source_device is not None:
            if source_cache_id is None and has_source_image_state:
                identity_warnings.append(
                    'Current camera Ref/background cannot be remembered '
                    'because its identity is unavailable or ambiguous.'
                )
        if target_cache_id is None:
            identity_warnings.append(
                'Selected camera Ref/background cannot be remembered '
                'because its identity is unavailable or ambiguous.'
            )
        _camera_log(
            f'manual reconnect requested: backend={device.backend}, '
            f'index={device.index}, '
            f'stable_id={device.stable_id or "unavailable"}; '
            f'source={source_snapshot.get("stable_id") or "unavailable"}; '
            f'camera_changed={camera_changed}; '
            f'target_cache={"hit" if restored_from_cache else "miss"}')
        _set_connection_state('checking', 'opening selected camera')
        reconnect_button.props('loading')
        reconnect_button.disable()
        result = None
        try:
            async with operation_lock:
                old_manager = state.get('mgr')
                state['mgr'] = None
                await run.io_bound(_safe_close, old_manager)
                result = await run.io_bound(
                    _open_camera, device, target_snapshot)
            _apply_connected_camera(
                device, result, target_snapshot,
                camera_changed=camera_changed,
                restored_from_cache=restored_from_cache)
            if target_cache_id:
                snapshots_by_id[target_cache_id] = _make_reconnect_snapshot()
            _camera_log(
                f'manual reconnect succeeded: '
                f'stable_id={device.stable_id or "unavailable"}')
            if identity_warnings:
                _notify(' '.join(identity_warnings), type='warning')
            _notify(f'Connected: [{device.backend}] {result["status"].device_model}',
                    type='positive')
        except Exception as exc:
            failed_manager = result.get('manager') if result else state.get('mgr')
            if failed_manager is not None:
                state['mgr'] = None
                await run.io_bound(_safe_close, failed_manager)
            _camera_log(f'manual reconnect failed: {exc}')
            _set_connection_state(
                'disconnected', str(exc),
                f'Connection failed: {exc}', 'negative')
        finally:
            reconnect_button.props(remove='loading')
            if device_select.value in device_map:
                reconnect_button.enable()

    state['_reconnect'] = reconnect

    async def _auto_recover(reason: str, generation: int):
        snapshot = _make_reconnect_snapshot()
        target_id = snapshot.get('stable_id')
        if not target_id:
            _camera_log(
                f'automatic reconnect unavailable: {reason}; '
                'device has no stable serial number or MAC')
            async with operation_lock:
                old_manager = state.get('mgr')
                state['mgr'] = None
                await run.io_bound(_safe_close, old_manager)
            _set_connection_state(
                'disconnected', 'camera has no stable serial number or MAC',
                'Camera disconnected; automatic reconnect is unavailable for this device',
                'negative')
            if state.get('_recovery_task') is asyncio.current_task():
                state['_recovery_task'] = None
            return
        _set_connection_state(
            'checking', reason,
            f'Camera fault detected: {reason}', 'warning')
        _camera_log(
            f'automatic recovery started: reason={reason}; target={target_id}; '
            f'attempts={len(RECONNECT_ATTEMPT_DELAYS)}; '
            f'window={RECONNECT_ATTEMPT_DELAYS[-1]:.0f}s')
        try:
            _camera_log('closing stale camera handle')
            async with operation_lock:
                old_manager = state.get('mgr')
                state['mgr'] = None
                await run.io_bound(_safe_close, old_manager)
            _camera_log('stale camera handle closed')
            previous_delay = 0.0
            last_error = reason
            total_attempts = len(RECONNECT_ATTEMPT_DELAYS)
            for attempt, absolute_delay in enumerate(RECONNECT_ATTEMPT_DELAYS, 1):
                delay = absolute_delay - previous_delay
                previous_delay = absolute_delay
                if delay > 0:
                    await asyncio.sleep(delay)
                if generation != state.get('_recovery_generation'):
                    _camera_log('automatic recovery cancelled by a newer operation')
                    return
                _set_connection_state(
                    'reconnecting',
                    f'{attempt}/{total_attempts} — {last_error}')
                _camera_log(
                    f'automatic reconnect attempt {attempt}/{total_attempts} '
                    f'(t={absolute_delay:.0f}s): scanning for {target_id}')
                devices, errors = await _refresh_devices(
                    notify_user=False, preserve_id=target_id)
                if generation != state.get('_recovery_generation'):
                    _camera_log('automatic recovery cancelled after device scan')
                    return
                device = find_device_by_stable_id(devices, target_id)
                if device is None:
                    last_error = ('original camera not found' if not errors else
                                  '; '.join(f'{name}: {error}'
                                            for name, error in errors.items()))
                    _camera_log(
                        f'automatic reconnect attempt {attempt}/{total_attempts}: '
                        f'{last_error}')
                    continue
                result = None
                try:
                    _camera_log(
                        f'original camera found at [{device.backend}] index '
                        f'{device.index}; opening')
                    async with operation_lock:
                        result = await run.io_bound(_open_camera, device, snapshot)
                    if generation != state.get('_recovery_generation'):
                        await run.io_bound(_safe_close, result['manager'])
                        return
                    _apply_connected_camera(device, result, snapshot)
                    _camera_log(
                        f'automatic reconnect succeeded on attempt '
                        f'{attempt}/{total_attempts}: {target_id}')
                    _notify('Camera reconnected automatically', type='positive')
                    return
                except Exception as exc:
                    failed_manager = (result.get('manager') if result else
                                      state.get('mgr'))
                    if failed_manager is not None:
                        state['mgr'] = None
                        await run.io_bound(_safe_close, failed_manager)
                    last_error = str(exc)
                    _camera_log(
                        f'automatic reconnect attempt {attempt}/{total_attempts} '
                        f'failed while opening: {last_error}')
            _camera_log(
                f'automatic recovery exhausted after {total_attempts} attempts '
                f'over {RECONNECT_ATTEMPT_DELAYS[-1]:.0f}s: {last_error}')
            _set_connection_state(
                'disconnected', f'automatic reconnect failed: {last_error}',
                'Automatic reconnect failed. Replug the camera, then click Refresh and Reconnect.',
                'negative')
        finally:
            if state.get('_recovery_task') is asyncio.current_task():
                state['_recovery_task'] = None

    def _check_camera_health():
        if state['demo'] or state.get('connection_state') != 'connected':
            return
        if operation_lock.locked():
            return
        manager = state.get('mgr')
        if manager is None:
            return
        health = manager.get_acquisition_health()
        reason = acquisition_fault_reason(
            health, state.get('exposure_us', 10000.0))
        if reason is None:
            return
        task = state.get('_recovery_task')
        if task is not None and not task.done():
            return
        state['_recovery_generation'] += 1
        generation = state['_recovery_generation']
        reference = health.last_frame_time or health.stream_started_time
        frame_age = (time.monotonic() - reference
                     if reference is not None else float('nan'))
        _camera_log(
            f'fault detected: {reason}; frame_age={frame_age:.1f}s; '
            f'consecutive_errors={health.consecutive_errors}; '
            f'thread_alive={health.thread_alive}')
        task = asyncio.create_task(_auto_recover(reason, generation))
        state['_recovery_task'] = task

        def _recovery_done(completed_task):
            try:
                completed_task.result()
            except asyncio.CancelledError:
                _camera_log('automatic recovery task cancelled')
            except Exception as exc:
                _camera_log(
                    f'automatic recovery task crashed: '
                    f'{exc.__class__.__name__}: {exc}')
                _set_connection_state(
                    'disconnected', f'recovery task failed: {exc}',
                    'Automatic reconnect stopped unexpectedly; click Refresh and Reconnect.',
                    'negative')

        task.add_done_callback(_recovery_done)

    state['_check_camera_health'] = _check_camera_health
    health_timer = ui.timer(1.0, _check_camera_health)

    # Populate camera-specific controls for the manager opened at startup.
    initial_manager = state.get('mgr')
    initial_device = state.get('_current_device_info')
    if initial_manager is not None and initial_device is not None:
        try:
            initial_status = initial_manager.get_status()
            initial_result = {
                'manager': initial_manager,
                'status': initial_status,
                'roi': initial_manager.get_roi(),
                'formats': initial_manager.get_supported_pixel_formats(),
                'readout_configs': initial_manager.get_supported_readout_configs(),
                'current_readout': initial_manager.get_readout_config(),
                'exposure_limits': initial_manager.get_exposure_limits(),
                'gain_info': initial_manager.get_gain_info(),
                'reference_compatible': True,
                'background_compatible': True,
                'warnings': [],
            }
            initial_snapshot = _make_reconnect_snapshot()
            _apply_connected_camera(initial_device, initial_result, initial_snapshot)
        except Exception as exc:
            print(f'Failed to initialise camera controls: {exc}')
            _set_connection_state('connected', state.get('status_text', 'Connected'))
    else:
        _set_camera_controls_enabled(False)

    # ====== Sync exposure/gain to camera ======

    async def on_exp_input():
        v = exp_input.value
        if v is None:
            return
        manager = state.get('mgr')
        if manager is None:
            return
        previous = float(state.get('exposure_us', v))
        _set_camera_controls_enabled(False)
        try:
            async with operation_lock:
                if manager is not state.get('mgr'):
                    raise RuntimeError('camera changed before exposure write')
                actual = await run.io_bound(
                    manager.set_exposure,
                    float(v),
                )
            state['exposure_us'] = float(actual)
            exp_input.value = state['exposure_us']
            if not math.isclose(
                state['exposure_us'],
                previous,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):
                _mark_background_stale('exposure change')
            _reset_average_statistics()
        except Exception as exc:
            exp_input.value = previous
            _camera_log(
                f'exposure write failed: {exc.__class__.__name__}: {exc}'
            )
            _notify(
                'Exposure change failed; see terminal for details',
                type='negative',
            )
        finally:
            if state.get('connection_state') == 'connected':
                _set_camera_controls_enabled(True)

    async def on_gain_input():
        v = gain_input.value
        if v is None:
            return
        manager = state.get('mgr')
        if manager is None:
            return
        previous = float(state.get('gain_db', v))
        _set_camera_controls_enabled(False)
        try:
            async with operation_lock:
                if manager is not state.get('mgr'):
                    raise RuntimeError('camera changed before gain write')
                await run.io_bound(manager.set_gain, v)
                actual = await run.io_bound(manager.get_gain)
            state['gain_db'] = float(actual)
            gain_input.value = state['gain_db']
            if not math.isclose(
                state['gain_db'],
                previous,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):
                _mark_background_stale('gain change')
            _reset_average_statistics()
        except Exception as exc:
            gain_input.value = previous
            _camera_log(
                f'gain write failed: {exc.__class__.__name__}: {exc}'
            )
            _notify(
                'Gain change failed; see terminal for details',
                type='negative',
            )
        finally:
            if state.get('connection_state') == 'connected':
                _set_camera_controls_enabled(True)

    def _format_delta_overlay_text(result, snap):
        unit = state.get('display_unit', 'px')
        factor = state.get('pixel_size_um', 2.4)
        unit_label = 'µm' if unit == 'um' else unit

        def _conv(val_px):
            if unit == 'px':
                return val_px
            return val_px * (factor if unit == 'um' else factor / 1000.0)

        mode = state.get('delta_overlay_mode', 'position')
        metric = state.get('display_metric', 'D4σ')
        show_gauss = state.get('do_gaussian', False)

        if mode == 'size':
            if snap.get('_manual'):
                return 'ΔSize N/A'
            if metric == 'FWHM':
                dx = result.fwhm_x - snap['fwhm_x']
                dy = result.fwhm_y - snap['fwhm_y']
                return f'ΔFWHM X/Y {_conv(dx):+.1f}, {_conv(dy):+.1f} {unit_label}'
            if metric == '1/e²' and show_gauss:
                if (result.gauss_r2 <= 0
                        or snap.get('gauss_r2', 0) <= 0):
                    return 'ΔSize N/A'
                dmaj = 2.0 * (result.gauss_wx - snap['gauss_wx'])
                dmin = 2.0 * (result.gauss_wy - snap['gauss_wy'])
                return (f'Δ1/e² Diameter Maj/Min '
                        f'{_conv(dmaj):+.1f}, {_conv(dmin):+.1f} {unit_label}')
            else:
                dmaj = result.d4sigma_wx - snap['d4sigma_wx']
                dmin = result.d4sigma_wy - snap['d4sigma_wy']
            return f'ΔMaj/Min {_conv(dmaj):+.1f}, {_conv(dmin):+.1f} {unit_label}'

        if mode == 'theta':
            if snap.get('_manual'):
                return 'Δθ N/A'
            if metric == '1/e²' and show_gauss:
                if (result.gauss_r2 <= 0
                        or snap.get('gauss_r2', 0) <= 0):
                    return 'Δθ N/A'
                t_cur = result.gauss_theta
                t_ref = snap['gauss_theta']
            else:
                t_cur = result.d4sigma_theta
                t_ref = snap['d4sigma_theta']
            return f'Δθ {image_axis_angle_difference_degrees(t_cur, t_ref):.1f}°'

        dx = result.centroid_x - snap['centroid_x']
        dy = result.centroid_y - snap['centroid_y']
        return f'ΔXY {_conv(dx):+.1f}, {_conv(dy):+.1f} {unit_label}'

    def _save_config():
        mgr = state.get('mgr')
        if not mgr:
            return
        try:
            path = _save_camera_config(mgr)
        except Exception as exc:
            print(f'[config] save failed: {exc}', flush=True)
            ui.notify('Config save failed; see terminal for details',
                      type='negative')
            return
        ui.notify(f'Config saved to {path.relative_to(PROJECT_ROOT)}',
                  type='positive')

    def _load_config():
        mgr = state.get('mgr')
        if not mgr:
            return
        try:
            path = _load_camera_config(mgr)
        except Exception as exc:
            print(f'[config] load failed: {exc}', flush=True)
            ui.notify('Config load failed; see terminal for details',
                      type='negative')
            return
        _mark_background_stale('camera config load')
        _reset_average_statistics()
        ui.notify(f'Config loaded from {path.relative_to(PROJECT_ROOT)}',
                  type='positive')

    exp_input.on('blur', on_exp_input)
    gain_input.on('blur', on_gain_input)

    # ==================================================================
    # Main update loop
    # ==================================================================

    def update_loop():
        # Track UI refresh rate (exponential moving average)
        now = time.time()
        last_ui = state.get('_last_ui_time')
        if last_ui is not None:
            dt = now - last_ui
            if dt > 0:
                alpha = 0.3
                prev = state.get('_ui_fps', 0.0)
                inst = 1.0 / dt
                state['_ui_fps'] = alpha * inst + (1 - alpha) * prev if prev > 0 else inst
        state['_last_ui_time'] = now

        # Read latest analysis result from background thread
        if state['demo']:
            average_reset_generation = state.get(
                '_average_reset_generation', 0
            )
            result = demo_frame()
            state['_demo_average_sequence'] = (
                state.get('_demo_average_sequence', 0) + 1
            )
            _record_average_result(
                ('demo', state['_demo_average_sequence']),
                result,
                average_reset_generation,
            )
        else:
            result = state.get('_latest_result')
        update_fps()

        fps_label.set_text(f'Cam: {state["fps"]:.1f} fps')
        ui_fps_label.set_text(f'UI: {state.get("_ui_fps", 0):.1f}')
        plot_fps_label.set_text(f'Plot: {state.get("_plot_fps", 0):.1f}')
        live_warning_result = (
            result
            if state['demo']
            or state.get('connection_state') == 'connected'
            else None
        )
        saturation_content, edge_content = (
            measurement_warning_badge_content(
                live_warning_result,
                state.get('_roi'),
                state.get('_sensor_size'),
            )
        )
        saturation_text, saturation_color, saturation_help = (
            saturation_content
        )
        edge_text, edge_color, edge_help = edge_content
        saturation_badge.set_text(saturation_text)
        saturation_badge._props['color'] = saturation_color
        saturation_badge.update()
        saturation_tooltip.set_text(saturation_help)
        edge_badge.set_text(edge_text)
        edge_badge._props['color'] = edge_color
        edge_badge.update()
        edge_tooltip.set_text(edge_help)
        # Auto-exposure notification (set by background thread)
        ae_notification = state.pop('_ae_done', None)
        if ae_notification:
            message, notification_type = ae_notification
            ui.notify(message, type=notification_type)
        if state.pop('_bg_status_dirty', False):
            bg_status.set_text(_background_status_text())
        status_label.set_text(state['status_text'])

        average_enabled = state.get('average_enabled', False)
        average_snapshot = state.get('_average_snapshot')
        average_badge.set_visibility(average_enabled)
        if average_enabled:
            sample_count = (
                average_snapshot.sample_count
                if average_snapshot is not None else 0
            )
            average_badge.set_text(
                f'AVG {sample_count}/{state["average_window_size"]}'
            )

        if result is None:
            state['_presented_result'] = None
            state['_cursor_frame_pixel'] = None
            state['_cursor_display_geometry'] = None
            _set_cursor_readout_labels(None, None)
            return
        if average_enabled and average_snapshot is not None:
            result = apply_averaged_statistics(result, average_snapshot)
        state['_presented_result'] = result

        # Downscale frame for display
        frame = result.frame
        if frame is None:
            state['_cursor_frame_pixel'] = None
            state['_cursor_display_geometry'] = None
            _set_cursor_readout_labels(None, None)
            return
        # Fit within both width and height limits — choose the tighter constraint
        import cv2
        max_w = state.get('_display_max_w')
        max_h = state.get('_display_max_h')
        if max_w is None or max_h is None:
            state['_cursor_frame_pixel'] = None
            state['_cursor_display_geometry'] = None
            _set_cursor_readout_labels(None, None)
            return  # measurement not done yet — show nothing
        h, w = frame.shape
        scale = min(max_w / w, max_h / h)
        target_w = max(int(w * scale), 1)
        target_h = max(int(h * scale), 1)
        if (target_w, target_h) != (w, h):
            interp = cv2.INTER_NEAREST if scale > 1.0 else cv2.INTER_AREA
            ds = cv2.resize(frame, (target_w, target_h), interpolation=interp)
        else:
            ds = frame
        ds_h, ds_w = ds.shape[:2]

        display_geometry = (ds_w, ds_h, w, h)
        if display_geometry != state.get('_cursor_display_geometry'):
            state['_cursor_frame_pixel'] = None
        state['_cursor_display_geometry'] = display_geometry

        cursor_readout_enabled = (
            state['demo']
            or state.get('connection_state') == 'connected'
        )
        if cursor_readout_enabled:
            cursor_frame_pixel = state.get('_cursor_frame_pixel')
            cursor_raw_value = _sample_raw_frame_pixel_value(
                frame, cursor_frame_pixel
            )
            _set_cursor_readout_labels(
                cursor_frame_pixel,
                cursor_raw_value,
            )
        else:
            state['_cursor_frame_pixel'] = None
            _set_cursor_readout_labels(None, None)

        # Scale analysis coordinates to display size
        scale_x = ds_w / frame.shape[1]
        scale_y = ds_h / frame.shape[0]

        # Build scaled result for overlay
        from beam_profiler.beam_analysis import BeamResult
        scaled = BeamResult(
            centroid_x=result.centroid_x * scale_x,
            centroid_y=result.centroid_y * scale_y,
            gauss_cx=result.gauss_cx * scale_x,
            gauss_cy=result.gauss_cy * scale_y,
            gauss_wx=result.gauss_wx * scale_x,
            gauss_wy=result.gauss_wy * scale_y,
            gauss_theta=result.gauss_theta,
            gauss_amplitude=result.gauss_amplitude,
            gauss_offset=result.gauss_offset,
            gauss_r2=result.gauss_r2,
            d4sigma_wx=result.d4sigma_wx * scale_x,
            d4sigma_wy=result.d4sigma_wy * scale_y,
            d4sigma_theta=result.d4sigma_theta,
            fwhm_x=result.fwhm_x * scale_x,
            fwhm_y=result.fwhm_y * scale_y,
            peak_fluence=result.peak_fluence,
            total_power=result.total_power,
            ellipticity=result.ellipticity,
            saturated_pixel_count=result.saturated_pixel_count,
            clipped_edges=result.clipped_edges,
        )

        # Render 2D display
        rgba = frame_to_rgba(ds, cmap_name=state['cmap'])
        # JPEG-encode via OpenCV (no PIL dependency)
        import cv2
        _, jpg = cv2.imencode('.jpg', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR),
                              [cv2.IMWRITE_JPEG_QUALITY, 75])
        import base64
        data_uri = 'data:image/jpeg;base64,' + base64.b64encode(jpg.tobytes()).decode()
        beam_image.set_source(data_uri)

        # SVG overlay — snapshot (bottom layer) then live (on top)
        snap = state.get('_snap')
        if snap is not None:
            from beam_profiler.beam_analysis import BeamResult as BR
            snap_scaled = BR(
                centroid_x=snap['centroid_x'] * scale_x,
                centroid_y=snap['centroid_y'] * scale_y,
                gauss_cx=0, gauss_cy=0, gauss_amplitude=0, gauss_offset=0,
                gauss_wx=snap['gauss_wx'] * scale_x,
                gauss_wy=snap['gauss_wy'] * scale_y,
                gauss_theta=snap['gauss_theta'],
                gauss_r2=snap['gauss_r2'],
                d4sigma_wx=snap['d4sigma_wx'] * scale_x,
                d4sigma_wy=snap['d4sigma_wy'] * scale_y,
                d4sigma_theta=snap['d4sigma_theta'],
                fwhm_x=snap['fwhm_x'] * scale_x,
                fwhm_y=snap['fwhm_y'] * scale_y,
                peak_fluence=0, total_power=0, ellipticity=0,
            )
            svg = make_svg_overlay(snap_scaled, ds_w, ds_h,
                                   cross='magenta', ellipse_c='magenta',
                                   axis_c='magenta', width='1.5')
            svg += make_svg_overlay(scaled, ds_w, ds_h)
            delta_text = _format_delta_overlay_text(result, snap)
            fs = state.get('delta_font', 84)
            svg += (f'<text x="12" y="{fs * 1.2}" font-size="{fs}" font-weight="bold" '
                    f'fill="white" stroke="black" stroke-width="3" '
                    f'paint-order="stroke">{delta_text}</text>')
        else:
            svg = make_svg_overlay(scaled, ds_w, ds_h)
        beam_image.set_content(svg)

        # Update Results values separately from their visual field labels.
        r = result
        unit = state.get('display_unit', 'px')
        factor = state.get('pixel_size_um', 2.4)
        unit_label = 'µm' if unit == 'um' else unit
        def _conv(val_px):
            return _convert_pixels_to_display_unit(val_px, unit, factor)

        metric = state.get('display_metric', 'D4σ')
        show_gauss = state.get('do_gaussian', False)

        # Centroid
        results_labels['centroid'].set_text(
            f'({_conv(r.centroid_x):.1f}, '
            f'{_conv(r.centroid_y):.1f}) {unit_label}'
        )

        # Major/Minor/Theta — format depends on metric
        if metric == 'FWHM':
            results_name_labels['major'].set_text('FWHM X')
            results_name_labels['minor'].set_text('FWHM Y')
            results_labels['major'].set_text(
                f'{_conv(r.fwhm_x):.2f} {unit_label}'
            )
            results_labels['minor'].set_text(
                f'{_conv(r.fwhm_y):.2f} {unit_label}'
            )
            results_name_labels['theta'].set_text('')
            results_labels['theta'].set_text('')
        elif metric == '1/e²' and show_gauss:
            results_name_labels['major'].set_text(
                '1/e² Diameter Major'
            )
            results_name_labels['minor'].set_text(
                '1/e² Diameter Minor'
            )
            results_name_labels['theta'].set_text('θ')
            if r.gauss_r2 > 0:
                results_labels['major'].set_text(
                    f'{_conv(2.0 * r.gauss_wx):.2f} {unit_label}')
                results_labels['minor'].set_text(
                    f'{_conv(2.0 * r.gauss_wy):.2f} {unit_label}')
                results_labels['theta'].set_text(
                    f'{image_axis_angle_degrees(r.gauss_theta):.1f}°')
            else:
                results_labels['major'].set_text('N/A')
                results_labels['minor'].set_text('N/A')
                results_labels['theta'].set_text('N/A')
        else:  # D4σ
            results_name_labels['major'].set_text('Major')
            results_name_labels['minor'].set_text('Minor')
            results_name_labels['theta'].set_text('θ')
            results_labels['major'].set_text(
                f'{_conv(r.d4sigma_wx):.2f} {unit_label}'
            )
            results_labels['minor'].set_text(
                f'{_conv(r.d4sigma_wy):.2f} {unit_label}'
            )
            results_labels['theta'].set_text(
                f'{image_axis_angle_degrees(r.d4sigma_theta):.1f}°')

        # Ellipticity + Peak + Power
        results_labels['ellipt'].set_text(f'{r.ellipticity:.4f}')
        results_labels['peak'].set_text(f'{r.peak_fluence:.0f}')
        results_labels['power'].set_text(f'{r.total_power:.0f}')

        # R² (only Gaussian fit)
        if show_gauss:
            results_name_labels['r2'].set_text('R²')
            results_labels['r2'].set_text(
                f'{r.gauss_r2:.4f}' if r.gauss_r2 > 0 else 'N/A'
            )
        else:
            results_name_labels['r2'].set_text('')
            results_labels['r2'].set_text('')

        # Update alignment info
        snap = state.get('_snap')
        if snap is not None:
            a = align_labels
            if metric == 'FWHM':
                a['ref_centroid'].set_text(
                    f'Ref  ({_conv(snap["centroid_x"]):.1f}, {_conv(snap["centroid_y"]):.1f})')
                a['ref_width'].set_text(
                    f'FWHM {_conv(snap["fwhm_x"]):.1f}×{_conv(snap["fwhm_y"]):.1f}')
            elif metric == '1/e²' and show_gauss:
                a['ref_centroid'].set_text(
                    f'Ref  ({_conv(snap["centroid_x"]):.1f}, {_conv(snap["centroid_y"]):.1f})')
                if snap.get('gauss_r2', 0) > 0:
                    a['ref_width'].set_text(
                        f'1/e² Diameter '
                        f'{_conv(2.0 * snap["gauss_wx"]):.1f}×'
                        f'{_conv(2.0 * snap["gauss_wy"]):.1f}  '
                        f'θ '
                        f'{image_axis_angle_degrees(snap["gauss_theta"]):.1f}°')
                else:
                    a['ref_width'].set_text('1/e² Diameter N/A')
            else:
                a['ref_centroid'].set_text(
                    f'Ref  ({_conv(snap["centroid_x"]):.1f}, {_conv(snap["centroid_y"]):.1f})')
                a['ref_width'].set_text(
                    f'D4σ {_conv(snap["d4sigma_wx"]):.1f}×{_conv(snap["d4sigma_wy"]):.1f}  '
                    f'θ {image_axis_angle_degrees(snap["d4sigma_theta"]):.1f}°')
            a['ref_peak'].set_text(f'Peak {snap["peak_fluence"]:.0f}')
            # Delta
            dx = r.centroid_x - snap['centroid_x']
            dy = r.centroid_y - snap['centroid_y']
            a['dx'].set_text(f'Δx {_conv(dx):+.1f} {unit_label}')
            a['dy'].set_text(f'Δy {_conv(dy):+.1f} {unit_label}')
            if snap.get('_manual'):
                a['dsz_maj'].set_text(''); a['dsz_min'].set_text('')
                a['dtheta'].set_text('')
            elif metric == 'FWHM':
                dsz_x = r.fwhm_x - snap['fwhm_x']
                dsz_y = r.fwhm_y - snap['fwhm_y']
                a['dsz_maj'].set_text(f'ΔFWHM X {_conv(dsz_x):+.1f} {unit_label}')
                a['dsz_min'].set_text(f'ΔFWHM Y {_conv(dsz_y):+.1f} {unit_label}')
                a['dtheta'].set_text('')
            elif (metric == '1/e²'
                  and (r.gauss_r2 <= 0
                       or snap.get('gauss_r2', 0) <= 0)):
                a['dsz_maj'].set_text('ΔDiameter Major N/A')
                a['dsz_min'].set_text('ΔDiameter Minor N/A')
                a['dtheta'].set_text('Δθ N/A')
            else:
                dsz_maj = (r.d4sigma_wx if metric == 'D4σ' else r.gauss_wx) - (
                    snap['d4sigma_wx'] if metric == 'D4σ' else snap['gauss_wx'])
                dsz_min = (r.d4sigma_wy if metric == 'D4σ' else r.gauss_wy) - (
                    snap['d4sigma_wy'] if metric == 'D4σ' else snap['gauss_wy'])
                t_cur = (r.d4sigma_theta if metric == 'D4σ' else r.gauss_theta)
                t_ref = (snap['d4sigma_theta'] if metric == 'D4σ' else snap['gauss_theta'])
                if metric == '1/e²':
                    dsz_maj *= 2.0
                    dsz_min *= 2.0
                    major_label = 'ΔDiameter Major'
                    minor_label = 'ΔDiameter Minor'
                else:
                    major_label = 'ΔMaj'
                    minor_label = 'ΔMin'
                a['dsz_maj'].set_text(
                    f'{major_label} {_conv(dsz_maj):+.1f} {unit_label}')
                a['dsz_min'].set_text(
                    f'{minor_label} {_conv(dsz_min):+.1f} {unit_label}')
                a['dtheta'].set_text(
                    f'Δθ {image_axis_angle_difference_degrees(t_cur, t_ref):.1f}°')
        else:
            for k in align_labels:
                align_labels[k].set_text('')

    # Start timer — main loop updates display + results only (fast)
    timer = ui.timer(0.05, update_loop)  # 50ms → ~20fps target

    # ISSUE: matplotlib takes ~300ms per render on 20MP data, limiting plot
    # FPS to ~3 even with background-thread rendering.  To fix:
    #   a) Switch from ui.pyplot to ui.echarts (client-side JS, zero Python cost)
    #   b) Or render plots to PNG with Agg backend, then display as ui.image
    #   c) Or reduce plot resolution / reuse axes instead of clearing each frame
    # Plots rendered in a background thread so matplotlib doesn't block the UI
    _plot_running = [False]  # mutable flag (Python closure over list)

    def update_plots():
        if _plot_running[0]:
            return  # skip if previous plot update still in progress
        result = state.get('_latest_result') if not state['demo'] else demo_frame()
        if result is None:
            return
        _plot_running[0] = True
        _plot_start = time.time()
        def _render():
            try:
                unit = state.get('display_unit', 'px')
                ps = state.get('pixel_size_um', 2.4)
                if unit == 'px':
                    pf = 1.0
                    plabel = 'px'
                elif unit == 'um':
                    pf = ps
                    plabel = 'µm'
                else:
                    pf = ps / 1000.0
                    plabel = 'mm'
                _update_profiles(result, xy_profile_plot, pf, plabel)
                _update_histogram(result, hist_plot)
                # Track plot FPS
                dt = time.time() - _plot_start
                prev = state.get('_plot_fps', 0.0)
                if dt > 0:
                    state['_plot_fps'] = 0.3 / dt + 0.7 * prev if prev > 0 else 1.0 / dt
            finally:
                _plot_running[0] = False
        _thr.Thread(target=_render, daemon=True).start()

    plot_timer = ui.timer(0.35, update_plots)  # fire often, _plot_running skips overlap

    # Auto-scale: _display_max_w/h set by on_connect JS measurement


def _update_histogram(result, hist_plot):
    """Update pixel intensity histogram.

    Uses np.histogram on the full frame (fast, preserves every pixel's info
    via binning), then plots only 64 bars with matplotlib.
    """
    try:
        if hist_plot.is_deleted or result.frame is None:
            return
        data = result.frame.ravel()
        x_max = float(np.max(data))
        if x_max <= 0:
            return
        x_lim = max(int(np.ceil(x_max / 10.0)) * 10, int(x_max) + 1)

        # Fast numpy binning on full-res data, then plot bars
        counts, edges = np.histogram(data, bins=64, range=(0, x_lim))
        centers = (edges[:-1] + edges[1:]) / 2
        widths = edges[1:] - edges[:-1]

        with hist_plot:
            fig = hist_plot.fig
            fig.clear()
            ax = fig.subplots()
            ax.bar(centers, counts, width=widths, color='#1f77b4', alpha=0.8)
            ax.set_yscale('log')
            from matplotlib.ticker import FuncFormatter
            def _fmt(x, _):
                if x >= 1e6:
                    return f'{x/1e6:.0f}M'
                if x >= 1e3:
                    return f'{x/1e3:.0f}k'
                return f'{x:.0f}'
            ax.yaxis.set_major_formatter(FuncFormatter(_fmt))
            ax.axvline(result.peak_fluence, color='lime', linewidth=0.5, linestyle='--')
            ax.set_xlim(0, x_lim)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.set_xlabel('Pixel value', fontsize=9)
            ax.tick_params(labelsize=8, width=1)
            fig.tight_layout(pad=0.15)
    except Exception as e:
        print(f'[histogram] {e}')


def _update_profiles(result, xy_plot, factor=1.0, plabel='px'):
    """Update X/Y slice profile plots (side-by-side subplots in one figure)."""
    try:
        if xy_plot.is_deleted:
            return
        with xy_plot:
            fig = xy_plot.fig
            fig.clear()
            ax1, ax2 = fig.subplots(1, 2)

            if result.col_profile_x is not None and result.col_profile_values is not None:
                x = result.col_profile_x * factor
                cx = result.centroid_x * factor
                ax1.plot(x, result.col_profile_values,
                         color='#ff7f0e', linewidth=1.5)
                ax1.set_ylim(bottom=0)
                ax1.axvline(cx, color='lime', linewidth=1, linestyle='--')
                if result.fwhm_x > 0:
                    hw = result.fwhm_x / 2 * factor
                    ax1.axvline(cx - hw, color='cyan', linewidth=1, linestyle=':')
                    ax1.axvline(cx + hw, color='cyan', linewidth=1, linestyle=':')
            ax1.set_title('X Profile', fontsize=10, fontweight='bold')
            ax1.set_xlabel(plabel, fontsize=9)
            ax1.set_ylabel('Intensity', fontsize=9)
            ax1.tick_params(labelsize=8, width=1)

            if result.row_profile_y is not None and result.row_profile_values is not None:
                y = result.row_profile_y * factor
                cy = result.centroid_y * factor
                ax2.plot(y, result.row_profile_values,
                         color='#ff7f0e', linewidth=1.5)
                ax2.set_ylim(bottom=0)
                ax2.axvline(cy, color='lime', linewidth=1, linestyle='--')
                if result.fwhm_y > 0:
                    hw = result.fwhm_y / 2 * factor
                    ax2.axvline(cy - hw, color='cyan', linewidth=1, linestyle=':')
                    ax2.axvline(cy + hw, color='cyan', linewidth=1, linestyle=':')
            ax2.set_title('Y Profile', fontsize=10, fontweight='bold')
            ax2.set_xlabel(plabel, fontsize=9)
            ax2.set_ylabel('Intensity', fontsize=9)
            ax2.tick_params(labelsize=8, width=1)

            fig.tight_layout(pad=0.15)
    except Exception as e:
        print(f'[profiles] {e}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

class _PortSelectionError(RuntimeError):
    """Raised when no acceptable server port can be selected."""


def _parse_port(value: str) -> int:
    """Parse and validate a TCP port for argparse."""
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('port must be an integer') from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port


def _port_is_available(host: str, port: int) -> bool:
    """Return whether *host:port* can be bound exclusively."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # On Windows a wildcard bind can otherwise coexist with a listener
            # bound specifically to 127.0.0.1, causing the browser to open the
            # other service even though Uvicorn appears to start successfully.
            if os.name == 'nt' and hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                probe.setsockopt(
                    socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind((host, port))
    except OSError:
        return False
    return True


def _select_server_port(requested_port: int | None, native: bool) -> int | None:
    """Choose a server port according to the command-line conflict policy."""
    if requested_port is None and native:
        return None  # keep NiceGUI's automatic native-mode port selection

    host = '127.0.0.1' if native else '0.0.0.0'
    if requested_port is not None:
        if _port_is_available(host, requested_port):
            return requested_port
        raise _PortSelectionError(
            f'port {requested_port} is already in use; stop the other service '
            'or choose a different --port')

    for port in range(_DEFAULT_WEB_PORT,
                      _DEFAULT_WEB_PORT + _WEB_PORT_SCAN_LIMIT):
        if _port_is_available(host, port):
            return port
    last_port = _DEFAULT_WEB_PORT + _WEB_PORT_SCAN_LIMIT - 1
    raise _PortSelectionError(
        f'no free port found in {_DEFAULT_WEB_PORT}-{last_port}; '
        'choose a port with --port')


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Laser Beam Profiler — NiceGUI')
    parser.add_argument('--demo', action='store_true', help='Synthetic data (no camera)')
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--native', action='store_true', help='Desktop window mode')
    parser.add_argument(
        '--port', type=_parse_port, default=None,
        help='Server port (default: first available port from 8080 to 8179)')
    return parser


def main():
    parser = _build_argument_parser()
    args = parser.parse_args()

    try:
        server_port = _select_server_port(args.port, args.native)
    except _PortSelectionError as exc:
        parser.error(str(exc))
    if (not args.native and args.port is None
            and server_port != _DEFAULT_WEB_PORT):
        print(f'Port {_DEFAULT_WEB_PORT} is in use; using {server_port} instead.')

    camera_index = args.camera
    demo = args.demo

    from nicegui import ui, app

    # Shared state — survives page refreshes
    shared = {
        'mgr': None,
        'demo': demo,
        'camera_index': camera_index,
        '_panel_measured': False,
        '_cleanup_done': False,
    }

    def cleanup_camera():
        if shared.get('_cleanup_done'):
            return
        shared['_cleanup_done'] = True
        shared['_running'] = False
        shared['_recovery_generation'] = shared.get('_recovery_generation', 0) + 1
        recovery_task = shared.get('_recovery_task')
        if recovery_task is not None and not recovery_task.done():
            recovery_task.cancel()
        mgr = shared.get('mgr')
        if mgr:
            try:
                mgr.stop_streaming()
            except Exception as e:
                print(f'Camera stop failed during shutdown: {e}')
            try:
                mgr.close()
            except Exception as e:
                print(f'Camera close failed during shutdown: {e}')
            shared['mgr'] = None
        for name in available_backends():
            try:
                get_camera_class(name).finalize_sdk()
            except Exception:
                pass

    atexit.register(cleanup_camera)

    def quit_app():
        app.shutdown()

    shared['_quit'] = quit_app

    @app.on_startup
    def init_camera():
        """Open camera once at server startup — multi-backend."""
        if demo:
            return
        # Init all available SDKs
        for name in available_backends():
            try:
                get_camera_class(name).init_sdk()
            except Exception:
                pass
        all_devs, enum_errors = enumerate_all_devices_with_errors()
        shared['_devices'] = all_devs
        shared['_device_errors'] = enum_errors
        idx = camera_index
        if idx < 0 or idx >= len(all_devs):
            print(f'Camera {idx} not found (have {len(all_devs)} device(s))')
            shared['connection_state'] = 'disconnected'
            shared['connection_error'] = 'requested camera not found'
            shared['status_text'] = (
                f'Disconnected: camera {idx} not found '
                f'({len(all_devs)} device(s) available)')
            return
        d = all_devs[idx]
        mgr = None
        try:
            cls = get_camera_class(d.backend)
            mgr = cls()
            mgr.open(device_index=d.index, exposure_us=10000, gain=0)
            mgr.reset_roi()  # ensure full sensor
            mgr.start_streaming()
            shared['mgr'] = mgr
            shared['backend'] = d.backend
            shared['camera_index'] = d.index
            shared['_current_device_id'] = d.stable_id
            shared['_current_device_info'] = d
            shared['connection_state'] = 'connected'
            shared['connection_error'] = ''
            st = mgr.get_status()
            shared['status_text'] = (
                f"[{st.backend}] {st.device_model} | {st.width}x{st.height} | "
                f"{st.pixel_format} | {st.transport}")
            print(f'Camera ready: {st.device_model}  S/N:{st.device_serial}  {st.width}x{st.height}  {st.pixel_format}  {st.transport}')
        except Exception as exc:
            print(f'Camera startup failed: {exc}')
            try:
                mgr.close()
            except Exception:
                pass
            shared['mgr'] = None
            shared['_current_device_id'] = d.stable_id
            shared['_current_device_info'] = d
            shared['connection_state'] = 'disconnected'
            shared['connection_error'] = str(exc)
            shared['status_text'] = f'Disconnected: {exc}'

    @app.on_shutdown
    def shutdown():
        cleanup_camera()

    @app.on_connect
    async def on_connect(client):
        if shared.get('_panel_measured'):
            return  # already measured — skip (NiceGUI fires twice: HTTP + WS)
        # Wait for page to render, then measure the actual image container
        await asyncio.sleep(1.5)  # wait for page layout to settle
        # QSplitter reports correct width; height from viewport minus header/status
        js = ('const el = document.querySelector(".q-splitter__before");'
              'const w = (el ? el.getBoundingClientRect().width : 800) * 0.95;'
              'const h = window.innerHeight - 100;'
              'JSON.stringify({w:w, h:h})')
        try:
            result = await client.run_javascript(js, timeout=8.0)
            if result and result != 'null':
                import json
                rect = json.loads(result)
                pw, ph = int(rect['w']), int(rect['h'])
                if pw > 0 and ph > 0:
                    shared['_panel_w'] = pw
                    shared['_panel_h'] = ph
                    shared['_display_max_w'] = max(400, min(pw, 3000))
                    shared['_display_max_h'] = max(300, min(ph, 3000))
                    print(f'Panel: {pw}x{ph} → '
                          f'display max {shared["_display_max_w"]}x{shared["_display_max_h"]}')
                else:
                    _set_fallback()
            else:
                _set_fallback()
        except Exception as e:
            print(f'Panel measurement failed: {e} — using fallback')
            _set_fallback()
        shared['_panel_measured'] = True

    def _set_fallback():
        shared['_display_max_w'] = 900
        shared['_display_max_h'] = 700
        print(f'Panel: using fallback {shared["_display_max_w"]}x{shared["_display_max_h"]}')

    @ui.page('/')
    def index():
        build_app(camera_index=camera_index, demo=demo, shared=shared)

    ui.run(
        title='Laser Beam Profiler',
        native=args.native,
        port=server_port,
        dark=False,
        reload=False,
        show=True,
    )


if __name__ in {'__main__', '__mp_main__'}:
    main()
