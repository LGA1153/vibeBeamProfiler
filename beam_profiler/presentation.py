"""Pure display conversions for live measurements, references and cursor values."""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from ._camera_base import AutoExposureResult, AutoExposureStatus
from .application_state import (
    READOUT_INDICES, CameraConfiguration, CameraSession, ImageState, Reference, valid_pixel_pitch,
)
from .analysis_service import AnalysisSnapshot
from .beam_analysis import BeamResult
from .integration import MAX_ITERATIONS
from .measurement_statistics import apply_averaged_statistics


def readout_choices(config: CameraConfiguration) -> tuple[dict[int, str], int | None]:
    """Match by hardware indices even when display labels are missing."""
    options = {}
    selected = None
    for index, mode in enumerate(config.readout_configs):
        port = mode.get('port_name') or f"Port {mode['port']}"
        speed = mode.get('speed_name') or f"Speed {mode['speed_index']}"
        gain = mode.get('gain_name') or f"Gain {mode['gain_index']}"
        depth = mode.get('bit_depth')
        suffix = f' | {depth}-bit' if depth else ''
        options[index] = f'{port} | {speed} | {gain}{suffix}'
        if all(mode[key] == config.readout.get(key) for key in READOUT_INDICES):
            selected = index
    return options, selected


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
    if result.status is AutoExposureStatus.CANCELLED:
        return f"Auto exposure cancelled. Exposure is {exposure_text}", "info"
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
    if result.status is AutoExposureStatus.RESOLUTION_LIMIT:
        return (
            f"Auto exposure: limited by exposure steps, using {exposure_text}{peak_text}",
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


def _format_axis_angle(theta: float) -> str:
    # Round before wrapping so an almost horizontal axis never reads 180.0°.
    return f'{round(image_axis_angle_degrees(theta), 1) % 180:.1f}°'


def image_axis_angle_difference_degrees(current_radians: float,
                                        reference_radians: float) -> float:
    """Return the smallest unsigned difference between two unoriented axes."""
    difference = abs((current_radians - reference_radians) % math.pi)
    return math.degrees(min(difference, math.pi - difference))


_WINDOW_WARNINGS = {
    'empty': ('No signal', 'No signal remains. Check the beam, background and Thr.'),
    'weak': ('Weak signal', 'No clear peak. Check exposure, background and Thr.'),
    'small': ('Sparse signal', 'Too few connected pixels for a stable spot. '
              'Check for noise, hot pixels or an undersampled beam.'),
    'bounds': ('ROI limit', 'The requested window extends past the camera ROI. '
               'Recenter the beam, enlarge the ROI or check background and Thr.'),
    'multiple': ('Multiple spots', 'Separate bright regions detected. '
                 'Isolate one with the camera ROI or select Full ROI for the whole field.'),
    'limit': ('Unstable', 'Window did not converge. Check the background and Thr or isolate one spot.'),
}


def recent_window_warnings(history: tuple[str, ...]) -> tuple[str, str]:
    """Make short failures visible even when the browser misses their individual frames."""
    counts = Counter(reason for reason in history if reason in _WINDOW_WARNINGS)
    if not counts:
        return '', ''
    summary = ', '.join(f'{n} {_WINDOW_WARNINGS[key][0]}' for key, n in counts.most_common())
    return (f'Skipped {sum(counts.values())}/{len(history)}',
            f'Skipped measurements in the last {len(history)} analyzed frames. {summary}.')


def integration_badge_content(result: BeamResult | None) -> tuple[str, str, str]:
    """Describe the observed window state without inferring an optical cause."""
    if result is None:
        return 'Window —', 'grey-6', 'Waiting for a live frame.'
    info = result.integration
    if info.status == 'full':
        return 'Full ROI', 'grey-7', 'Using the entire camera ROI at the selected analysis resolution.'
    if info.accepted:
        x, y, w, h = info.box
        stop = ('Window unchanged' if info.status == 'fixed'
                else 'Centroid and projected widths stabilized')
        return (f'Adaptive · {info.iterations}/{MAX_ITERATIONS}', 'grey-7',
                f'{stop}. Integrating {w} × {h} native pixels from ({x}, {y}). '
                'A stable window can still include background or miss faint light.')
    label, reason = _WINDOW_WARNINGS[info.status]
    if info.status == 'limit':
        label += f' · {info.iterations}/{MAX_ITERATIONS}'
        reason += (f' Last change {info.center_change:.3f} px in position '
                   f'and {100 * info.width_change:.2f}% in projected width.')
    return label, 'warning', f'{reason} Frame excluded from Average and Set Ref.'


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
    pixel_size_um: float | None,
) -> float:
    """Convert a sensor-plane pixel value using the Results unit contract."""
    if display_unit == 'px':
        return float(value_px)
    if display_unit != 'px' and not valid_pixel_pitch(pixel_size_um):
        raise ValueError('Physical units require a verified pixel size')
    if display_unit == 'um':
        return float(value_px) * float(pixel_size_um)
    if display_unit == 'mm':
        return float(value_px) * float(pixel_size_um) / 1000.0
    raise ValueError(f'unsupported display unit: {display_unit}')


def _format_cursor_position_values(
    frame_pixel: tuple[int, int] | None,
    display_unit: str,
    pixel_size_um: float | None,
) -> tuple[str, str, str]:
    """Format X, Y, and secondary px values for the Cursor panel."""
    if frame_pixel is None:
        return '--', '--', ''

    frame_x, frame_y = frame_pixel
    if display_unit == 'px':
        return f'{frame_x} px', f'{frame_y} px', ''

    units = Units(display_unit, pixel_size_um)
    return (
        f'{units.format_length(frame_x)} {units.label}',
        f'{units.format_length(frame_y)} {units.label}',
        f'({frame_x}, {frame_y} px)',
    )


def _format_cursor_gray_value(raw_value: float | None) -> str:
    """Format a raw ADC count for the Cursor panel."""
    return (
        f'{raw_value:.0f}'
        if raw_value is not None and math.isfinite(raw_value)
        else '--'
    )


@dataclass(frozen=True)
class Units:
    name: str = 'px'
    pitch: float | None = None

    @classmethod
    def for_camera(cls, image: ImageState, config: CameraConfiguration | None) -> 'Units':
        """The stored pitch describes one native pixel, independent of readout and zoom."""
        step = config.sampling_factor if config else 1
        if step is None or not valid_pixel_pitch(image.pixel_size_um):
            return cls()
        pitch = image.pixel_size_um * step
        return cls(image.display_unit, pitch) if valid_pixel_pitch(pitch) else cls()

    @property
    def label(self) -> str:
        return 'µm' if self.name == 'um' else self.name

    def convert(self, value: float) -> float:
        return _convert_pixels_to_display_unit(value, self.name, self.pitch)

    def format_length(self, pixels: float, *, digits: int = 1, signed: bool = False) -> str:
        """Keep the same sensor-plane resolution when switching from µm to mm."""
        places = digits + (3 if self.name == 'mm' else 0)
        value = self.convert(pixels)
        return f'{value:+.{places}f}' if signed else f'{value:.{places}f}'

    def cursor(self, frame, pixel) -> tuple[str, str, str, str]:
        position = _format_cursor_position_values(pixel, self.name, self.pitch)
        return (*position, _format_cursor_gray_value(_sample_raw_frame_pixel_value(frame, pixel)))


def displayed_result(publication: AnalysisSnapshot) -> BeamResult:
    if publication.statistics is None or not publication.result.integration.accepted:
        return publication.result
    return apply_averaged_statistics(publication.result, publication.statistics)


def background_status(session: CameraSession | None) -> str:
    if session is not None and session.background_cancel is not None:
        return 'Bg: Capturing'
    if session is None or session.image.background is None:
        return 'Bg: OFF'
    if session.dark_frame is None:
        return 'Bg: OFF (ROI changed. Recapture.)'
    if session.image.stale_reasons:
        return 'Bg: ON (stale)'
    if session.image.restored:
        return 'Bg: ON (restored)'
    return f'Bg: ON ({session.image.background.mean:.0f})'


@dataclass(frozen=True)
class Widths:
    x: float
    y: float
    theta: float
    valid: bool = True


def widths(result: BeamResult | Reference, metric: str) -> Widths:
    if metric == '1/e²':
        return Widths(2.0 * result.gauss_wx, 2.0 * result.gauss_wy,
                      result.gauss_theta, result.gauss_r2 > 0)
    if metric == 'FWHM':
        # The theta overlay continues to use the D4σ axis in FWHM mode.
        return Widths(result.fwhm_x, result.fwhm_y, result.d4sigma_theta)
    return Widths(result.d4sigma_wx, result.d4sigma_wy, result.d4sigma_theta)


@dataclass(frozen=True)
class Readouts:
    names: dict[str, str]
    values: dict[str, str]
    alignment: dict[str, str]
    overlay: str


def readouts(result: BeamResult | None, metric: str, gaussian: bool, units: Units,
             reference: Reference | None, mode: str) -> Readouts:
    major, minor = {
        'D4σ': ('Major', 'Minor'),
        '1/e²': ('1/e² Diameter Major', '1/e² Diameter Minor'),
        'FWHM': ('FWHM X', 'FWHM Y'),
    }[metric]
    names = dict(centroid='Centroid', major=major, minor=minor,
                 theta='' if metric == 'FWHM' else 'θ', ellipt='Ellipticity', peak='Peak',
                 power='Power (a.u.)', r2='R²' if gaussian else '')
    alignment = dict.fromkeys(('ref_centroid', 'ref_width', 'ref_peak', 'dx', 'dy',
                               'dsz_maj', 'dsz_min', 'dtheta'), '')
    if result is None:
        return Readouts(names, {k: '—' if v else '' for k, v in names.items()}, alignment, '')

    length, label = units.format_length, units.label
    current = widths(result, metric)
    values = dict(
        centroid=f'({length(result.centroid_x)}, {length(result.centroid_y)}) {label}',
        major=f'{length(current.x, digits=2)} {label}' if current.valid else 'N/A',
        minor=f'{length(current.y, digits=2)} {label}' if current.valid else 'N/A',
        theta=_format_axis_angle(current.theta) if current.valid else 'N/A',
        ellipt=f'{result.ellipticity:.4f}', peak=f'{result.peak_fluence:.0f}',
        power=f'{result.total_power:.0f}', r2='',
    )
    if metric == 'FWHM':
        values['theta'] = ''
    if gaussian:
        values['r2'] = f'{result.gauss_r2:.4f}' if result.gauss_r2 > 0 else 'N/A'
    if not result.integration.accepted and result.integration.status != 'empty':
        for key in ('centroid', 'major', 'minor', 'theta', 'ellipt', 'r2'):
            values[key] = '—' if names[key] else ''
    if reference is None:
        return Readouts(names, values, alignment, '')

    alignment['ref_centroid'] = f'Ref  ({length(reference.centroid_x)}, {length(reference.centroid_y)})'
    previous = None if reference.manual else widths(reference, metric)
    if previous is not None:
        prefix = '1/e² Diameter' if metric == '1/e²' else metric
        ref_width = f'{prefix} N/A'
        if previous.valid:
            ref_width = f'{prefix} {length(previous.x)}×{length(previous.y)}'
            if metric != 'FWHM':
                ref_width += f'  θ {_format_axis_angle(previous.theta)}'
        alignment.update(ref_width=ref_width, ref_peak=f'Peak {reference.peak_fluence:.0f}')
    if not result.integration.accepted:
        return Readouts(names, values, alignment, '')
    dx = length(result.centroid_x - reference.centroid_x, signed=True)
    dy = length(result.centroid_y - reference.centroid_y, signed=True)
    alignment.update(dx=f'Δx {dx} {label}', dy=f'Δy {dy} {label}')
    overlays = dict(position=f'ΔXY {dx}, {dy} {label}',
                    size='ΔSize N/A', theta='Δθ N/A')
    if previous is not None:
        if current.valid and previous.valid:
            x_name, y_name, pair_name = {
                'D4σ': ('Maj', 'Min', 'Maj/Min'),
                '1/e²': ('Diameter Major', 'Diameter Minor', '1/e² Diameter Maj/Min'),
                'FWHM': ('FWHM X', 'FWHM Y', 'FWHM X/Y'),
            }[metric]
            dw = length(current.x - previous.x, signed=True)
            dh = length(current.y - previous.y, signed=True)
            angle = image_axis_angle_difference_degrees(current.theta, previous.theta)
            overlays.update(size=f'Δ{pair_name} {dw}, {dh} {label}',
                            theta=f'Δθ {angle:.1f}°')
            alignment.update(dsz_maj=f'Δ{x_name} {dw} {label}',
                             dsz_min=f'Δ{y_name} {dh} {label}',
                             dtheta='' if metric == 'FWHM' else overlays['theta'])
        else:
            alignment.update(dsz_maj='ΔDiameter Major N/A', dsz_min='ΔDiameter Minor N/A',
                             dtheta='Δθ N/A')
    return Readouts(names, values, alignment, overlays[mode])
