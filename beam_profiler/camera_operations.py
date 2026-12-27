"""Blocking driver operations. The coordinator owns the handle across every call."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import logging
import math
from numbers import Integral

from ._camera_base import BaseCamera, CameraError, CameraIdentityError, CameraStatus, DeviceInfo
from .application_state import (
    READOUT_INDICES, CameraConfiguration, CameraSession, ImageState, PixelPitch, SavedCamera,
    valid_pixel_pitch,
)


class OpenSuperseded(CameraError):
    """Opening was interrupted by a pending user command, not a driver failure."""


async def run_io(callback, *args, **kwargs):
    """Never abandon an in-flight native call when its Python waiter is cancelled."""
    return await complete_operation(asyncio.to_thread(callback, *args, **kwargs))


async def complete_operation(operation):
    """A page can leave while the application still owns a camera transition."""
    task = asyncio.create_task(operation)
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            logging.getLogger(__name__).warning('Waiting for camera operation before releasing ownership')


def camera_log(message: str) -> None:
    logging.getLogger('beam_profiler.camera').info(message)


def detect_pixel_pitch(manager: BaseCamera, status: CameraStatus, fallback_model: str = '') -> PixelPitch:
    """Read optional metadata once per connection, never during a scan or a frame grab."""
    if status.backend == 'usb':
        # DirectShow may resize the image even if the device name matches a known model.
        return PixelPitch()
    try:
        pair = manager.get_pixel_pitch_um()
        if pair is not None:
            x, y = pair
            if valid_pixel_pitch(x) and valid_pixel_pitch(y):
                # A known rectangular pixel cannot be represented by a scalar model default.
                if x != y:
                    return PixelPitch(None, 'X ≠ Y')
                return PixelPitch(float(x), 'PVCAM' if status.backend == 'photometrics' else 'GenICam')
    except Exception:
        logging.getLogger(__name__).debug('Optional pixel pitch unavailable', exc_info=True)
    return PixelPitch.for_model(status.device_model or fallback_model)


def _integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _valid_readout_index(key: str, value) -> bool:
    minimum = 1 if key == 'gain_index' else 0
    return _integer(value) and value >= minimum


def read_camera_configuration(manager: BaseCamera, *,
                              required_readout: dict | None = None) -> CameraConfiguration:
    """Reject incomplete measurements before they can replace a good snapshot."""
    status = manager.get_profiler_status()
    dimensions = ('width', 'height', 'offset_x', 'offset_y', 'sensor_width', 'sensor_height')
    if not all(_integer(getattr(status, key)) for key in dimensions):
        raise CameraError('Invalid ROI readback')
    # Native-width integers can wrap in offset + width or when translating
    # a reference to a smaller offset. Use Python integers for all geometry.
    status = replace(status, **{key: int(getattr(status, key)) for key in dimensions})
    if (not isinstance(status.reverse, tuple) or len(status.reverse) != 2
            or not all(isinstance(flag, bool) for flag in status.reverse)):
        raise CameraError('Invalid orientation readback')
    if ((status.reverse[0] and not status.sensor_width)
            or (status.reverse[1] and not status.sensor_height)):
        raise CameraError('Missing full image extent for a reversed axis in ROI readback')
    if (min(status.width, status.height) <= 0 or min(status.offset_x, status.offset_y) < 0
            or (status.sensor_width and status.offset_x + status.width > status.sensor_width)
            or (status.sensor_height and status.offset_y + status.height > status.sensor_height)
            or not _integer(status.pixel_format_value)
            or status.pixel_format in ('', None, 'Unknown')):
        raise CameraError('Camera configuration readback is incomplete')
    if (status.exposure_us is None or not math.isfinite(status.exposure_us)
            or (status.exposure_us <= 0 if status.exposure_known else status.exposure_us != 0)):
        raise CameraError('Invalid exposure readback')
    if status.gain_value is None or not math.isfinite(status.gain_value):
        raise CameraError('Invalid gain readback')
    readout = manager.get_readout_config() or {}
    # Only complete hardware selections can be offered in the mode menu.
    modes = tuple(mode for mode in manager.get_supported_readout_configs()
                  if all(_valid_readout_index(key, mode.get(key)) for key in READOUT_INDICES))
    # Port and speed names are optional. A previously known or requested
    # index cannot disappear silently after a write or while reconnecting.
    for key in READOUT_INDICES:
        value = readout.get(key)
        required = bool(modes) or (required_readout or {}).get(key) is not None
        if required and value is None:
            raise CameraError(f'Missing readout index: {key}')
        if value is not None and not _valid_readout_index(key, value):
            raise CameraError(f'Invalid readout index: {key}')
    depth = status.bit_depth or readout.get('bit_depth')
    if not _integer(depth) or depth <= 0:
        raise CameraError('Invalid bit depth readback')
    gain_info = manager.get_gain_info()
    if status.backend == 'photometrics':
        # These are separate live reads of the same host depth and gain. The
        # optional mode table can describe sensor depth instead of host depth.
        if readout.get('bit_depth') not in (None, depth):
            raise CameraError('Inconsistent PVCAM bit depth readback')
        if (not _valid_readout_index('gain_index', status.gain_index)
                or readout.get('gain_index') not in (None, status.gain_index)
                or gain_info.get('value') not in (None, status.gain_index)):
            raise CameraError('Inconsistent PVCAM gain index readback')
    factors = ()
    if 'binning' in manager.controls and status.decimation == (1, 1):
        try:
            factors = manager.get_supported_binning()
        except Exception:
            logging.getLogger(__name__).debug('Binning options unavailable', exc_info=True)
    return CameraConfiguration(
        status, tuple(manager.get_supported_pixel_formats()), modes, readout,
        manager.get_exposure_limits(), gain_info, factors,
    )


def open_verified(manager: BaseCamera, selected: DeviceInfo, initialize: bool) -> DeviceInfo:
    """Open one selection. Resolve name-only descriptors before restoring anything."""
    manager.open_selected(selected, **(
        {'exposure_us': 10000, 'gain': 1 if selected.backend == 'photometrics' else 0}
        if initialize else {}))
    try:
        actual = manager.get_device_info()
    except NotImplementedError:
        actual = None
    if actual is None:
        status = manager.get_status()
        actual = replace(selected, serial=status.device_serial or '', mac='',
                         backend=status.backend or selected.backend, identity_hint=False)
    selected.verify_identity(actual.backend, actual.serial, actual.mac)
    if actual.backend != selected.backend:
        raise CameraIdentityError('Unexpected camera backend')
    return actual


def set_readout(manager: BaseCamera, config: dict) -> None:
    accepted = manager.set_readout_config(
        port=config.get('port'), speed_index=config.get('speed_index'),
        gain_index=config.get('gain_index'))
    if accepted is False:
        raise CameraError('Camera rejected the readout mode')


def restore_configuration(manager: BaseCamera, saved: CameraConfiguration) -> dict[str, str]:
    """Try each setting in driver order. The coordinator verifies the final readback."""
    failures = {}
    status, readout = saved.status, saved.readout

    def attempt(name, callback, *args):
        try:
            if callback(*args) is False:
                raise CameraError('camera rejected the setting')
        except Exception as exc:
            failures[name] = str(exc) or type(exc).__name__

    def restore_binning():
        # An unchanged grid can still be used if the nodes are now read-only.
        if manager.get_decimation() != status.decimation:
            raise CameraError('Decimation changed')
        if manager.get_binning() == status.binning:
            return
        bx, by = status.binning
        if bx != by or bx not in saved.binning_factors:
            raise CameraError('Previous binning is unavailable')
        manager.set_binning(bx)
        if manager.get_binning() != status.binning:
            raise CameraError('Binning readback mismatch')

    if readout:
        attempt('readout', set_readout, manager, readout)
    if status.backend != 'photometrics' and 'format' in manager.controls:
        attempt('pixel format', manager.set_pixel_format, status.pixel_format)
    if saved.binning_factors or 'binning' in manager.controls:
        attempt('binning', restore_binning)
    if 'binning' in failures:
        failures['ROI'] = 'Skipped because binning could not be restored'
    elif 'roi' in manager.controls:
        attempt('ROI', manager.set_roi, *saved.roi)
    if status.exposure_known and 'exposure' in manager.controls:
        attempt('exposure (us)', manager.set_exposure, status.exposure_us)
    if (status.gain_known and 'gain' in manager.controls
            and (status.backend != 'photometrics' or readout.get('gain_index') is None)):
        attempt('gain', manager.set_gain, status.gain_value)
    return failures


def check_restoration(saved: CameraConfiguration, actual: CameraConfiguration,
                      failures: dict[str, str]) -> dict[str, str]:
    """Include ignored writes and settings changed by a subsequent SDK call."""
    issues = failures.copy()

    def check(name, previous, current, *, numeric=False):
        if numeric and math.isclose(previous, current, rel_tol=1e-6, abs_tol=1e-6):
            return
        if previous != current:
            if numeric:
                previous, current = f'{previous:.8g}', f'{current:.8g}'
            detail = f'expected {previous}, read back {current}'
            issues[name] = f'{issues[name]} ({detail})' if name in issues else detail

    check('ROI', saved.roi, actual.roi)
    check('binning', saved.status.binning, actual.status.binning)
    check('decimation', saved.status.decimation, actual.status.decimation)
    check('orientation', saved.status.reverse, actual.status.reverse)
    check('full image size', (saved.status.sensor_width, saved.status.sensor_height),
          (actual.status.sensor_width, actual.status.sensor_height))
    check('pixel format', saved.status.pixel_format, actual.status.pixel_format)
    check('bit depth', saved.bit_depth, actual.bit_depth)
    check('exposure available', saved.status.exposure_known, actual.status.exposure_known)
    check('gain available', saved.status.gain_known, actual.status.gain_known)
    # PVCAM exposure times are exact whole microseconds, even on long exposures.
    check('exposure (us)', saved.status.exposure_us, actual.status.exposure_us,
          numeric=actual.status.backend != 'photometrics')
    check('gain', saved.status.gain_value, actual.status.gain_value, numeric=True)
    for key in READOUT_INDICES:
        if saved.readout.get(key) is not None:
            check(key, saved.readout[key], actual.readout.get(key))
    return issues


def apply_readback(session: CameraSession, config: CameraConfiguration, *,
                   translate_reference=False) -> list[str]:
    """Apply a complete readback even when the preceding write partly failed."""
    image, previous = session.image, session.config
    warnings = []
    if previous and previous.sensor_mapping != config.sensor_mapping:
        # Equal ROI dimensions need not refer to the same physical pixels.
        reason = 'a change in sampling, orientation or full image size'
        if image.background:
            image.set_background(None)
            warnings.append(f'Cleared background after {reason}')
        if image.reference:
            image.reference = None
            warnings.append(f'Cleared alignment reference after {reason}')
    elif previous and previous.output_roi != config.output_roi and image.reference:
        image.reference = (image.reference.translated(previous.output_roi, config.output_roi)
                           if translate_reference else None)
        if image.reference is None:
            warnings.append('Cleared alignment reference after ROI change')
    session.config = config
    session.revision += 1
    if image.background:
        reasons = image.background.changes(config)
        if image.mark_background_stale(*reasons):
            warnings.append(f'Background may be stale after {reasons[0]}. Recapture Bg.')
    return warnings


def apply_connection(session: CameraSession, config: CameraConfiguration,
                     saved: SavedCamera | None, issues: dict[str, str], *,
                     from_cache: bool, detected_pitch: PixelPitch,
                     manual_pitch_um: float | None) -> list[str]:
    """Adopt only compatible image state. Use live edits made during recovery."""
    warnings = []
    if issues:
        details = '. '.join(f'{name}: {message}' for name, message in issues.items())
        warnings.append(f'Camera #{session.number} settings not fully restored. {details}')
    if saved is None:
        session.image = ImageState()
        if manual_pitch_um is not None:
            session.image.set_pitch(manual_pitch_um)
            session.image.set_unit('um')
    else:
        image = session.image = replace(saved.image) if from_cache else saved.image
        restored, cleared = [], []
        if image.background:
            # The same verified MAC can now have a readable serial. Rebind only
            # the capture belonging to that exact identity before checking ROI.
            previous = image.background.camera_identity
            if previous != session.identity and session.device.matches_identity(previous):
                image.background = replace(image.background, camera_identity=session.identity)
            if issues or image.background.for_roi(session.identity, config.output_roi) is None:
                image.set_background(None)
                cleared.append('background')
            elif from_cache:
                image.restored = True
                restored.append('background')
        if image.reference is not None:
            if 'ROI' in issues or saved.config.sensor_mapping != config.sensor_mapping:
                image.reference = None
                cleared.append('alignment reference')
            elif from_cache:
                restored.append('alignment reference')
        if restored:
            warnings.append('Restored this camera\'s ' + ' and '.join(restored) +
                            '. Check that optics and acquisition conditions are unchanged.')
        if cleared:
            warnings.append('Cleared incompatible ' + ' and '.join(cleared) + '.')
    session.image.apply_pitch(detected_pitch)
    warnings.extend(apply_readback(session, config))
    return warnings
