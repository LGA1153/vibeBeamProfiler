"""Blocking driver operations. The coordinator owns the handle across every call."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._camera_base import BaseCamera, CameraError, CameraIdentityError, DeviceInfo
from .application_state import CameraConfiguration, CameraSession, ImageState, SavedCamera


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


def read_camera_configuration(manager: BaseCamera) -> CameraConfiguration:
    status = manager.get_status()
    if not status.width or not status.height or status.pixel_format in ('', None, 'Unknown'):
        raise CameraError('Camera configuration readback is incomplete')
    return CameraConfiguration(
        status, tuple(manager.get_supported_pixel_formats()),
        tuple(manager.get_supported_readout_configs()), manager.get_readout_config() or {},
        manager.get_exposure_limits(), manager.get_gain_info(),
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


def restore_configuration(manager: BaseCamera, saved: CameraConfiguration) -> list[str]:
    """Restore parameters in driver order, then report any partial failures."""
    warnings = []
    status, readout = saved.status, saved.readout

    def attempt(name, callback, *args):
        try:
            if callback(*args) is False:
                raise CameraError('camera rejected the setting')
        except Exception as exc:
            warnings.append(f'{name} restore failed: {exc}')

    if readout:
        attempt('readout', set_readout, manager, readout)
    if status.backend != 'photometrics':
        attempt('pixel format', manager.set_pixel_format, status.pixel_format)
    attempt('ROI', manager.set_roi, *saved.roi)
    attempt('exposure', manager.set_exposure, status.exposure_us)
    if status.backend != 'photometrics' or readout.get('gain_index') is None:
        attempt('gain', manager.set_gain, status.gain_value)
    return warnings


def apply_readback(session: CameraSession, config: CameraConfiguration, *,
                   translate_reference=False, config_loaded=False) -> list[str]:
    """Apply a complete readback even when the preceding write partly failed."""
    image, previous = session.image, session.config
    warnings = []
    if previous and previous.roi != config.roi and image.reference:
        image.reference = (image.reference.translated(previous.roi, config.roi)
                           if translate_reference else None)
        if image.reference is None:
            warnings.append('Cleared alignment reference after ROI change')
    session.config = config
    session.revision += 1
    if image.background:
        reasons = image.background.changes(config)
        if config_loaded:
            reasons.append('camera config load')
        if reasons:
            if not image.stale_reasons:
                warnings.append(f'Background may be stale after {reasons[0]}. Recapture Bg.')
            image.stale_reasons = tuple(dict.fromkeys((*image.stale_reasons, *reasons)))
            image.restored = False
    return warnings


def apply_connection(session: CameraSession, config: CameraConfiguration,
                     saved: SavedCamera | None, warnings: list[str], *,
                     from_cache: bool) -> list[str]:
    """Adopt only compatible image state. Use live edits made during recovery."""
    if saved is None:
        session.image = ImageState.for_model(config.status.device_model)
    else:
        old = saved.config
        image = session.image = replace(saved.image) if from_cache else saved.image
        restored, cleared = [], []
        same_roi = old.roi == config.roi and not any(w.startswith('ROI ') for w in warnings)
        if image.background:
            # The same verified MAC can now have a readable serial. Rebind only
            # the capture belonging to that exact identity before checking ROI.
            previous = image.background.camera_identity
            if previous != session.identity and session.device.matches_identity(previous):
                image.background = replace(image.background, camera_identity=session.identity)
            if (not same_roi or warnings or old.status.pixel_format != config.status.pixel_format
                    or old.bit_depth != config.bit_depth
                    or image.background.for_roi(session.identity, config.roi) is None):
                image.set_background(None)
                cleared.append('background')
            elif from_cache:
                image.restored = True
                restored.append('background')
        if image.reference is not None:
            if not same_roi:
                image.reference = None
                cleared.append('alignment reference')
            elif from_cache:
                restored.append('alignment reference')
        if restored:
            warnings.append('Restored this camera\'s ' + ' and '.join(restored) +
                            '. Check that optics and acquisition conditions are unchanged.')
        if cleared:
            warnings.append('Cleared incompatible ' + ' and '.join(cleared) + '.')
    warnings.extend(apply_readback(session, config))
    return warnings


def save_config(manager: BaseCamera, path: Path) -> Path:
    """Replace a good snapshot only after the SDK has written a new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Close the temporary handle before the Windows SDK opens the file.
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        staging = Path(temp.name)
    try:
        if not manager.save_config(str(staging)):
            raise CameraError('Camera SDK rejected the config save')
        check_config_file(staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def check_config_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f'Camera config not found: {path}')
    if path.stat().st_size == 0:
        raise CameraError(f'Camera config is empty: {path}')


def load_config(manager: BaseCamera, path: Path) -> Path:
    check_config_file(path)
    if manager.load_config(str(path)) is False:
        raise CameraError('Camera SDK rejected the config load')
    return path
