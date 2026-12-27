"""Temporary, readback-verified settings shared by MVS and GenTL grabs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._camera_base import CameraError

if TYPE_CHECKING:
    from .camera_gentl import GenTLCamera
    from .camera_hikvision import HikvisionCamera

    _Camera = HikvisionCamera | GenTLCamera

# MVS uses numeric constants, GenApi uses the symbolic enumeration values.
_EnumValue = int | str


class _FrameOverlays:
    """Keep the camera's volatile MVS watermark switches for one grab."""

    def __init__(self, selector: _EnumValue):
        self.selector = selector
        self._current: _EnumValue | None = selector
        self.enabled: list[_EnumValue] = []

    def _select(self, camera: _Camera, selector: _EnumValue) -> None:
        if selector == self._current:
            return
        self._current = None
        camera.set_enum_param('FrameSpecInfoSelector', selector)
        self._current = (camera.get_enum_param('FrameSpecInfoSelector') or {}).get('value')
        if self._current != selector:
            raise CameraError(f'Cannot select FrameSpecInfo field {selector}')

    @staticmethod
    def _write(camera: _Camera, selector: _EnumValue, enabled: bool) -> None:
        if (not camera.set_bool_param('FrameSpecInfo', enabled)
                or camera.get_bool_param('FrameSpecInfo') != enabled):
            raise CameraError(f'Cannot set FrameSpecInfo field {selector} to {enabled}')

    def suspend(self, camera: _Camera, supported) -> None:
        # On MV-CS200-10UM these fields overwrite the first sensor bytes,
        # even in packed formats. Their raw values can dominate the peak.
        for key in dict.fromkeys((self.selector, *supported)):
            self._select(camera, key)
            enabled = camera.get_bool_param('FrameSpecInfo')
            if enabled is None:
                raise CameraError(f'Cannot read FrameSpecInfo field {key}')
            if enabled:
                self.enabled.append(key)
                self._write(camera, key, False)
        self._select(camera, self.selector)

    def restore(self, camera: _Camera) -> None:
        # A driver may reset the selector during a grab. Never direct the
        # first restore write using the selector cached before acquisition.
        self._current = (camera.get_enum_param('FrameSpecInfoSelector') or {}).get('value')
        errors = []
        for key in self.enabled.copy():
            try:
                self._select(camera, key)
                if camera.get_bool_param('FrameSpecInfo') is not True:
                    self._write(camera, key, True)
                self.enabled.remove(key)
            except Exception as exc:
                errors.append(str(exc) or type(exc).__name__)
        self._select(camera, self.selector)
        if errors:
            raise CameraError(' | '.join(errors))


class GrabSettings:
    """Restore only the features changed for the grab, including after a failed start."""

    def __init__(self):
        self._mode: _EnumValue | None = None
        self._overlays: _FrameOverlays | None = None

    @staticmethod
    def _set_mode(camera: _Camera, value: _EnumValue) -> None:
        camera.set_enum_param('AcquisitionMode', value)
        actual = (camera.get_enum_param('AcquisitionMode') or {}).get('value')
        if actual != value:
            raise CameraError(f'Cannot set AcquisitionMode to {value}, read back {actual}')

    def prepare(self, camera: _Camera, continuous_mode: _EnumValue | None) -> None:
        # A free-running camera can still stop after a single frame or burst.
        # A one-shot trial does not require continuous acquisition.
        if continuous_mode is not None:
            mode = camera._read_control_mode('AcquisitionMode')
            if mode is not None and mode['value'] != continuous_mode:
                self._mode = mode['value']
                self._set_mode(camera, continuous_mode)

        selector = camera._read_control_mode('FrameSpecInfoSelector')
        if selector is not None:
            self._overlays = _FrameOverlays(selector['value'])
            self._overlays.suspend(camera, selector['supported'])
            # Keep the selector even with no enabled fields. Some devices
            # reset it during acquisition and it must be restored on Stop.

    def restore(self, camera: _Camera) -> None:
        errors = []
        if self._overlays is not None:
            try:
                self._overlays.restore(camera)
                self._overlays = None
            except Exception as exc:
                errors.append(f'FrameSpecInfo: {exc}')
        if self._mode is not None:
            try:
                if (camera.get_enum_param('AcquisitionMode') or {}).get('value') != self._mode:
                    self._set_mode(camera, self._mode)
                self._mode = None
            except Exception as exc:
                errors.append(f'AcquisitionMode: {exc}')
        if errors:
            raise CameraError(' | '.join(errors))
