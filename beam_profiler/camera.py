"""Camera module — backward-compatible import facade.

For new code, prefer importing directly from the backend module
(e.g. ``from beam_profiler.camera_hikvision import HikvisionCamera``)
or using the factory in ``_camera_base``.

This file re-exports ``CameraManager`` as an alias for the Hikvision
backend so existing example scripts continue to work unchanged.
"""

from .camera_hikvision import HikvisionCamera

# Backward-compatible alias
CameraManager = HikvisionCamera

# --- eagerly register all backends ----------------------------------
try:
    from . import camera_photometrics  # noqa: F401 — registers "photometrics"
except ImportError:
    pass

from . import camera_usb  # Windows DirectShow
from . import camera_gentl  # Optional bindings remain lazy.

# Re-export shared types and factory
from ._camera_base import (  # noqa: E402, F401
    BaseCamera,
    DeviceInfo,
    CameraStatus,
    AcquisitionHealth,
    AutoExposureResult,
    AutoExposureStatus,
    CameraError,
    CameraNotAvailable,
    register_backend,
    get_camera_class,
    available_backends,
    enumerate_all_devices,
    enumerate_all_devices_with_errors,
    create_camera,
)
