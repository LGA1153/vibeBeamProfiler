"""Optional GenICam camera with automatic or explicitly selected GenTL producers."""

from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import threading
import time

from ._camera_base import (
    CameraError, CameraIdentityError, CameraNotAvailable, CameraStatus,
    CameraStopError, register_backend,
)
from ._mvs_grab import GrabSettings
from ._genicam_binning import GenICamCamera, integer_factors
from ._gentl_discovery import Producers, SEARCH_PATH


class GenTLCamera(GenICamCamera):
    _transport: Producers | None = None
    scan_warning = ''
    explicit_producer = False

    def __init__(self):
        super().__init__()
        self._device = self._remote = self._info = None
        self._stream = self._settings = None
        self.controls = frozenset()

    @classmethod
    def is_sdk_available(cls):
        if cls._transport or os.environ.get('VIBEBEAM_GENTL_CTI'):
            return True
        return bool(os.environ.get(SEARCH_PATH) and importlib.util.find_spec('harvesters')
                    and importlib.util.find_spec('genicam'))

    @classmethod
    def init_sdk(cls, path=None):
        if cls._transport is not None:
            return
        path = path or os.environ.get('VIBEBEAM_GENTL_CTI')
        try:
            cls._transport = Producers(Path(path).resolve() if path else None)
            cls.explicit_producer = cls._transport.explicit
        except ImportError as exc:
            raise CameraNotAvailable('Install GenTL support with uv sync --extra gentl') from exc

    @classmethod
    def finalize_sdk(cls):
        if cls._transport:
            cls._transport.close()
            cls._transport = None
        cls.scan_warning = ''
        cls.explicit_producer = False

    @staticmethod
    def get_sdk_version():
        from importlib.metadata import version
        return version('harvesters')

    @classmethod
    def enumerate_devices(cls):
        if cls._transport is None:
            cls.init_sdk()
        try:
            return [info for info, _ in cls._transport.scan()]
        finally:
            cls.scan_warning = cls._transport.warning

    def open(self, device_index=0, exposure_us=None, gain=None):
        devices = self.enumerate_devices()
        if not 0 <= device_index < len(devices):
            raise CameraError('GenTL camera unavailable. Refresh devices.')
        self.open_selected(devices[device_index], exposure_us=exposure_us, gain=gain)

    def open_selected(self, device, *, exposure_us=None, gain=None):
        from genicam import gentl as tl
        from harvesters.core import RemoteDevice
        from ._gentl_transport import optional

        if self._device is not None:
            raise CameraError('Previous GenTL handle has not been released')
        if device.backend != 'gentl' or not device.camera_name:
            raise CameraIdentityError('Invalid GenTL selection. Refresh devices.')
        entries = self._transport.scan(device)
        matches = [(d, native) for d, native in entries if d.camera_name == device.camera_name]
        if len(matches) != 1 or (device.stable_id and sum(
                d.matches_identity(device.stable_id) for d, _ in entries) != 1):
            raise CameraIdentityError('GenTL selection missing or ambiguous. Refresh devices.')
        candidate, native = matches[0]
        if native is None or candidate.model != device.model or candidate.stable_id != device.stable_id:
            raise CameraIdentityError('GenTL identity changed. Refresh devices.')
        self._device = native.create_device()
        try:
            self._device.open(tl.DEVICE_ACCESS_FLAGS_LIST.DEVICE_ACCESS_EXCLUSIVE)
            self._opened = True
            self._remote = RemoteDevice(module=self._device)
            serial = self._read('DeviceSerialNumber', '') or optional(self._device, 'serial_number')
            device.verify_identity('gentl', serial)
            self._info = replace(candidate, serial=serial)
            self._reset_frame_source()
            for name in ('TriggerMode', 'ExposureAuto', 'GainAuto'):
                if self._read(name, 'Off') != 'Off':
                    self._set(name, 'Off')
            self._update_controls()
            if exposure_us is not None and 'exposure' in self.controls:
                self.set_exposure(exposure_us)
            if gain is not None and 'gain' in self.controls:
                self.set_gain(gain)
        except Exception:
            self.close()
            raise

    def close(self):
        self.stop_streaming()
        if self._remote:
            self._remote.node_map.disconnect()
            self._remote = None
        if self._device and self._device.is_open():
            self._device.close()
            if self._device.is_open():
                raise CameraStopError('GenTL device is still open')
        self._device = self._info = None
        self._opened = False

    def get_device_info(self):
        return self._info

    @property
    def _nodes(self):
        return self._remote.node_map

    def _node(self, name):
        from genicam import genapi
        node = getattr(self._nodes, name, None)
        return node if node is not None and genapi.is_available(node) else None

    def _read(self, name, default=None):
        node = self._node(name)
        return node.value if node is not None else default

    def _set(self, name, value):
        node = getattr(self._nodes, name)
        if node.value != value:
            node.value = value
        if node.value != value:
            raise CameraError(f'GenTL rejected {name}={value}')
        return True

    def _update_controls(self):
        from genicam import genapi

        def writable(name):
            node = self._node(name)
            return node is not None and genapi.is_writable(node)

        controls = set()
        if writable('ExposureTime'):
            controls.update(('exposure', 'auto_exposure'))
        if writable('Gain'):
            controls.add('gain')
        if writable('Width') and writable('Height'):
            controls.add('roi')
            if writable('BinningHorizontal') and writable('BinningVertical'):
                controls.add('binning')
        if writable('PixelFormat'):
            controls.add('format')
        self.controls = frozenset(controls)

    def get_exposure(self):
        return self._read('ExposureTime')

    def get_exposure_limits(self):
        node = self._node('ExposureTime')
        return (node.min, node.max) if node is not None else (0., 0.)

    def set_exposure(self, exposure_us):
        node = self._nodes.ExposureTime
        node.value = min(node.max, max(node.min, exposure_us))
        return node.value

    def get_gain(self):
        return self._read('Gain')

    def get_gain_info(self):
        node = self._node('Gain')
        if node is None:
            return {}
        try:
            unit = node.unit
        except Exception:
            # Some GenApi nodes expose numeric gain without readable unit metadata.
            unit = ''
        return dict(min=node.min, max=node.max, value=node.value,
                    unit=unit.strip() if isinstance(unit, str) else '')

    def set_gain(self, value):
        node = self._nodes.Gain
        node.value = min(node.max, max(node.min, value))
        return node.value

    def get_pixel_format(self):
        from ._gentl_transport import FORMATS, bit_depth
        name = self._nodes.PixelFormat.value
        bit_depth(name)
        return dict(symbolic=name, value=FORMATS[name])

    def get_supported_pixel_formats(self):
        from ._gentl_transport import FORMATS
        return [dict(symbolic=name, value=FORMATS[name])
                for name in self._nodes.PixelFormat.symbolics if name in FORMATS]

    def set_pixel_format(self, value_or_name):
        for item in self.get_supported_pixel_formats():
            if value_or_name in item.values():
                return self._set('PixelFormat', item['symbolic'])
        raise CameraError('Unsupported GenTL pixel format')

    def get_bit_depth(self):
        from ._gentl_transport import bit_depth
        return bit_depth(self._nodes.PixelFormat.value)

    def get_roi(self):
        return dict(width=self._nodes.Width.value, height=self._nodes.Height.value,
                    offset_x=self._read('OffsetX', 0), offset_y=self._read('OffsetY', 0))

    def get_sensor_size(self):
        return (self._read('WidthMax') or self._nodes.Width.max + self._read('OffsetX', 0),
                self._read('HeightMax') or self._nodes.Height.max + self._read('OffsetY', 0))

    def get_pixel_pitch_um(self):
        return self._read('SensorPixelWidth'), self._read('SensorPixelHeight')

    def _sampling_factor(self, name):
        return int(str(self._read(name, 1)).removeprefix(name))

    def _binning_axis(self, name):
        from genicam import genapi
        node = self._node(name)
        if node is None or not genapi.is_writable(node):
            return {}, None
        if isinstance(node.value, int):
            return integer_factors(node.min, node.max, node.inc), self._set
        values = {}
        for symbol in node.symbolics:
            suffix = symbol.removeprefix(name)
            if suffix.isdecimal() and int(suffix) > 0:
                values[int(suffix)] = symbol
        return values, self._set

    def set_roi(self, x, y, width, height):
        def write(name, value):
            node = self._node(name)
            if node is None:
                if value:
                    raise CameraError(f'GenTL camera has no {name}')
                return
            value = min(node.max, max(node.min, value))
            self._set(name, value - (value - node.min) % max(1, node.inc))

        for key in ('OffsetX', 'OffsetY'):
            write(key, 0)
        for key, value in zip(('Width', 'Height', 'OffsetX', 'OffsetY'), (width, height, x, y)):
            write(key, value)
        roi = self.get_roi()
        actual = (roi['offset_x'], roi['offset_y'], roi['width'], roi['height'])
        self._roi_aligned = actual != (x, y, width, height)
        return actual

    def reset_roi(self):
        return self.set_roi(0, 0, *self.get_sensor_size())

    def get_status(self):
        if not self._opened:
            return CameraStatus(backend='gentl')

        self._update_controls()
        fmt = self.get_pixel_format()
        exposure, gain = self.get_exposure(), self.get_gain()
        sw, sh = self.get_sensor_size()
        return CameraStatus(
            backend='gentl', device_model=self._info.model, device_serial=self._info.serial,
            device_user_id=self._info.user_id, transport=self._info.transport_name,
            sensor_width=sw, sensor_height=sh, **self.get_roi(),
            pixel_format=fmt['symbolic'], pixel_format_value=fmt['value'], bit_depth=self.get_bit_depth(),
            exposure_us=exposure or 0., gain_db=gain or 0., exposure_known=exposure is not None,
            gain_known=gain is not None, frame_rate=self._read('ResultingFrameRate', 0.),
            acquisition_mode=self._read('AcquisitionMode', ''), trigger_mode=self._read('TriggerMode', ''),
            binning=self.get_binning(), decimation=self.get_decimation(),
            reverse=(self._read('ReverseX', False), self._read('ReverseY', False)),
            is_connected=True, is_streaming=self.is_streaming)

    # Share the MVS volatile watermark and acquisition-mode guard. GenApi
    # uses enum symbols, so no vendor-specific numeric values are assumed.
    def get_enum_param(self, name):
        node = self._node(name)
        return dict(value=node.value, supported=node.symbolics) if node is not None else None

    _read_control_mode = get_enum_param
    set_enum_param = _set
    get_bool_param = _read
    set_bool_param = _set

    def _begin(self, expected_exposure_us=None):
        from ._gentl_transport import Stream
        self._check_start_allowed()
        if not self.is_open or self._stream or self._thread:
            raise CameraError('GenTL camera is closed or already acquiring')
        roi = self.get_roi()
        fmt = self.get_pixel_format()
        if self._expected_frame_shape and (roi['height'], roi['width']) != self._expected_frame_shape:
            raise CameraError('GenTL ROI size changed')
        if self._expected_pixel_type and fmt['value'] != self._expected_pixel_type:
            raise CameraError('GenTL pixel format changed')
        if expected_exposure_us:
            actual = self.get_exposure()
            if actual is None or not math.isclose(actual, expected_exposure_us, rel_tol=1e-6):
                raise CameraError('GenTL exposure changed before acquisition')
        self._settings = GrabSettings()
        try:
            self._settings.prepare(self, 'Continuous')
            self._stream = Stream(self._device, self._nodes,
                                  (roi['width'], roi['height'], fmt['value']))
            self._stream.start()
        except Exception:
            self.stop_streaming()
            raise

    def start_streaming(self):
        self._begin(self._expected_exposure_us)
        self._exit = False
        self._streaming = True
        self._mark_stream_started()
        try:
            self._thread = threading.Thread(target=self._grab_loop, daemon=True)
            self._thread.start()
        except Exception:
            self.stop_streaming()
            raise

    def _grab_loop(self):
        try:
            while not self._exit:
                try:
                    sample = self._stream.read()
                except CameraError as exc:
                    # A bad image has already been requeued. As for MVS,
                    # discard it and let the monitor handle repeated errors.
                    self._record_acquisition_error(exc)
                    continue
                if sample is not None and not self._exit:
                    self._publish_frame(*sample)
        except Exception as exc:
            self._record_acquisition_error(exc)

    def stop_streaming(self):
        self._exit = True
        try:
            self._join_acquisition_thread()
            if self._stream:
                self._stream.stop()
                self._stream = None
            if self._settings:
                self._settings.restore(self)
                self._settings = None
        except Exception as exc:
            self._stop_error = f'GenTL stop failed: {exc}'
            raise CameraStopError(self._stop_error) from exc
        self._stop_error = None

    def _get_auto_exposure_max_value(self):
        return (1 << self.get_bit_depth()) - 1

    def _grab_single_frame(self, timeout_ms, expected_exposure_us=None, *, cancel=None):
        self._begin(expected_exposure_us)
        try:
            deadline = time.monotonic() + timeout_ms / 1000
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    raise CameraError('GenTL capture cancelled')
                sample = self._stream.read()
                if sample is not None:
                    return sample[0]
            raise CameraError('GenTL trial timed out')
        finally:
            self.stop_streaming()


register_backend('gentl', GenTLCamera)
