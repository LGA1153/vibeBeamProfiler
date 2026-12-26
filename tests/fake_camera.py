"""Deterministic passive backend with a handle and acquisition audit trail."""

from dataclasses import replace
import threading
from unittest.mock import patch

import numpy as np

from beam_profiler import _camera_base
from beam_profiler._camera_base import (
    BaseCamera, CameraError, CameraStatus, CameraStopError, DeviceInfo,
)


def device(serial='A', index=0, *, backend='fake', mac='', name=''):
    return DeviceInfo(index, 0, 'USB3', 'Test', serial, '', '', '', '', mac, '', '', '',
                      backend, name)


class Gate:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self):
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError('Test did not release the driver')


class FakeBus:
    def __init__(self, *serials):
        self.devices = [device(s, i) for i, s in enumerate(serials)]
        self.events = []
        self.opened = set()
        self.streaming = set()
        self.peak_handles = self.peak_streams = 0
        self.gates = {}
        self.failures = set()
        self.scan_error = ''
        self.scans = 0

    def install(self, test):
        driver = type('Camera', (FakeCamera,), {'bus': self})
        test.enterContext(patch.dict(_camera_base._BACKEND_REGISTRY, {'fake': driver}, clear=True))
        return driver

    def record(self, camera, name):
        serial = camera.device.serial
        self.peak_handles = max(self.peak_handles, len(self.opened))
        self.peak_streams = max(self.peak_streams, len(self.streaming))
        self.events.append((serial, name))
        gate = self.gates.get((serial, name))
        if gate:
            gate.wait()
        if (serial, name) in self.failures:
            error = CameraStopError if name == 'stop' else CameraError
            raise error(f'{serial} {name} rejected')


class FakeCamera(BaseCamera):
    bus: FakeBus

    @staticmethod
    def is_sdk_available():
        return True

    @classmethod
    def init_sdk(cls):
        cls.bus.events.append(('', 'init'))

    @classmethod
    def finalize_sdk(cls):
        assert not cls.bus.opened
        cls.bus.events.append(('', 'finalize'))

    @classmethod
    def enumerate_devices(cls):
        raise AssertionError('Active enumeration forbidden')

    @classmethod
    def enumerate_devices_without_opening(cls):
        cls.bus.scans += 1
        if cls.bus.scan_error:
            raise CameraError(cls.bus.scan_error)
        return list(cls.bus.devices)

    def __init__(self):
        super().__init__()
        self.exposure = 5000.0
        self.gain = 0.0
        self.roi = (0, 0, 64, 48)
        self.pixel_format = 'Mono8'
        self.readout = {}
        self.worker_alive = True

    def open(self, device_index=0, exposure_us=None, gain=None):
        self.device = self.bus.devices[device_index]
        assert all(other.device.serial != self.device.serial for other in self.bus.opened)
        self._opened = True
        self.bus.opened.add(self)
        self.bus.record(self, 'open')

    def get_device_info(self):
        return self.device

    def close(self):
        if self._opened:
            assert not self._streaming
            self.bus.record(self, 'close')
            self._opened = False
            self.bus.opened.remove(self)

    def start_streaming(self):
        assert self._opened and not self._streaming
        self._streaming = self.worker_alive = True
        self._mark_stream_started()
        self.bus.streaming.add(self)
        self.bus.record(self, 'start')

    def stop_streaming(self):
        if self._streaming:
            self.bus.record(self, 'stop')
            self._streaming = False
            self.bus.streaming.remove(self)

    def get_acquisition_health(self):
        return replace(super().get_acquisition_health(),
                       thread_alive=self.worker_alive and self._streaming)

    def publish(self, value=1):
        _, _, width, height = self.roi
        self._publish_frame(np.full((height, width), value, dtype=np.float32), {'frame_num': 1})

    def get_status(self):
        self.bus.record(self, 'read')
        x, y, width, height = self.roi
        return CameraStatus(device_model=self.device.model, device_serial=self.device.serial,
                            backend=self.device.backend, sensor_width=64, sensor_height=48,
                            offset_x=x, offset_y=y, width=width, height=height,
                            transport='USB3', exposure_us=self.exposure, gain_db=self.gain,
                            pixel_format=self.pixel_format, bit_depth=int(self.pixel_format[4:]))

    def get_exposure_limits(self):
        return (44.0, 830000.0)

    def get_exposure(self):
        return self.exposure

    def set_exposure(self, value):
        self.bus.record(self, 'exposure')
        self.exposure = float(value)
        return self.exposure

    def get_gain(self):
        return self.gain

    def set_gain(self, value):
        self.bus.record(self, 'gain')
        self.gain = value
        return self.gain

    def get_gain_info(self):
        return {'value': self.gain, 'min': 0, 'max': 20, 'step': 0.1}

    def get_roi(self):
        x, y, w, h = self.roi
        return dict(offset_x=x, offset_y=y, width=w, height=h)

    def reset_roi(self):
        return self.set_roi(0, 0, 64, 48)

    def set_roi(self, *roi):
        self.bus.record(self, 'roi')
        self.roi = tuple(roi)
        return self.roi

    def set_pixel_format(self, value):
        self.bus.record(self, 'format')
        self.pixel_format = value
        return True

    def get_supported_pixel_formats(self):
        return [{'symbolic': f'Mono{b}', 'value': b} for b in (8, 12, 16)]

    def get_readout_config(self):
        return self.readout.copy()

    def set_readout_config(self, **settings):
        self.bus.record(self, 'readout')
        self.readout.update(settings)
