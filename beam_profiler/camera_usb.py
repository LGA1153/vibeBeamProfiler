"""Windows USB video-class cameras. DirectShow owns the default capture mode."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import queue
import sys
import threading

import cv2
import numpy as np

from ._camera_base import (
    BaseCamera, CameraError, CameraIdentityError, CameraStopError, CameraStatus, DeviceInfo,
    register_backend,
)


def _gray_frame(data, layout):
    width, height, stride, bottom_up, _ = layout
    if len(data) != stride * height:
        raise CameraError('Unexpected USB frame size')
    bgr = np.ndarray((height, width, 3), dtype=np.uint8, buffer=data, strides=(stride, 3, 1))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return (gray[::-1] if bottom_up else gray).astype(np.float32)


def _enumerate():
    from ._directshow import devices
    with devices() as entries:
        return [DeviceInfo(
            index=i, transport=0, transport_name='USB / DirectShow', model=name, serial='',
            user_id='', ip='N/A', subnet_mask='N/A', gateway='N/A', mac='', manufacturer='',
            firmware_version='', device_version='', backend='usb', camera_name=path)
            for i, (path, name, _) in enumerate(entries)]


class UsbCamera(BaseCamera):
    """A device path locates a manual selection. It is never a serial number."""

    _executor = None
    controls = frozenset()

    def __init__(self):
        super().__init__()
        self._graph = self._info = self._layout = None
        self._samples = queue.Queue(maxsize=1)
        self._exit = True

    @staticmethod
    def is_sdk_available():
        return sys.platform == 'win32'

    @staticmethod
    def get_sdk_version():
        return 'Windows DirectShow'

    @classmethod
    def init_sdk(cls):
        from . import _directshow
        if cls._executor is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='DirectShow')
            try:
                pool.submit(_directshow.initialize).result()
            except Exception:
                pool.shutdown()
                raise
            cls._executor = pool

    @classmethod
    def finalize_sdk(cls):
        if cls._executor:
            from . import _directshow
            cls._executor.submit(_directshow.finalize).result()
            cls._executor.shutdown()
            cls._executor = None

    @classmethod
    def _call(cls, fn, *args):
        if not cls._executor:
            raise CameraError('Initialize DirectShow first')
        return cls._executor.submit(fn, *args).result()

    @classmethod
    def enumerate_devices(cls):
        if cls._executor:
            return cls._call(_enumerate)
        from . import _directshow
        _directshow.initialize()
        try:
            return _enumerate()
        finally:
            _directshow.finalize()

    def open(self, device_index=0, exposure_us=None, gain=None):
        devices = self.enumerate_devices()
        if not 0 <= device_index < len(devices):
            raise CameraError('USB camera unavailable. Refresh devices.')
        self.open_selected(devices[device_index], exposure_us=exposure_us, gain=gain)

    def open_selected(self, device, *, exposure_us=None, gain=None):
        from ._directshow import Graph
        if self._graph:
            raise CameraError('Close the previous USB camera first')
        if device.backend != 'usb' or device.stable_id or not device.camera_name:
            raise CameraIdentityError('Invalid USB selection. Refresh devices.')
        self._graph = Graph()
        try:
            self._layout = self._call(self._graph.open, device.camera_name, self._receive)
            self._info = device
            self._reset_frame_source()
            self._opened = True
        except Exception:
            self.close()
            raise

    def close(self):
        if self._graph:
            self.stop_streaming()
            self._call(self._graph.close)
            self._graph = self._info = self._layout = None
            self._opened = False

    def get_device_info(self):
        return self._info

    def get_status(self):
        if not self._opened:
            return CameraStatus(backend='usb')
        width, height, _, _, fps = self._layout
        return CameraStatus(
            backend='usb', device_model=self._info.model, transport=self._info.transport_name,
            width=width, height=height, pixel_format='RGB24 → Gray8', bit_depth=8,
            frame_rate=fps, is_connected=True, is_streaming=self.is_streaming,
            exposure_known=False, gain_known=False)

    def get_exposure_limits(self):
        return 0., 0.

    def get_bit_depth(self):
        return 8

    def get_supported_pixel_formats(self):
        return []

    def _receive(self, address, size):
        # Do not block the DirectShow delivery thread or retain its pointer.
        if self._exit or self._samples.full():
            return
        try:
            if size != self._layout[1] * self._layout[2]:
                raise CameraError('USB video format changed')
            self._samples.put_nowait(ctypes.string_at(address, size))
        except queue.Full:
            pass
        except Exception as exc:
            self._record_acquisition_error(exc)

    def _grab_loop(self):
        while not self._exit:
            try:
                data = self._samples.get(timeout=.1)
                frame = _gray_frame(data, self._layout)
                if not self._exit:
                    self._publish_frame(frame, {'color_converted_to_mono': True})
            except queue.Empty:
                continue
            except Exception as exc:
                self._record_acquisition_error(exc)

    def start_streaming(self):
        self._check_start_allowed()
        if not self.is_open or self.is_streaming:
            raise CameraError('USB camera is closed or already acquiring')
        self._samples = queue.Queue(maxsize=1)
        self._exit = False
        self._mark_stream_started()
        self._streaming = True
        try:
            self._call(self._graph.start)
            self._thread = threading.Thread(target=self._grab_loop, daemon=True)
            self._thread.start()
        except Exception:
            self.stop_streaming()
            raise

    def stop_streaming(self):
        if not self._streaming and not self._stop_error:
            return
        self._exit = True
        try:
            self._call(self._graph.stop)
            self._join_acquisition_thread()
        except Exception as exc:
            self._stop_error = f'USB stop failed: {exc}'
            raise CameraStopError(self._stop_error) from exc
        self._stop_error = None


register_backend('usb', UsbCamera)
