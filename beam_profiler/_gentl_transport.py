"""GenTL device descriptors, image decoding and stream ownership."""

import time

import cv2
from genicam import gentl as tl
from harvesters.util.pfnc import Dictionary, symbolics
import numpy as np

from ._camera_base import CameraError, CameraStopError, DeviceInfo
from ._gentl_producer import Producer, optional
from .utils import buffer_to_numpy


_DEPTHS = {'Mono8': 8, 'Mono10': 10, 'Mono12': 12, 'Mono14': 14, 'Mono16': 16,
           'Mono10Packed': 10, 'Mono12Packed': 12, 'Mono10p': 10, 'Mono12p': 12,
           'RGB8': 8, 'BGR8': 8}
FORMATS = {name: code for code, name in symbolics.items() if name in _DEPTHS}


def bit_depth(name: str) -> int:
    if name not in FORMATS:
        raise CameraError(f'Unsupported GenTL format {name}. Select unsigned Mono8/10/12/14/16 or RGB8/BGR8.')
    return _DEPTHS[name]


def descriptor(index: int, record: dict) -> DeviceInfo:
    return DeviceInfo(index=index, backend='gentl', transport=0, ip='N/A',
                      subnet_mask='N/A', gateway='N/A', mac='', firmware_version='', **record)


class Transport(Producer):
    def scan(self):
        return [(descriptor(i, record), device)
                for i, (record, device) in enumerate(self.records())]


def decode_buffer(buffer, expected: tuple[int, int, int]) -> np.ndarray:
    """Copy only verified rows before returning the producer's buffer to the queue."""
    if not buffer.is_complete():
        raise CameraError('Incomplete GenTL image')
    w, h, code = expected
    if (buffer.width, buffer.height, buffer.pixel_format) != expected:
        raise CameraError('GenTL image geometry or pixel format changed')
    name = symbolics[code]
    depth = bit_depth(name)
    bits = (code >> 16) & 255
    if w <= 0 or h <= 0 or w * bits % 8:
        raise CameraError('Invalid GenTL row size')
    row = w * bits // 8
    offset, stride = buffer.image_offset, row + buffer.padding_x
    data = buffer.raw_buffer
    end = offset + (h - 1) * stride + row
    if offset < 0 or stride < row or end > min(buffer.size_filled, len(data)):
        raise CameraError('Short GenTL image buffer')
    pixels = np.ndarray((h, row), dtype=np.uint8, buffer=data, offset=offset, strides=(stride, 1))
    if name in ('RGB8', 'BGR8'):
        convert = cv2.COLOR_RGB2GRAY if name == 'RGB8' else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(pixels.reshape(h, w, 3), convert).astype(np.float32)
    if bits == 16:
        # U3V uses little endian. GEV producers can report big endian explicitly.
        endian = optional(buffer, 'pixel_endianness', 0)
        order = tl.PIXELENDIANNESS_IDS
        big = endian == order.PIXELENDIANNESS_BIG
        if not (big or endian == order.PIXELENDIANNESS_LITTLE or (not endian and buffer.tl_type == 'U3V')):
            raise CameraError('Cannot verify GenTL byte order for 16-bit storage')
        frame = pixels.view('>u2' if big else '<u2').astype(np.float32)
        if depth < 16 and frame.max() >= 1 << depth:
            raise CameraError('GenTL pixel exceeds declared bit depth')
        return frame
    if name.endswith('Packed'):
        packed = np.ascontiguousarray(pixels)
        return buffer_to_numpy(packed.ctypes.data, w, h, code)
    if name.endswith('p'):
        return Dictionary.get_proxy(name).expand(pixels.ravel()).reshape(h, w).astype(np.float32)
    return pixels.astype(np.float32)


class Stream:
    """Keep each release step retryable, including after a partially failed start."""

    def __init__(self, device, nodes, expected):
        self.device, self.nodes, self.expected = device, nodes, expected
        self.ds = None
        self.event = None
        self.buffers = []
        self.locked = self.started = self.command_sent = False

    def start(self):
        ids = self.device.data_stream_ids
        if len(ids) != 1:
            raise CameraError('Expected a single GenTL image stream')
        ds = self.ds = self.device.create_data_stream()
        ds.open(ids[0])
        self.event = tl.EventManagerNewBuffer(ds.register_event(tl.EVENT_TYPE_LIST.EVENT_NEW_BUFFER))
        size = ds.payload_size if ds.defines_payload_size() else self.nodes.PayloadSize.value
        for i in range(max(4, optional(ds, 'buffer_announce_min', 1))):
            token = tl.BufferToken(bytes(size), i)
            buffer = ds.announce_buffer(token)
            self.buffers.append((token, buffer))
            ds.queue_buffer(buffer)
        if hasattr(self.nodes, 'TLParamsLocked'):
            self.locked = True
            self.nodes.TLParamsLocked.value = 1
        self.started = True
        ds.start_acquisition(tl.ACQ_START_FLAGS_LIST.ACQ_START_FLAGS_DEFAULT, -1)
        self.command_sent = True
        self.nodes.AcquisitionStart.execute()

    def read(self):
        # The genicam binding holds the GIL in EventGetData. A long native
        # wait blocks the web server and analysis even on a worker thread.
        # Only wait in Python when empty. Bound the native wait for producers
        # without a queue counter, and drain ready buffers without sleeping.
        if optional(self.event, 'num_in_queue', None) == 0:
            time.sleep(.003)
            return None
        timeout_ms = 10
        began = time.perf_counter()
        try:
            self.event.update_event_data(timeout_ms)
        except tl.TimeoutException:
            time.sleep(.003)
            return None
        except UnicodeDecodeError:
            # MvProducerU3V 4.7 can supply non-UTF8 text when a wait expires.
            # Only tolerate it at the timeout boundary. No image is published
            # and the independent stale-frame watchdog continues to run.
            if time.perf_counter() - began >= timeout_ms / 1000 - .002:
                time.sleep(.003)
                return None
            raise
        buffer = self.event.buffer
        try:
            frame = decode_buffer(buffer, self.expected)
            name = symbolics[self.expected[2]]
            return frame, dict(frame_num=optional(buffer, 'frame_id', None),
                               pixel_type=self.expected[2], color_converted_to_mono=not name.startswith('Mono'))
        finally:
            self.ds.queue_buffer(buffer)

    def stop(self):
        if self.command_sent:
            self.nodes.AcquisitionStop.execute()
            self.command_sent = False
        if self.started:
            if self.ds.is_grabbing():
                self.ds.stop_acquisition(tl.ACQ_STOP_FLAGS_LIST.ACQ_STOP_FLAGS_KILL)
            if self.ds.is_grabbing():
                raise CameraStopError('GenTL stream still running')
            self.started = False
        if self.locked:
            self.nodes.TLParamsLocked.value = 0
            self.locked = False
        if self.ds and self.ds.is_open():
            if self.event:
                self.ds.flush_buffer_queue(tl.ACQ_QUEUE_TYPE_LIST.ACQ_QUEUE_ALL_DISCARD)
                self.event.flush_event_queue()
                self.event.unregister_event()
                self.event = None
            while self.buffers:
                self.ds.revoke_buffer(self.buffers[-1][1])
                self.buffers.pop()
            self.ds.close()
