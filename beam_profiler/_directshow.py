"""Minimal Windows DirectShow bindings. No camera is activated during discovery.

One COM apartment owns the graph until Disconnect. Stopping the graph retains the
selected filter. An OpenCV index alone cannot provide either of these guarantees.
"""

from contextlib import ExitStack, contextmanager
import ctypes as ct
from ctypes import POINTER, WINFUNCTYPE, byref, c_long, c_void_p, c_wchar_p
import time
from uuid import UUID

from ._camera_base import CameraError, CameraStopError


_GUID = ct.c_ubyte * 16
_ole = ct.windll.ole32
_ole.CoTaskMemFree.argtypes = [c_void_p]
_ole.CoTaskMemFree.restype = None


def _id(value):
    return _GUID.from_buffer_copy(UUID(value).bytes_le)


_FILTER = _id('56a86895-0ad4-11ce-b03a-0020af0ba770')
_VIDEO = _id('73646976-0000-0010-8000-00aa00389b71')
_RGB24 = _id('e436eb7d-524f-11ce-9f53-0020af0ba770')
_VIDEO_INFO = _id('05589f80-c356-11ce-bf01-00aa0055595a')
_CAPTURE = _id('fb6c4281-0353-11d1-905f-0000c0cc16ba')
_VFW_S_STATE_INTERMEDIATE = 0x00040237


def _check(hr, action):
    if hr < 0:
        raise CameraError(f'DirectShow {action} failed (0x{hr & 0xffffffff:08X})')
    return hr


def _call(obj, slot, name, *args):
    """Call the named COM vtable entry. Only LONGs and pointers are passed."""
    table = ct.cast(obj, POINTER(POINTER(c_void_p))).contents
    signature = WINFUNCTYPE(c_long, c_void_p, *(c_long if isinstance(a, int) else c_void_p for a in args))
    return _check(signature(table[slot])(obj, *args), name)


def _release(obj):
    if obj:
        _call(obj, 2, 'Release')


def _create(stack, clsid, iid):
    obj = c_void_p()
    _check(_ole.CoCreateInstance(_id(clsid), None, 1, iid, byref(obj)), 'CoCreateInstance')
    stack.callback(_release, obj)
    return obj


def _query(stack, obj, iid):
    result = c_void_p()
    _call(obj, 0, 'QueryInterface', _id(iid), byref(result))
    stack.callback(_release, result)
    return result


def initialize():
    _check(_ole.CoInitializeEx(None, 0), 'CoInitializeEx')


def finalize():
    _ole.CoUninitialize()


class _Variant(ct.Structure):
    _fields_ = [('vt', ct.c_ushort), ('reserved', ct.c_ushort * 3), ('bstr', c_wchar_p), ('padding', c_void_p)]


def _property(bag, key):
    value = _Variant()
    try:
        _call(bag, 3, 'IPropertyBag.Read', c_wchar_p(key), byref(value), None)
        return value.bstr if value.vt == 8 else ''
    finally:
        ct.windll.oleaut32.VariantClear(byref(value))


@contextmanager
def devices():
    """Get passive device monikers and bind only their string property bags."""
    with ExitStack() as stack:
        system = _create(stack, '62be5d10-60eb-11d0-bd3b-00a0c911ce86',
                         _id('29840822-5b84-11d0-bd3b-00a0c911ce86'))
        enum = c_void_p()
        _call(system, 3, 'CreateClassEnumerator', _id('860bb310-5d01-11d0-bd3b-00a0c911ce86'),
              byref(enum), 0)
        stack.callback(_release, enum)
        found = []
        while enum:
            moniker, bag = c_void_p(), c_void_p()
            if _call(enum, 3, 'Next', 1, byref(moniker), None) != 0:
                break
            stack.callback(_release, moniker)
            _call(moniker, 9, 'BindToStorage', None, None,
                  _id('55272a00-42cb-11ce-8135-00aa004bb851'), byref(bag))
            stack.callback(_release, bag)
            try:
                path = (_property(bag, 'DevicePath') or '').casefold()
            except CameraError:
                continue  # Software capture filters may not have a hardware path.
            if path.startswith('\\\\?\\usb#'):
                found.append((path, _property(bag, 'FriendlyName'), moniker))
        yield found


class _MediaType(ct.Structure):
    _fields_ = [('major', _GUID), ('subtype', _GUID), ('fixed', c_long), ('temporal', c_long),
                ('sample_size', ct.c_ulong), ('format', _GUID), ('unknown', c_void_p),
                ('size', ct.c_ulong), ('data', c_void_p)]


class _VideoInfo(ct.Structure):
    _fields_ = [('rects', c_long * 8), ('rate', c_long), ('error_rate', c_long),
                ('interval', ct.c_longlong), ('header_size', c_long), ('width', c_long),
                ('height', c_long), ('planes', ct.c_ushort), ('bits', ct.c_ushort),
                ('compression', c_long), ('image_bytes', ct.c_ulong)]


def _format(grabber):
    media = _MediaType()
    _call(grabber, 5, 'GetConnectedMediaType', byref(media))
    try:
        if (bytes(media.format) != bytes(_VIDEO_INFO) or bytes(media.subtype) != bytes(_RGB24)
                or not media.data or media.size < ct.sizeof(_VideoInfo)):
            raise CameraError('USB camera cannot deliver RGB24 VideoInfo')
        info = _VideoInfo.from_address(media.data)
        if info.width <= 0 or not info.height or info.bits != 24 or info.compression:
            raise CameraError('Invalid USB frame format')
        height = abs(info.height)
        stride = (info.width * 3 + 3) & ~3
        if info.image_bytes and info.image_bytes != height * stride:
            raise CameraError('Unsupported USB row padding')
        fps = 10_000_000 / info.interval if info.interval > 0 else 0.
        return info.width, height, stride, info.height > 0, fps
    finally:
        _ole.CoTaskMemFree(media.data)
        _release(c_void_p(media.unknown))


class _Callback:
    """A graph-owned ISampleGrabberCB. BufferCB must return promptly."""

    def __init__(self, accept):
        self.refs = 1

        def query(this, iid, out):
            out[0] = None
            if ct.string_at(iid, 16) not in (UUID('00000000-0000-0000-c000-000000000046').bytes_le,
                                             UUID('0579154a-2b53-4994-b0d0-e773148eff85').bytes_le):
                return -2147467262  # E_NOINTERFACE
            out[0] = this
            add(this)
            return 0

        def add(this):
            self.refs += 1
            return self.refs

        def release(this):
            self.refs -= 1
            return self.refs

        def receive(this, timestamp, address, length):
            if address and length > 0:
                accept(address, length)
            return 0

        self.functions = [
            WINFUNCTYPE(c_long, c_void_p, c_void_p, POINTER(c_void_p))(query),
            WINFUNCTYPE(c_long, c_void_p)(add), WINFUNCTYPE(c_long, c_void_p)(release),
            WINFUNCTYPE(c_long, c_void_p, ct.c_double, c_void_p)(lambda *_: -2147467263),
            WINFUNCTYPE(c_long, c_void_p, ct.c_double, c_void_p, c_long)(receive),
        ]
        self.table = (c_void_p * 5)(*[ct.cast(f, c_void_p) for f in self.functions])
        self.pointer = ct.cast(self.table, c_void_p)


class Graph:
    def __init__(self):
        self._refs = ExitStack()
        self._callback = None
        self._running = False

    def open(self, path, accept):
        with devices() as found:
            matches = [moniker for key, _, moniker in found if key == path]
            if len(matches) != 1:
                raise CameraError('USB camera missing or ambiguous. Refresh devices.')
            source = c_void_p()
            _call(matches[0], 8, 'BindToObject', None, None, _FILTER, byref(source))
            self._refs.callback(_release, source)
        return self._connect(source, accept)

    def _connect(self, source, accept):
        stack = self._refs
        graph = _create(stack, 'e436ebb3-524f-11ce-9f53-0020af0ba770',
                        _id('56a868a9-0ad4-11ce-b03a-0020af0ba770'))
        builder = _create(stack, 'bf87b6e1-8c27-11d0-b3f0-00aa003761c5',
                          _id('93e5a4e0-2d50-11d2-abfa-00a0c9c6e38d'))
        _call(builder, 3, 'SetFiltergraph', graph)
        sample = _create(stack, 'c1f400a0-3f08-11d3-9f0b-006008039e37', _FILTER)
        sink = _create(stack, 'c1f400a4-3f08-11d3-9f0b-006008039e37', _FILTER)
        grabber = _query(stack, sample, '6b652fff-11fe-4fce-92ad-0266b5d7c78f')
        _call(grabber, 4, 'SetMediaType', byref(_MediaType(major=_VIDEO, subtype=_RGB24,
                                                         format=_VIDEO_INFO)))
        for obj, name in ((source, 'Camera'), (sample, 'Frames'), (sink, 'Sink')):
            _call(graph, 3, 'AddFilter', obj, c_wchar_p(name))
        _call(builder, 7, 'RenderStream', _CAPTURE, _VIDEO, source, sample, sink)
        layout = _format(grabber)
        self._control = _query(stack, graph, '56a868b1-0ad4-11ce-b03a-0020af0ba770')
        self._grabber = grabber
        self._callback = _Callback(accept)
        _call(grabber, 9, 'SetCallback', byref(self._callback.pointer), 1)
        return layout

    def _confirm_state(self, target):
        # Some graphs report the target state with STATE_INTERMEDIATE
        # immediately, even if GetState was given a long timeout.
        deadline = time.monotonic() + 2
        state = c_long(-1)
        while time.monotonic() < deadline:
            hr = _call(self._control, 10, 'GetState', 50, byref(state))
            if hr != _VFW_S_STATE_INTERMEDIATE:
                return hr == 0 and state.value == target
            time.sleep(.01)
        return False

    def start(self):
        self._running = True
        if _call(self._control, 7, 'Run') and not self._confirm_state(2):
            raise CameraError('USB graph has not started')

    def stop(self):
        if self._running:
            _call(self._control, 9, 'Stop')
            if not self._confirm_state(0):
                raise CameraStopError('USB graph has not stopped')
            self._running = False

    def close(self):
        self.stop()
        if self._callback is not None:
            _call(self._grabber, 9, 'SetCallback', None, 1)
        self._refs.close()
        self._callback = None
