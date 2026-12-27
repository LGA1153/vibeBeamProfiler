"""GenTL is optional. Identity checks also run in the base environment."""

from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from beam_profiler._camera_base import CameraError, CameraIdentityError, CameraStopError
from beam_profiler.camera_gentl import GenTLCamera
from beam_profiler.camera_session import same_device
from tests.fake_camera import device
from tests.test_camera_commands import SessionTest


class TestGenTLGain(unittest.TestCase):
    def test_gain_unit_is_optional_and_device_specific(self):
        class UnreadableUnit(SimpleNamespace):
            @property
            def unit(self):
                raise RuntimeError('Unit unavailable')

        values = dict(min=0, max=24, value=1.5)
        camera = GenTLCamera()
        for node, expected in (
            (SimpleNamespace(**values, unit=' dB '), 'dB'),
            (SimpleNamespace(**values, unit='x'), 'x'),
            (SimpleNamespace(**values, unit='  '), ''),
            (SimpleNamespace(**values, unit=None), ''),
            (SimpleNamespace(**values), ''),
            (UnreadableUnit(**values), ''),
        ):
            with self.subTest(node=node), patch.object(camera, '_node', return_value=node):
                self.assertEqual(camera.get_gain_info(), dict(**values, unit=expected))
        with patch.object(camera, '_node', return_value=None):
            self.assertEqual(camera.get_gain_info(), {})


class TestGenTLOwnership(SessionTest):
    async def test_same_camera_on_another_transport_is_blocked_before_open(self):
        a = await self.cameras.connect(self.a, start=True)
        alias = replace(self.a, backend='gentl', camera_name='interface/device')
        self.cameras.devices.append(alias)
        self.assertTrue(same_device(alias, a.device))
        self.assertFalse(same_device(alias, self.b))
        self.assertIs(self.cameras.conflicting_session(alias), a)
        with self.assertRaisesRegex(CameraError, 'owned'):
            await self.cameras.connect(alias, start=True)
        self.assertEqual(self.bus.streaming, {a.manager})
        self.assertNotIn(('A', 'stop'), self.bus.events)
        a.unverified_handle = True
        self.assertIs(self.cameras.conflicting_session(replace(alias, serial='C')), a)

    async def test_failed_stop_blocks_stream_restart_and_retries_same_release(self):
        cam = GenTLCamera()
        stream = cam._stream = Mock()
        stream.stop.side_effect = [RuntimeError('native error'), None]
        with self.assertRaises(CameraStopError):
            cam.stop_streaming()
        self.assertIs(cam._stream, stream)
        with self.assertRaises(CameraStopError):
            cam._check_start_allowed()
        cam.stop_streaming()
        self.assertEqual(stream.stop.call_count, 2)
        self.assertIsNone(cam.stop_error)

    async def test_rejected_image_is_skipped_without_losing_the_next_frame(self):
        cam = GenTLCamera()
        cam._exit = False
        cam._stream = Mock()
        sample = (np.full((2, 3), 42, np.float32), {'frame_num': 11})
        cam._stream.read.side_effect = [CameraError('Incomplete image'), sample]

        def receive(frame, info):
            cam._exit = True
        with patch.object(cam, '_publish_frame', side_effect=receive) as publish:
            cam._grab_loop()
        publish.assert_called_once()
        self.assertIs(publish.call_args.args[0], sample[0])
        self.assertEqual(publish.call_args.args[1]['frame_num'], 11)
        self.assertEqual(cam._stream.read.call_count, 2)

    async def test_missing_optional_package_does_not_break_base_installation(self):
        with patch.dict('sys.modules', {'beam_profiler._gentl_transport': None}):
            with self.assertRaisesRegex(CameraError, 'uv sync --extra gentl'):
                GenTLCamera.init_sdk('vendor.cti')


@unittest.skipUnless(importlib.util.find_spec('harvesters'), 'Install the gentl extra for native buffer tests')
class TestGenTL(unittest.TestCase):
    def setUp(self):
        from beam_profiler import _gentl_transport as transport
        self.t = transport

    def buffer(self, data, name='Mono8', w=2, h=1, **options):
        values = dict(width=w, height=h, pixel_format=self.t.FORMATS[name], tl_type='U3V',
                      raw_buffer=data, image_offset=0, size_filled=len(data), padding_x=0,
                      pixel_endianness=0, is_complete=lambda: True)
        values.update(options)
        return SimpleNamespace(**values)

    def test_binning_uses_writable_genapi_symbols_and_integer_steps(self):
        camera = GenTLCamera()
        camera._opened = True
        nodes = SimpleNamespace(
            BinningHorizontal=SimpleNamespace(value='BinningHorizontal1',
                                             symbolics=['BinningHorizontal1', 'BinningHorizontal2',
                                                        'BinningHorizontal3']),
            BinningVertical=SimpleNamespace(value=1, min=1, max=7, inc=2),
            Width=SimpleNamespace(value=60), Height=SimpleNamespace(value=48))
        camera._remote = SimpleNamespace(node_map=nodes)
        camera.reset_roi = Mock(return_value=(0, 0, 20, 16))
        camera.get_sensor_size = Mock(return_value=(20, 16))
        with patch('genicam.genapi.is_available', return_value=True), \
                patch('genicam.genapi.is_writable', return_value=True) as writable:
            camera._update_controls()
            self.assertIn('binning', camera.controls)
            self.assertEqual(camera.get_supported_binning(), (1, 3))
            camera.set_binning(3)
            self.assertEqual(nodes.BinningHorizontal.value, 'BinningHorizontal3')
            self.assertEqual(nodes.BinningVertical.value, 3)
            camera.reset_roi.assert_called_once()
            writable.side_effect = lambda node: node is not nodes.BinningVertical
            camera._update_controls()
            self.assertNotIn('binning', camera.controls)
            self.assertEqual(camera.get_supported_binning(), ())

    def decode(self, buf):
        return self.t.decode_buffer(buf, (buf.width, buf.height, buf.pixel_format))

    def test_offset_padding_and_owned_pixels(self):
        data = bytearray([0, 12, 50, 99, 24, 80, 99])
        result = self.decode(self.buffer(data, h=2, padding_x=1, image_offset=1))
        data[:] = bytes(len(data))
        np.testing.assert_array_equal(result, [[12, 50], [24, 80]])
        self.assertEqual(result.dtype, np.float32)

    def test_unsigned_counts_endianness_and_distinct_packed_layouts(self):
        for name, data, expected in (
            ('Mono12', bytes.fromhex('23015604'), [0x123, 0x456]),
            ('Mono12Packed', bytes.fromhex('126345'), [0x123, 0x456]),
            ('Mono12p', bytes.fromhex('236145'), [0x123, 0x456]),
            ('Mono10p', bytes.fromhex('ffffffffffff')[:5], [1023]*4),
            ('RGB8', bytes.fromhex('ff00000000ff'), [76, 29]),
            ('BGR8', bytes.fromhex('ff00000000ff'), [29, 76]),
        ):
            with self.subTest(name=name):
                np.testing.assert_array_equal(self.decode(self.buffer(data, name, len(expected))), [expected])
        big = self.t.tl.PIXELENDIANNESS_IDS.PIXELENDIANNESS_BIG
        frame = self.decode(self.buffer(bytes.fromhex('ffff0011'), 'Mono16', pixel_endianness=big))
        np.testing.assert_array_equal(frame, [[65535, 17]])

    def test_invalid_buffers_and_unsupported_signed_formats_rejected(self):
        for buf in (self.buffer(b'AB', size_filled=1), self.buffer(b'AB', image_offset=5),
                    self.buffer(b'AB', is_complete=lambda: False),
                    self.buffer(b'ABCD', 'Mono10'), self.buffer(b'ABCD', 'Mono16', tl_type='GEV'),
                    self.buffer(b'ABCD', 'Mono16', pixel_endianness=123)):
            with self.assertRaises(CameraError):
                self.decode(buf)
        with self.assertRaises(CameraError):
            self.t.decode_buffer(self.buffer(b'ABC'), (3, 1, self.t.FORMATS['Mono8']))
        with self.assertRaises(CameraError):
            self.t.bit_depth('Mono8s')

    def test_refresh_reuses_interface_without_creating_device(self):
        transport = self.t.Transport.__new__(self.t.Transport)
        transport.system = Mock()
        transport.interfaces = {}
        entry = Mock(id_='interface')
        transport.system.interface_info_list = [entry]
        interface = entry.create_interface.return_value
        descriptor = Mock(serial_number='S1', id_='key', model='USB3 camera', tl_type='U3V')
        interface.device_info_list = [descriptor]
        self.assertEqual(transport.scan()[0][0].stable_id, 'gentl:serial:S1')
        interface.device_info_list = []
        self.assertEqual(transport.scan(), [])
        entry.create_interface.assert_called_once()
        interface.close.assert_not_called()
        descriptor.create_device.assert_not_called()

    def test_wrong_serial_on_handle_closes_before_writing_any_setting(self):
        cam = GenTLCamera()
        native = Mock()
        selected = device('TARGET', backend='gentl', name='interface/id')
        cam._transport = Mock()
        cam._transport.scan.return_value = [(selected, native)]
        handle = native.create_device.return_value
        handle.is_open.side_effect = [True, False]
        with patch('harvesters.core.RemoteDevice'), patch.object(cam, '_read', return_value='OTHER'), \
                patch.object(cam, '_set') as write, self.assertRaises(CameraIdentityError):
            cam.open_selected(selected, exposure_us=10)
        write.assert_not_called()
        handle.close.assert_called_once()
        self.assertFalse(cam.is_open)

    def test_wait_for_next_frame_yields_to_python_and_bounds_native_wait(self):
        stream = self.t.Stream(None, Mock(), (2, 1, self.t.FORMATS['Mono8']))
        stream.ds, stream.event = Mock(), Mock(num_in_queue=0)
        with patch.object(self.t.time, 'sleep') as sleep:
            self.assertIsNone(stream.read())
            sleep.assert_called_once()
            stream.event.update_event_data.assert_not_called()
        stream.event.num_in_queue = 1
        stream.event.buffer = self.buffer(b'AB')
        stream.event.buffer.frame_id = 10
        frame, meta = stream.read()
        np.testing.assert_array_equal(frame, [[65, 66]])
        self.assertEqual(meta['frame_num'], 10)
        self.assertLessEqual(stream.event.update_event_data.call_args.args[0], 10)
        stream.event.update_event_data.side_effect = UnicodeDecodeError('utf8', b'x', 0, 1, 'driver')
        with patch.object(self.t.time, 'perf_counter', side_effect=[1., 1.001]), \
                self.assertRaises(UnicodeDecodeError):
            stream.read()
        with patch.object(self.t.time, 'perf_counter', side_effect=[1., 1.01]):
            self.assertIsNone(stream.read())

    def test_exposure_or_roi_change_before_grab_rejected(self):
        cam = GenTLCamera()
        cam._opened = True
        code = self.t.FORMATS['Mono8']
        with patch.object(cam, 'get_roi', return_value=dict(width=48, height=64)), \
                patch.object(cam, 'get_pixel_format', return_value=dict(value=code)), \
                patch.object(cam, 'get_exposure', return_value=5000):
            cam.expect_frame_format(64, 48, code)
            with self.assertRaisesRegex(CameraError, 'ROI'):
                cam.start_streaming()
            cam.expect_frame_format(48, 64, code)
            with self.assertRaisesRegex(CameraError, 'exposure'):
                cam._grab_single_frame(500, expected_exposure_us=3000)
        self.assertIsNone(cam._stream)

    def test_buffer_is_returned_on_rejected_image_and_stop_is_retryable(self):
        stream = self.t.Stream(None, Mock(), (2, 1, self.t.FORMATS['Mono8']))
        stream.ds, stream.event = Mock(), Mock()
        stream.event.buffer = self.buffer(b'A')
        with self.assertRaises(CameraError):
            stream.read()
        stream.ds.queue_buffer.assert_called_once_with(stream.event.buffer)
        stream.started = stream.command_sent = True
        stream.ds.is_grabbing.side_effect = [True, True, True, False]
        with self.assertRaises(CameraStopError):
            stream.stop()
        stream.ds.close.assert_not_called()
        stream.stop()
        stream.nodes.AcquisitionStop.execute.assert_called_once()
        stream.ds.close.assert_called_once()
