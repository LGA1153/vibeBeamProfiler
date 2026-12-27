"""Automatic GenTL discovery, alternate routes and backend ownership."""

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from beam_profiler import _camera_base as base
from beam_profiler import _gentl_discovery as discovery
from beam_profiler.camera_gentl import GenTLCamera
from beam_profiler.camera_session import same_device
from beam_profiler.preferences import StartupPreferences
from tests.fake_camera import FakeBus, FakeCamera, device
from tests.test_camera_commands import SessionTest


class TestProducerPath(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {
            discovery.SEARCH_PATH: str(self.folder), 'VIBEBEAM_GENTL_CTI': ''}))

    def test_search_order_case_duplicates_and_empty_entries(self):
        other = self.folder / 'more'
        other.mkdir()
        (self.folder / 'directory.cti').mkdir()
        for name in ('B.cti', 'a.CTI', 'file.cti.bak', 'more/c.cti'):
            (self.folder / name).touch()
        os.environ[discovery.SEARCH_PATH] = os.pathsep.join((
            '', '.', 'relative', str(self.folder / 'missing'), f'"{other}"',
            str(self.folder), str(other), ''))
        self.assertEqual(discovery.producer_paths(), [
            other / 'c.cti', self.folder / 'a.CTI', self.folder / 'B.cti'])

    def test_optional_dependency_is_silent_until_explicitly_requested(self):
        with patch('importlib.util.find_spec', return_value=None):
            self.assertFalse(GenTLCamera.is_sdk_available())
            os.environ['VIBEBEAM_GENTL_CTI'] = 'manual.cti'
            self.assertTrue(GenTLCamera.is_sdk_available())

    def test_native_probe_uses_bounded_isolated_process_and_checks_cleanup(self):
        probe = Mock(returncode=0, stdout=b'text\nGENTL_DEVICES=[]\n', stderr=b'')
        path = self.folder / 'vendor.cti'
        with patch.object(subprocess, 'run', return_value=probe) as run:
            self.assertEqual(discovery._probe(path), [])
            self.assertIn('-I', run.call_args.args[0])
            self.assertGreater(run.call_args.kwargs['timeout'], 0)
            probe.returncode = 17
            with self.assertRaisesRegex(base.CameraError, '17'):
                discovery._probe(path)
            probe.returncode, probe.stdout = 0, b'no devices'
            with self.assertRaisesRegex(base.CameraError, 'No device list'):
                discovery._probe(path)
            run.side_effect = subprocess.TimeoutExpired('probe', 5)
            with self.assertRaisesRegex(base.CameraError, 'timed out'):
                discovery._probe(path)

    def test_different_producer_keys_do_not_prove_distinct_physical_cameras(self):
        a = device('', backend='gentl', name='a.cti|if0/0')
        b = device('', backend='gentl', name='b.cti|if2/1')
        self.assertTrue(same_device(a, b))
        self.assertFalse(same_device(replace(a, serial='A'), replace(b, serial='B')))
        self.assertFalse(same_device(a, replace(b, camera_name='a.cti|if0/1')))


@unittest.skipUnless(importlib.util.find_spec('harvesters'), 'Install the gentl extra for transport tests')
class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.a, self.b = (self.folder / name for name in ('a.cti', 'b.cti'))
        self.a.touch()
        self.b.touch()
        self.enterContext(patch.dict(os.environ, {
            discovery.SEARCH_PATH: str(self.folder), 'VIBEBEAM_GENTL_CTI': ''}))
        self.transport = self.enterContext(patch('beam_profiler._gentl_transport.Transport'))
        self.probe = self.enterContext(patch.object(discovery, '_probe'))
        self.probe.side_effect = lambda p: [self.record(p.stem)]
        self.addCleanup(GenTLCamera.finalize_sdk)

    @staticmethod
    def record(serial):
        return dict(serial=serial, manufacturer='Vendor', model='Test', user_id='',
                    device_version='', transport_name='GenTL U3V', camera_name='if0/0')

    def test_auto_discovers_all_and_refresh_reuses_only_selected_producer(self):
        self.assertTrue(GenTLCamera.is_sdk_available())
        GenTLCamera.init_sdk()
        self.transport.assert_not_called()
        a, b = GenTLCamera.enumerate_devices_without_opening()
        self.assertEqual([(d.index, d.serial) for d in (a, b)], [(0, 'a'), (1, 'b')])
        self.assertNotEqual(a.camera_name, b.camera_name)
        self.transport.assert_not_called()
        live = self.transport.return_value
        live.scan.return_value = [(device('b', backend='gentl', name='if0/0'), Mock())]
        self.probe.reset_mock()
        entries = GenTLCamera._transport.scan(b)
        self.assertIs(entries[1][1], live.scan.return_value[0][1])
        self.transport.assert_called_once_with(self.b)
        self.probe.assert_called_once_with(self.a)
        self.a.unlink()
        camera, = GenTLCamera.enumerate_devices()
        self.assertEqual((camera.index, camera.serial), (0, 'b'))
        self.assertEqual(live.scan.call_count, 2)
        live.close.assert_not_called()
        GenTLCamera.finalize_sdk()
        live.close.assert_called_once()

    def test_explicit_flag_overrides_env_and_disables_search(self):
        os.environ['VIBEBEAM_GENTL_CTI'] = str(self.a)
        for explicit, expected in ((self.b, self.b), (None, self.a)):
            GenTLCamera.init_sdk(explicit)
            self.transport.assert_called_with(expected)
            self.assertTrue(GenTLCamera.explicit_producer)
            self.transport.return_value.scan.return_value = []
            self.assertEqual(GenTLCamera.enumerate_devices(), [])
            self.probe.assert_not_called()
            GenTLCamera.finalize_sdk()
        self.assertFalse(GenTLCamera.explicit_producer)

    def test_bad_producer_does_not_hide_working_devices_and_refresh_retries(self):
        def scan(path):
            if path == self.a:
                raise subprocess.TimeoutExpired('probe', 5)
            return [self.record('B')]
        self.probe.side_effect = scan
        devices, errors = base.enumerate_all_devices_with_errors(
            allow_camera_open=False, drivers={'gentl': GenTLCamera})
        self.assertEqual([d.serial for d in devices], ['B'])
        self.assertIn('a.cti', errors['gentl'])
        self.probe.side_effect = OSError('bad DLL')
        with self.assertRaisesRegex(base.CameraError, 'bad DLL'):
            GenTLCamera.enumerate_devices()
        self.probe.side_effect = lambda p: [self.record(p.stem)]
        self.assertEqual(len(GenTLCamera.enumerate_devices()), 2)
        self.assertFalse(GenTLCamera.scan_warning)

    def test_duplicate_descriptor_across_producers_is_collapsed_but_ambiguity_is_not(self):
        self.probe.side_effect = lambda p: [dict(self.record('S'), camera_name=p.stem + '/device')]
        camera, = GenTLCamera.enumerate_devices()
        self.assertIn('a.cti', camera.camera_name)
        self.probe.side_effect = lambda p: [self.record('S'), self.record('S')] if p == self.a else []
        self.assertEqual(len(GenTLCamera.enumerate_devices()), 2)

    def test_failed_selected_producer_reports_the_cause_without_opening_a_different_one(self):
        first, _ = GenTLCamera.enumerate_devices()
        self.transport.side_effect = OSError('vendor runtime unavailable')
        with self.assertRaisesRegex(base.CameraError, 'a.cti: vendor runtime unavailable'):
            GenTLCamera._transport.scan(first)
        self.transport.assert_called_once_with(self.a)
        self.assertFalse(GenTLCamera._transport.loaded)

    def test_close_attempts_every_producer_and_retains_only_failed_ones(self):
        producers = discovery.Producers(None)
        a, b = Mock(), Mock()
        b.close.side_effect = [RuntimeError('busy'), None]
        producers.loaded = {self.a: a, self.b: b}
        with self.assertRaisesRegex(base.CameraError, 'busy'):
            producers.close()
        a.close.assert_called_once()
        self.assertEqual(producers.loaded, {self.b: b})
        producers.close()
        self.assertFalse(producers.loaded)


class TestNativePriority(SessionTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.generic = FakeBus('B', 'C', 'A')
        self.generic_driver = type('GenericCamera', (FakeCamera,), {'bus': self.generic})
        self.cameras.drivers = {'gentl': self.generic_driver, 'fake': self.driver}
        await self.cameras.refresh()

    async def test_per_camera_priority_and_passive_refresh_even_with_reverse_driver_order(self):
        c = self.cameras
        self.assertEqual([(d.backend, d.serial) for d in c.devices],
                         [('fake', 'A'), ('fake', 'B'), ('gentl', 'C')])
        self.assertEqual([d.fallback.serial for d in c.devices if d.fallback], ['A', 'B'])
        self.assertFalse(self.bus.events or self.generic.events)
        a = await c.connect(c.devices[0], start=True)
        await c.refresh()
        self.assertEqual(self.bus.streaming, {a.manager})
        self.assertFalse(self.generic.events)
        with self.assertRaisesRegex(base.CameraError, 'selection changed'):
            await c.connect(c.devices[0].fallback)
        await c.disconnect_all()
        self.bus.scan_error = 'vendor unavailable'
        await c.refresh()
        self.assertEqual([d.backend for d in c.devices], ['gentl'] * 3)
        self.assertIn('vendor unavailable', c.scan_errors['fake'])
        b = await c.connect(c.devices[0], start=True)
        self.assertEqual(b.identity, 'gentl:serial:B')
        self.bus.scan_error = ''
        await c.refresh()
        self.assertIs(c.conflicting_session(c.devices[1]), b)
        await c.reconnect(b)
        self.assertEqual(b.identity, 'gentl:serial:B')

    async def test_clean_open_failure_retries_only_the_same_device_then_remembers_actual_backend(self):
        c = self.cameras
        attempt = self.driver.open

        def unavailable(manager, *args, **kwargs):
            attempt(manager, *args, **kwargs)
            raise base.CameraNotAvailable('open failed')

        with patch.object(self.driver, 'open', unavailable):
            a = await c.connect(c.devices[0], start=True)
        self.assertEqual(self.bus.events[-1], ('A', 'close'))
        self.assertFalse(self.bus.opened)
        self.assertEqual(a.identity, 'gentl:serial:A')
        self.assertEqual(c.preferences.last_camera.backend, 'gentl')
        self.assertEqual(self.generic.streaming, {a.manager})
        self.assertIs(c.conflicting_session(c.devices[0]), a)
        with self.assertRaisesRegex(base.CameraError, 'owned'):
            await c.connect(c.devices[0])
        await c.stop(a)
        await c.release_all()
        await c.startup(None)
        a, = c.sessions.values()
        self.assertEqual((a.identity, a.phase), ('gentl:serial:A', 'Standby'))
        self.assertFalse(self.bus.opened)

    async def test_unreleased_native_handle_blocks_fallback_and_later_opens(self):
        c = self.cameras
        self.bus.failures.add(('A', 'close'))

        def unavailable(manager, *args, **kwargs):
            FakeCamera.open(manager, *args, **kwargs)
            raise base.CameraNotAvailable('open failed')

        with patch.object(self.driver, 'open', unavailable):
            with self.assertRaises(base.CameraStopError):
                await c.connect(c.devices[0], start=True)
        a, = c.sessions.values()
        self.assertTrue(a.unverified_handle)
        self.assertEqual(self.bus.opened, {a.manager})
        with self.assertRaisesRegex(base.CameraError, 'unverified'):
            await c.connect(c.devices[-1])
        self.assertFalse(self.generic.events)

    async def test_identity_errors_and_startup_restore_do_not_cross_backends(self):
        c = self.cameras
        with patch.object(self.driver, 'open', side_effect=base.CameraIdentityError('changed')):
            with self.assertRaises(base.CameraIdentityError):
                await c.connect(c.devices[0], start=True)
        saved = StartupPreferences().opened(c.devices[0], True)
        saved.write(c.preferences_path)
        with patch.object(self.driver, 'open', side_effect=base.CameraNotAvailable('offline')):
            await c.startup(None)
        self.assertFalse(c.sessions)
        self.assertFalse(self.generic.events)
        self.assertIn('offline', c.startup_error)
        self.assertEqual(StartupPreferences.read(c.preferences_path), saved)
        await c.startup(len(c.devices))
        self.assertIn('not found', c.startup_error)
        self.assertFalse(c.sessions)

    async def test_failure_after_verified_open_does_not_initiate_a_second_open(self):
        c = self.cameras
        for method in ('get_profiler_status', 'start_streaming'):
            with self.subTest(method=method), patch.object(
                    self.driver, method, side_effect=base.CameraNotAvailable('device lost')):
                with self.assertRaisesRegex(base.CameraNotAvailable, 'device lost'):
                    await c.connect(c.devices[0], start=True)
                self.assertFalse(self.bus.opened)
                self.assertFalse(c.sessions)
                self.assertFalse(self.generic.events)

    async def test_hidden_route_is_usable_for_same_backend_automatic_recovery(self):
        c = self.cameras
        StartupPreferences().opened(c.devices[0].fallback, True).write(c.preferences_path)
        await c.startup(None)
        a = c.active
        self.assertEqual(a.identity, 'gentl:serial:A')
        before = a.manager
        before.worker_alive = False
        c.recovery.delays = (0,)
        c.recovery.check()
        await c.recovery.finish()
        self.assertIs(c.active, a)
        self.assertIsNot(a.manager, before)
        self.assertEqual(a.identity, 'gentl:serial:A')
        self.assertFalse(self.bus.events)
        self.assertEqual(self.generic.peak_handles, 1)

    async def test_ambiguous_or_incomplete_identities_are_never_authorized_as_alternatives(self):
        native, alias = device('A'), device('A', backend='gentl')
        for group in (
            [native, replace(alias, serial='UNKNOWN')],
            [native, replace(alias, model='Other')],
            [native, alias, replace(alias, index=2)],
            [native, replace(native, index=1), alias],
            [replace(native, identity_hint=True), alias],
            [replace(native, backend='usb'), alias],
            [replace(native, mac='001122334455'), replace(alias, mac='001122334466')],
        ):
            self.assertEqual(base._prefer_native(group), group)
        by_mac = base._prefer_native([replace(native, serial='', mac='00-11-22-33-44-55'),
                                      replace(alias, serial='N/A', mac='001122334455')])
        self.assertEqual(len(by_mac), 1)
        self.assertEqual(by_mac[0].fallback.stable_id, 'gentl:mac:00:11:22:33:44:55')
