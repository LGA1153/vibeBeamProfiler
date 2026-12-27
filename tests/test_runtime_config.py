from dataclasses import replace

from beam_profiler._camera_base import CameraError
from beam_profiler.application_state import Reference
from tests.test_camera_commands import SessionTest


class TestRuntimeCameraConfig(SessionTest):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = await self.cameras.connect(self.a)
        self.camera = self.session.manager

    async def test_success_and_partial_failure_use_actual_readback(self):
        await self.cameras.start(self.session)
        await self.capture(self.session)
        for accepted, offset in ((False, 8), (True, 16)):
            self.session.image.reference = Reference(18, 12)

            def write(value_us):
                self.assertFalse(self.camera.is_streaming)
                self.camera.roi = (offset, 4, 32, 24)
                self.camera.exposure = offset * 100
                return accepted

            self.camera.set_exposure = write
            if accepted:
                await self.controls.set_exposure(self.session, 6000)
            else:
                with self.assertRaisesRegex(CameraError, 'rejected'):
                    await self.controls.set_exposure(self.session, 6000)
            self.assertEqual(self.session.config.roi, (offset, 4, 32, 24))
            self.assertEqual(self.session.config.status.exposure_us, offset * 100)
            self.assertIsNone(self.session.image.reference)
            self.assertIn('exposure change', self.session.image.stale_reasons)
            self.assertTrue(self.camera.is_streaming)

    async def test_parameter_change_cannot_reactivate_after_stop(self):
        await self.cameras.start(self.session)
        await self.cameras.stop(self.session)
        await self.controls.set_exposure(self.session, 6000)
        self.assertFalse(self.camera.is_streaming)
        self.assertEqual(self.bus.events.count(('A', 'start')), 1)

    async def test_same_roi_cannot_reuse_background_or_reference_after_sensor_remapping(self):
        await self.cameras.start(self.session)
        original = self.camera.get_status
        current = {}
        self.camera.get_status = lambda: replace(original(), **current)
        for key, value, success in (('reverse', (True, False), True),
                                    ('reverse', (True, True), False),
                                    ('binning', (2, 1), True),
                                    ('decimation', (1, 2), False)):
            with self.subTest(key=key, value=value):
                await self.capture(self.session, 7)
                self.session.image.reference = Reference(12, 7)

                def write(value_us):
                    current[key] = value
                    return success

                self.camera.set_exposure = write
                if success:
                    await self.controls.set_exposure(self.session, 6000)
                else:
                    with self.assertRaisesRegex(CameraError, 'rejected'):
                        await self.controls.set_exposure(self.session, 6000)
                self.assertEqual(self.session.config.roi, (0, 0, 64, 48))
                self.assertTrue(self.camera.is_streaming)
                self.assertIsNone(self.session.image.background)
                self.assertIsNone(self.session.image.reference)
                self.assertFalse(self.session.image.stale_reasons)
                self.camera.publish(18)
                self.assertTrue(self.stream.analysis.process_next())
                self.assertEqual(self.stream.latest_analysis().result.peak_fluence, 18)

    async def test_unchanged_orientation_preserves_compatible_data_on_exposure_change(self):
        await self.cameras.start(self.session)
        await self.capture(self.session, 7)
        self.session.image.reference = Reference(12, 7)
        await self.controls.set_exposure(self.session, 6000)
        self.assertEqual(self.session.dark_frame.mean(), 7)
        self.assertEqual(self.session.image.reference, Reference(12, 7))
        self.assertIn('exposure change', self.session.image.stale_reasons)
