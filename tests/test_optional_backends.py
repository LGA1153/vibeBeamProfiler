"""Missing vendor DLLs must not prevent the browser or Demo from starting."""

import builtins
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from beam_profiler import _camera_base


class TestOptionalBackends(unittest.TestCase):
    def test_installed_bindings_with_missing_runtime(self):
        original_import = builtins.__import__

        def missing_sdk(name, *args, **kwargs):
            if name in ('MvCameraControl_class', 'pyvcam'):
                raise FileNotFoundError('missing runtime DLL')
            return original_import(name, *args, **kwargs)

        for backend in ('hikvision', 'photometrics'):
            with self.subTest(backend=backend), patch.dict(_camera_base._BACKEND_REGISTRY), \
                    patch.object(sys, 'path', sys.path.copy()):
                source = Path(_camera_base.__file__).with_name(f'camera_{backend}.py')
                spec = importlib.util.spec_from_file_location('beam_profiler.test_backend', source)
                module = importlib.util.module_from_spec(spec)
                with self.assertLogs(spec.name, level='WARNING') as logs, \
                        patch('builtins.__import__', missing_sdk):
                    spec.loader.exec_module(module)
                self.assertIn('missing runtime DLL', logs.output[0])
                self.assertFalse(_camera_base.get_camera_class(backend).is_sdk_available())
