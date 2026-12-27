from pathlib import Path, PureWindowsPath
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.build_windows import find_7zip, runtime_dependency, write_archive


class TestPortableFiles(unittest.TestCase):
    def test_keep_camera_analysis_and_browser_files(self):
        for name in (
            'cv2/cv2.pyd', 'cv2/config-3.py', 'pyvcam/pvc.cp312-win_amd64.pyd',
            'harvesters/core.py', 'harvesters/util/pfnc.py',
            'genicam/_genapi.pyd', 'genicam/_gentl.pyd', 'genicam/GenApi_MD_VC142_v3_5.dll',
            'genicam/licenses/GenICam_License.pdf',
            'numpy.libs/openblas.dll', 'scipy.libs/openblas.dll',
            'scipy/optimize/_highspy/_core.pyd', 'scipy/ndimage/_filters.py',
            'scipy/_lib/_testutils.py', 'numpy/testing/__init__.py',
            'PIL/_imaging.cp312-win_amd64.pyd', 'matplotlib/backends/backend_svg.py',
            'matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf',
            'nicegui/elements/interactive_image.js', 'nicegui/static/fonts/icon.woff2',
            'nicegui/static/vue.esm-browser.prod.js', 'nicegui/templates/index.html',
            'cv2/LICENSE-3RD-PARTY.txt', 'scipy/integrate/LICENSE_DOP',
            'numpy-2.4.6.dist-info/licenses/numpy/_core/LICENSE.txt',
        ):
            with self.subTest(name=name):
                self.assertTrue(runtime_dependency(PureWindowsPath(name)))

    def test_omit_unused_components_only_in_the_relevant_packages(self):
        for name in (
            'cv2/opencv_videoio_ffmpeg4130_64.dll', 'cv2/data/haarcascade_frontalface.xml',
            'nicegui/static/quasar.js.map', 'nicegui/elements/plotly/dist/index.js',
            'scipy/special/tests/data/boost.npz', 'numpy/_core/tests/test_numeric.py',
            'scipy/stats/_sobol_direction_numbers.npz', 'PIL/_avif.cp312-win_amd64.pyd',
            '_virtualenv.pth', 'module/__pycache__/lib.pyc',
        ):
            with self.subTest(name=name):
                self.assertFalse(runtime_dependency(PureWindowsPath(name)))
        self.assertTrue(runtime_dependency(PureWindowsPath('other/stats/model.npz')))
        self.assertTrue(runtime_dependency(PureWindowsPath('other/data/haarcascade_model.xml')))


class TestPortableArchives(unittest.TestCase):
    def test_find_standard_installation_without_path_entry(self):
        with tempfile.TemporaryDirectory() as temp, patch('shutil.which', return_value=None), \
                patch.dict('os.environ', {'ProgramFiles': temp}):
            self.assertIsNone(find_7zip())
            installed = Path(temp) / '7-Zip/7z.exe'
            installed.parent.mkdir()
            installed.touch()
            self.assertEqual(find_7zip(), installed)

    def test_7z_extracts_to_one_relative_folder(self):
        seven_zip = find_7zip()
        if seven_zip is None:
            self.skipTest('7-Zip is only required to build portable archives')
        with tempfile.TemporaryDirectory(prefix='Portable build ') as temp:
            root = Path(temp)
            folder = root / 'VibeBeamProfiler'
            expected = {
                'VibeBeamProfiler/VibeBeamProfiler.exe': b'MZ\xe8\x00\x00\x00\x00',
                'VibeBeamProfiler/app/Lib/site-packages/example/module.pyd': bytes(range(256)),
                'VibeBeamProfiler/README.md': '便携包'.encode(),
                'VibeBeamProfiler/README_en.md': b'Portable build',
            }
            for name, data in expected.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (root / 'private.log').touch()
            (folder / 'app/secret.pyc').touch()
            (folder / 'app/__pycache__').mkdir()
            (folder / 'app/__pycache__/extra').touch()
            archive = root / 'app.7z'
            write_archive(folder, archive, seven_zip)
            self.assertTrue(archive.read_bytes().startswith(b'7z\xbc\xaf\x27\x1c'))
            extracted = root / 'extracted'
            subprocess.run([seven_zip, 'x', f'-o{extracted}', archive], check=True,
                           stdout=subprocess.DEVNULL)
            actual = {p.relative_to(extracted).as_posix(): p.read_bytes()
                      for p in extracted.rglob('*') if p.is_file()}
            self.assertEqual(actual, expected)

    def test_refuse_to_merge_old_archive_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'app.7z'
            archive.write_bytes(b'previous build')
            with self.assertRaises(FileExistsError):
                write_archive(Path(temp) / 'VibeBeamProfiler', archive, Path('7z.exe'))
            self.assertEqual(archive.read_bytes(), b'previous build')
