"""Build the portable Windows x64 .7z with 7-Zip and uv-managed CPython 3.12."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path, PurePath
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE = Path(sys.base_prefix)
NAME = 'VibeBeamProfiler'


def runtime_dependency(path: PurePath) -> bool:
    """Filter paths relative to the locked environment's site-packages."""
    package, *parts = path.parts
    if '__pycache__' in parts or path.suffix in {'.pyc', '.whl'}:
        return False
    if package.endswith('.dist-info') or path.name.upper().startswith(('LICENSE', 'NOTICE', 'COPYING')):
        return True
    if package in {'_virtualenv.pth', '_virtualenv.py'}:
        return False
    if path.suffix in {'.pyi', '.pyx', '.pxd', '.pxi', '.c', '.cpp', '.h', '.hpp', '.lib', '.a'}:
        return False
    if package in {'numpy', 'scipy', 'matplotlib', 'mpl_toolkits'} and 'tests' in parts:
        return False
    # Markdown, reStructuredText and PDF/PostScript output are unused. Plots are SVG.
    if package in {'docutils', 'pygments', 'lxml', 'lxml_html_clean', 'fontTools'}:
        return False
    if package == 'nicegui':
        if path.suffix == '.map':
            return False
        if len(parts) > 1 and parts[0] == 'elements' and parts[1] in {
            'aggrid', 'codemirror', 'echart', 'joystick', 'json_editor', 'leaflet',
            'mermaid', 'plotly', 'scene', 'xterm',
        }:
            return False
    # Vendor SDKs deliver camera frames. OpenCV resizes and encodes still images.
    if package == 'cv2':
        return not (path.match('cv2/opencv_videoio_ffmpeg*.dll')
                    or path.match('cv2/data/haarcascade_*.xml'))
    if package == 'PIL' and path.name.partition('.')[0] in {
        '_avif', '_webp', '_imagingtk', '_imagingft',
    }:
        return False
    # Keep optimize, ndimage and their transitive dependencies, including both BLAS DLLs.
    if package == 'scipy' and parts and parts[0] in {
        'cluster', 'datasets', 'differentiate', 'fftpack', 'integrate', 'interpolate',
        'io', 'odr', 'signal', 'stats',
    }:
        return False
    return True


def write_launcher(folder: Path) -> Path:
    """Use the relocatable console launcher already shipped with Python's pip."""
    distlib = BASE / 'Lib/site-packages/pip/_vendor/distlib'
    if not all((distlib / name).is_file() for name in ('t64.exe', 'LICENSE.txt')):
        raise RuntimeError('Use uv-managed CPython 3.12 with its bundled pip launcher and license')
    stub = (distlib / 't64.exe').read_bytes()
    if '<launcher_dir>'.encode('utf-16-le') not in stub:
        raise RuntimeError('This Python installation lacks the relocatable x64 launcher')
    shutil.copyfile(distlib / 'LICENSE.txt', folder / 'app/distlib-LICENSE.txt')
    script = """\
from pathlib import Path
import sys
from live_profiler_web import main

if __name__ == '__main__':
    main(runtime_dir=Path(sys.executable).parent.parent / 'runtime')
"""
    # The launcher expects a self-contained ZIP with offsets relative to its own start.
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w') as archive:
        archive.writestr('__main__.py', script)
    executable = folder / f'{NAME}.exe'
    executable.write_bytes(stub + b'#!<launcher_dir>\\app\\python.exe -B\n' + payload.getvalue())
    return executable


def stage(work: Path, folder: Path) -> Path:
    """Build from a new locked environment. Never copy a developer's virtualenv."""
    env = work / 'dependencies'
    settings = {**os.environ, 'UV_PROJECT_ENVIRONMENT': str(env)}
    settings.pop('VIRTUAL_ENV', None)
    subprocess.run(
        ['uv', 'sync', '--locked', '--extra', 'gentl', '--no-default-groups', '--no-install-project',
         '--python', str(BASE / 'python.exe'), '--link-mode', 'copy'],
        cwd=ROOT, check=True, env=settings)
    app = folder / 'app'
    app.mkdir(parents=True)
    for name in ('python.exe', 'python312.dll', 'python3.dll', 'vcruntime140.dll',
                 'vcruntime140_1.dll', 'LICENSE.txt'):
        shutil.copyfile(BASE / name, app / name)
    for name in ('Lib', 'DLLs'):
        shutil.copytree(BASE / name, app / name, ignore=shutil.ignore_patterns(
            'site-packages', 'ensurepip', '__pycache__', '*.pyc', 'idlelib', 'tkinter',
            'turtledemo', '_tkinter.pyd', 'tcl86t.dll', 'tk86t.dll', '_test*.pyd', '_ctypes_test.pyd'))
    source_site = env / 'Lib/site-packages'
    site = app / 'Lib/site-packages'
    for source in source_site.rglob('*'):
        relative = source.relative_to(source_site)
        if source.is_file() and runtime_dependency(relative):
            target = site / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    # Isolate imports from the current directory, user site, registry and PYTHONPATH.
    (app / 'python312._pth').write_text('.\nLib\nDLLs\nLib\\site-packages\n', encoding='ascii')
    for name in ('LICENSE', 'README.md', 'README_en.md'):
        shutil.copyfile(ROOT / name, folder / name)
    for name in ('live_profiler_web.py', 'pyproject.toml'):
        shutil.copyfile(ROOT / name, app / name)
    (app / 'beam_profiler').mkdir()
    for source in (ROOT / 'beam_profiler').iterdir():
        if source.suffix not in {'.py', '.js'}:
            continue
        shutil.copyfile(source, app / 'beam_profiler' / source.name)
    return write_launcher(folder)


def find_7zip() -> Path | None:
    executable = shutil.which('7z.exe')
    if executable:
        return Path(executable).resolve()
    installed = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / '7-Zip/7z.exe'
    return installed if installed.is_file() else None


def write_archive(folder: Path, output: Path, seven_zip: Path) -> None:
    # Never let "7z a" update an existing archive and retain obsolete files.
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(
        [seven_zip, 'a', '-t7z', '-mx=9', '-ms=on', '-mqs=on', '-mmt=2', '-bd',
         '-xr!__pycache__', '-xr!*.pyc', str(output.resolve()), folder.name],
        cwd=folder.parent, check=True)


def build() -> Path:
    if (sysconfig.get_platform() != 'win-amd64' or sys.version_info[:2] != (3, 12)
            or sys.implementation.name != 'cpython'):
        raise SystemExit('Build with uv-managed CPython 3.12 on Windows x64.')
    seven_zip = find_7zip()
    if seven_zip is None:
        raise SystemExit('Install 7-Zip in Program Files or add 7z.exe to PATH to build the archive.')
    with (ROOT / 'pyproject.toml').open('rb') as file:
        version = tomllib.load(file)['project']['version']
    output = ROOT / 'dist' / f'{NAME}-{version}-windows-x64.7z'
    output.parent.mkdir(exist_ok=True)
    (ROOT / 'runtime').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='Windows build ', dir=ROOT / 'runtime') as temp:
        work = Path(temp)
        staged = work / NAME
        launcher = stage(work, staged)
        archive = work / output.name
        print(f'Compressing {output.name} ...', flush=True)
        write_archive(staged, archive, seven_zip)

        # Extract to a different path to test both archive integrity and relocation.
        verified = work / 'extracted'
        subprocess.run([seven_zip, 'x', '-bd', f'-o{verified}', archive], check=True)
        folder = verified / NAME
        report = subprocess.check_output(
            [folder / launcher.name, '--version'], cwd=verified, text=True, timeout=30)
        if report.strip() != f'{NAME} {version}':
            raise RuntimeError(f'Unexpected launcher version: {report!r}')
        # Exercise lazy imports in the extracted runtime, without a camera or server.
        check = """
import pyvcam
from harvesters.core import RemoteDevice
from beam_profiler._camera_base import FrameSnapshot
from beam_profiler.analysis_service import DEMO_THRESHOLD, make_demo_frame, analyze_snapshot, AnalysisSettings
from beam_profiler.camera_gentl import GenTLCamera
from beam_profiler.image_rendering import encode_display_image
from beam_profiler.plots import render_plots
from beam_profiler.presentation import Units
from beam_profiler.profiler_view import MainView
from beam_profiler.web_ui import ProfilerSite

GenTLCamera.init_sdk()
GenTLCamera.finalize_sdk()

frame = make_demo_frame()
result = analyze_snapshot(FrameSnapshot(frame, {}, 0, 1, 0.0),
                          AnalysisSettings(gaussian=True, threshold=DEMO_THRESHOLD))
assert result.integration.accepted and result.gauss_r2 > 0
encode_display_image(frame, 640, 512, 'inferno')
render_plots(result, Units())
"""
        subprocess.run(
            [folder / 'app/python.exe', '-B', '-c', check],
            cwd=verified, check=True, timeout=90,
            env={k: v for k, v in os.environ.items()
                 if k not in {'MVCAM_COMMON_RUNENV', 'GENICAM_GENTL64_PATH', 'VIBEBEAM_GENTL_CTI'}})
        archive.replace(output)
        print(f'{output} ({output.stat().st_size / 2**20:.2f} MiB)')
    return output


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
