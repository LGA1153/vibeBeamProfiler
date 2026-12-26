"""Build the portable Windows x64 ZIP with uv and its managed CPython 3.12."""

from __future__ import annotations

import io
import os
from pathlib import Path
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
        ['uv', 'sync', '--locked', '--no-default-groups', '--no-install-project',
         '--python', str(BASE / 'python.exe'), '--link-mode', 'copy'],
        cwd=ROOT, check=True, env=settings)
    app = folder / 'app'
    app.mkdir(parents=True)
    for name in ('python.exe', 'python312.dll', 'python3.dll', 'vcruntime140.dll',
                 'vcruntime140_1.dll', 'LICENSE.txt'):
        shutil.copyfile(BASE / name, app / name)
    for name in ('Lib', 'DLLs', 'tcl'):
        shutil.copytree(BASE / name, app / name, ignore=shutil.ignore_patterns(
            'site-packages', 'ensurepip', '__pycache__', '*.pyc'))
    site = app / 'Lib/site-packages'
    (env / 'Lib/site-packages').rename(site)
    for marker in (site / '_virtualenv.pth', site / '_virtualenv.py', *site.glob('*.whl')):
        marker.unlink(missing_ok=True)
    # Isolate imports from the current directory, user site, registry and PYTHONPATH.
    (app / 'python312._pth').write_text('.\nLib\nDLLs\nLib\\site-packages\n', encoding='ascii')
    for name in ('LICENSE', 'README.md', 'README_zh.md'):
        shutil.copyfile(ROOT / name, folder / name)
    for name in ('live_profiler_web.py', 'pyproject.toml'):
        shutil.copyfile(ROOT / name, app / name)
    (app / 'beam_profiler').mkdir()
    for source in (ROOT / 'beam_profiler').glob('*.py'):
        shutil.copyfile(source, app / 'beam_profiler' / source.name)
    return write_launcher(folder)


def build() -> Path:
    if (sysconfig.get_platform() != 'win-amd64' or sys.version_info[:2] != (3, 12)
            or sys.implementation.name != 'cpython'):
        raise SystemExit('Build with uv-managed CPython 3.12 on Windows x64.')
    with (ROOT / 'pyproject.toml').open('rb') as file:
        version = tomllib.load(file)['project']['version']
    output = ROOT / 'dist' / f'{NAME}-{version}-windows-x64.zip'
    output.parent.mkdir(exist_ok=True)
    (ROOT / 'runtime').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='Windows build ', dir=ROOT / 'runtime') as temp:
        work = Path(temp)
        folder = work / NAME
        executable = stage(work, folder)
        report = subprocess.check_output([executable, '--version'], cwd=work, text=True, timeout=30)
        if report.strip() != f'{NAME} {version}':
            raise RuntimeError(f'Unexpected launcher version: {report!r}')
        subprocess.run(
            [folder / 'app/python.exe', '-B', '-c',
             'import cv2, numpy, scipy, matplotlib, nicegui, pyvcam; '
             'from beam_profiler.web_ui import ProfilerSite'],
            cwd=work, check=True, timeout=90,
            env={k: v for k, v in os.environ.items() if k != 'MVCAM_COMMON_RUNENV'})
        print(f'Compressing {output.name} ...', flush=True)
        package = work / output.name
        with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for path in sorted(folder.rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                    archive.write(path, path.relative_to(work))
        package.replace(output)
    return output


if __name__ == '__main__':
    print(build())
