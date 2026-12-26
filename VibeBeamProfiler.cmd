@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" live_profiler_web.py %*
) else (
    where.exe uv.exe >nul 2>nul
    if errorlevel 1 (
        echo No project environment found. Install uv or use the portable .7z archive.
        if "%~1"=="" pause
        popd
        exit /b 1
    )
    uv.exe run --locked live_profiler_web.py %*
)
set "code=%errorlevel%"
if not "%code%"=="0" if "%~1"=="" pause
popd
exit /b %code%
