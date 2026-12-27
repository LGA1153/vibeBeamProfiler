"""Keep the profiler's server, camera SDKs and settings under one owner."""

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path


_MUTEX_NAME = r'Global\VibeBeamProfiler'
_BUSY = ('VibeBeamProfiler is already running. Use the Web UI address in the original '
         'terminal or press O on its dashboard. Quit that instance before starting another.')


class InstanceError(RuntimeError):
    """The launcher could not obtain exclusive use of the profiler."""


def _claim_windows(stack: ExitStack) -> None:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL

    # The named object's lifetime is the guard. No thread owns the mutex.
    # Windows also closes the handle if the process terminates unexpectedly.
    ctypes.set_last_error(0)
    handle = create(None, False, _MUTEX_NAME)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    stack.callback(close, handle)
    if error == 183:  # ERROR_ALREADY_EXISTS
        raise InstanceError(_BUSY)


def _claim_directory(stack: ExitStack, runtime: Path) -> None:
    """For non-Windows source runs, protect the shared runtime directory."""
    import fcntl

    runtime.mkdir(parents=True, exist_ok=True)
    fd = os.open(runtime, os.O_RDONLY)
    stack.callback(os.close, fd)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise InstanceError(_BUSY) from exc


@contextmanager
def single_instance(runtime: Path):
    with ExitStack() as stack:
        try:
            if os.name == 'nt':
                _claim_windows(stack)
            else:
                _claim_directory(stack, runtime)
        except OSError as exc:
            raise InstanceError(f'Cannot obtain the VibeBeamProfiler instance lock. {exc}') from exc
        yield
