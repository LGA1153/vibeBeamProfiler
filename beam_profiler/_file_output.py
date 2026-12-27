"""Replace a local file only after its writer and any validation succeed."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import time


@contextmanager
def staged_output(path: Path, *, suffix: str = '.tmp',
                  retry_delays: tuple[float, ...] = ()) -> Iterator[Path]:
    # Close the handle before another writer (including the Windows SDK) opens it.
    with NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        for delay in retry_delays:
            try:
                temp.replace(path)
                return
            except PermissionError:
                time.sleep(delay)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
