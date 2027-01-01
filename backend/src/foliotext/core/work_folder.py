"""Short-lived folders for document files, which must never be left behind."""

import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from foliotext.core.config import get_settings
from foliotext.core.logging import get_logger

log = get_logger("work_folder")
PREFIX = "work-"


def _root() -> Path:
    root = get_settings().data_folder / "work"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


@contextmanager
def work_folder() -> Iterator[Path]:
    folder = Path(tempfile.mkdtemp(prefix=PREFIX, dir=_root()))
    try:
        yield folder
    finally:
        _remove(folder)


def _remove(folder: Path) -> None:
    """Windows can hold a file for a moment after the process using it has ended."""
    for attempt in range(40):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return
        time.sleep(0.05 * (attempt + 1))
    log.error("work_folder_not_removed")


def remove_abandoned_folders(older_than_hours: float) -> None:
    """Left behind only when a worker was stopped by force."""
    limit = time.time() - older_than_hours * 3600
    for folder in _root().glob(f"{PREFIX}*"):
        if folder.stat().st_mtime < limit:
            _remove(folder)
