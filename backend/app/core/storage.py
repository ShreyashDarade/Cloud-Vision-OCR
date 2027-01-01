"""Where documents and page images are kept."""

import io
import os
import shutil
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Protocol

from app.core.config import get_settings


class Storage(Protocol):
    def put(self, key: str, source: Path) -> None: ...
    def put_stream(self, key: str, content: BinaryIO) -> None: ...
    def put_bytes(self, key: str, content: bytes) -> None: ...
    def open(self, key: str) -> BinaryIO: ...
    def fetch(self, key: str, target: Path) -> None: ...
    def size(self, key: str) -> int: ...
    def delete_prefix(self, prefix: str) -> None: ...


class FolderStorage:
    """Files in a local folder. Keys are built by Foliotext, never by a person."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if path == self.root or not path.is_relative_to(self.root):
            raise ValueError("storage key leaves the storage folder")
        return path

    def put(self, key: str, source: Path) -> None:
        with source.open("rb") as content:
            self.put_stream(key, content)

    def put_bytes(self, key: str, content: bytes) -> None:
        self.put_stream(key, io.BytesIO(content))

    def put_stream(self, key: str, content: BinaryIO) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        # A crash must never leave half a file under its final name.
        handle, partial = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
        try:
            with os.fdopen(handle, "wb") as output:
                shutil.copyfileobj(content, output, 1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            os.replace(partial, target)
        except BaseException:
            Path(partial).unlink(missing_ok=True)
            raise

    def open(self, key: str) -> BinaryIO:
        return self._path(key).open("rb")

    def fetch(self, key: str, target: Path) -> None:
        shutil.copyfile(self._path(key), target)

    def size(self, key: str) -> int:
        return self._path(key).stat().st_size

    def delete_prefix(self, prefix: str) -> None:
        path = self._path(prefix)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def in_pieces(file: BinaryIO, size: int = 256 * 1024) -> Iterator[bytes]:
    """Going through a file directly would split it at every line break."""
    with file:
        while piece := file.read(size):
            yield piece


@lru_cache
def get_storage() -> Storage:
    return FolderStorage(get_settings().files_folder)
