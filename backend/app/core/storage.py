"""Where documents and page images are kept."""

import hashlib
import html
import io
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import quote

import httpx

from app.core.amazon import sign_for_amazon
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


class BucketStorage:
    """A bucket at Amazon S3, or at anything that speaks the same language: MinIO, R2 and others.

    Needed only when several servers share the work, because each must see the same files.
    """

    def __init__(self, address: str, secret: dict[str, str]) -> None:
        self.address, self.secret = address.rstrip("/"), secret
        self.client = httpx.Client(timeout=300, trust_env=False)

    def _ask(
        self, method: str, key: str = "", content: bytes = b"", query: str = ""
    ) -> httpx.Response:
        if ".." in key.split("/"):
            raise ValueError("storage key leaves the storage folder")
        url = f"{self.address}/{quote(key, safe='/')}" + (f"?{query}" if query else "")
        headers = {"x-amz-content-sha256": hashlib.sha256(content).hexdigest()}
        headers |= sign_for_amazon(method, url, content, headers, self.secret, "s3")
        answer = self.client.request(method, url, headers=headers, content=content or None)
        if answer.status_code == 404:
            raise FileNotFoundError(key)
        answer.raise_for_status()
        return answer

    def put(self, key: str, source: Path) -> None:
        self.put_bytes(key, source.read_bytes())

    def put_stream(self, key: str, content: BinaryIO) -> None:
        self.put_bytes(key, content.read())

    def put_bytes(self, key: str, content: bytes) -> None:
        self._ask("PUT", key, content)

    def open(self, key: str) -> BinaryIO:
        return io.BytesIO(self._ask("GET", key).content)

    def fetch(self, key: str, target: Path) -> None:
        target.write_bytes(self._ask("GET", key).content)

    def size(self, key: str) -> int:
        return int(self._ask("HEAD", key).headers["content-length"])

    def delete_prefix(self, prefix: str) -> None:
        # The folder itself, never another one whose name only starts the same.
        for start in (prefix, f"{prefix.rstrip('/')}/"):
            while keys := self._keys(start, exact=not start.endswith("/")):
                for key in keys:
                    self._ask("DELETE", key)

    def _keys(self, prefix: str, *, exact: bool) -> list[str]:
        query = f"list-type=2&max-keys=1000&prefix={quote(prefix, safe='')}"
        found = re.findall(r"<Key>([^<]*)</Key>", self._ask("GET", query=query).text)
        keys = [html.unescape(key) for key in found]
        return [key for key in keys if key == prefix] if exact else keys


def in_pieces(file: BinaryIO, size: int = 256 * 1024) -> Iterator[bytes]:
    """Going through a file directly would split it at every line break."""
    with file:
        while piece := file.read(size):
            yield piece


@lru_cache
def get_storage() -> Storage:
    settings = get_settings()
    if settings.bucket_address is None:
        return FolderStorage(settings.files_folder)
    assert settings.bucket_access_key_id and settings.bucket_secret_access_key  # noqa: S101
    secret = {
        "region": settings.bucket_region,
        "access_key_id": settings.bucket_access_key_id,
        "secret_access_key": settings.bucket_secret_access_key.get_secret_value(),
    }
    return BucketStorage(settings.bucket_address, secret)
