"""Where the vault's private keys live: a folder only the provider caller can read.

On Windows each file is also locked to the Windows account with DPAPI. In containers the
folder is a volume mounted into the caller alone, so the API cannot read it at all.
"""

import os
import sys
import uuid
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from foliotext.core.config import get_settings


class VaultKeyMissing(Exception):
    """The private key is not on this machine. Credentials sealed with it cannot be opened."""


class FolderKeyStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, key_id: uuid.UUID) -> Path:
        return self.folder / f"{key_id}.key"

    def save(self, key_id: uuid.UUID, key: X25519PrivateKey) -> None:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        content = _protect(key.private_bytes_raw())
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(self._path(key_id), flags, 0o600), "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

    def load(self, key_id: uuid.UUID) -> X25519PrivateKey:
        try:
            content = self._path(key_id).read_bytes()
        except FileNotFoundError:
            raise VaultKeyMissing(str(key_id)) from None
        return X25519PrivateKey.from_private_bytes(_unprotect(content))

    def delete(self, key_id: uuid.UUID) -> None:
        self._path(key_id).unlink(missing_ok=True)


def get_key_store() -> FolderKeyStore:
    return FolderKeyStore(get_settings().vault_folder)


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = (("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char)))

    _NO_PROMPT = 0x1

    def _dpapi(function: str, content: bytes) -> bytes:
        given = _Blob(len(content), ctypes.create_string_buffer(content, len(content)))
        answer = _Blob()
        call = getattr(ctypes.windll.crypt32, function)
        if not call(ctypes.byref(given), None, None, None, None, _NO_PROMPT, ctypes.byref(answer)):
            raise VaultKeyMissing("Windows could not unlock the vault key for this account")
        try:
            return ctypes.string_at(answer.data, answer.size)
        finally:
            ctypes.windll.kernel32.LocalFree(answer.data)

    def _protect(content: bytes) -> bytes:
        return _dpapi("CryptProtectData", content)

    def _unprotect(content: bytes) -> bytes:
        return _dpapi("CryptUnprotectData", content)

else:

    def _protect(content: bytes) -> bytes:
        return content

    def _unprotect(content: bytes) -> bytes:
        return content
