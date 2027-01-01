"""Small secret files that only this account on this computer can read.

On Windows their content is also locked to the Windows account with DPAPI.
"""

import os
import sys
from pathlib import Path


class WrongAccount(Exception):
    """The file was locked by another account."""


def write_protected(path: Path, content: bytes) -> None:
    """Never overwrites: a lost key cannot be made again."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as file:
        file.write(_protect(content))
        file.flush()
        os.fsync(file.fileno())


def read_protected(path: Path) -> bytes:
    return _unprotect(path.read_bytes())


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
            raise WrongAccount("Windows could not unlock this file for this account")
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
