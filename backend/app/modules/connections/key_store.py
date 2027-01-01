"""Where the vault's private keys live: a folder only the provider caller can read.

On Windows each file is also locked to the Windows account with DPAPI. In containers the
folder is a volume mounted into the caller alone, so the API cannot read it at all.
"""

import uuid
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from app.core.config import get_settings
from app.core.protected_file import WrongAccount, read_protected, write_protected


class VaultKeyMissing(Exception):
    """The private key is not on this machine. Credentials sealed with it cannot be opened."""


class FolderKeyStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, key_id: uuid.UUID) -> Path:
        return self.folder / f"{key_id}.key"

    def save(self, key_id: uuid.UUID, key: X25519PrivateKey) -> None:
        write_protected(self._path(key_id), key.private_bytes_raw())

    def load(self, key_id: uuid.UUID) -> X25519PrivateKey:
        try:
            content = read_protected(self._path(key_id))
        except (FileNotFoundError, WrongAccount):
            raise VaultKeyMissing(str(key_id)) from None
        return X25519PrivateKey.from_private_bytes(content)

    def delete(self, key_id: uuid.UUID) -> None:
        self._path(key_id).unlink(missing_ok=True)


def get_key_store() -> FolderKeyStore:
    return FolderKeyStore(get_settings().vault_folder)
