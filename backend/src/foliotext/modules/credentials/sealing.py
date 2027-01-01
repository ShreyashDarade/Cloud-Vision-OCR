"""Sealing credentials.

Anyone holding the public key can seal. Only the holder of the private key can open.

1. Each credential gets its own random key and is encrypted with AES-256-GCM.
2. That key is sealed to the vault's X25519 public key with a one-time key pair.
3. Both steps are bound to a Binding. A sealed value copied to another account, or
   whose provider address was edited in the database, does not open.
"""

import json
import os
import uuid
from dataclasses import asdict, dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

NONCE = 12
PUBLIC_KEY = 32


class CannotOpen(Exception):
    """The value was changed, moved, or sealed for another key."""


@dataclass(frozen=True)
class Binding:
    account: str
    connection: str
    provider: str
    address: str
    sign_in_method: str

    def encode(self, step: str) -> bytes:
        facts = {"version": 1, "step": step, **asdict(self)}
        return json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class Sealed:
    secret: bytes
    data_key: bytes


def seal(public_key: bytes, secret: dict[str, str], binding: Binding) -> Sealed:
    data_key = AESGCM.generate_key(256)
    nonce = os.urandom(NONCE)
    text = json.dumps(secret).encode()
    sealed_secret = nonce + AESGCM(data_key).encrypt(nonce, text, binding.encode("secret"))
    return Sealed(sealed_secret, _seal_data_key(public_key, data_key, binding))


def open_sealed(private_key: X25519PrivateKey, sealed: Sealed, binding: Binding) -> dict[str, str]:
    data_key = _open_data_key(private_key, sealed.data_key, binding)
    nonce, text = sealed.secret[:NONCE], sealed.secret[NONCE:]
    try:
        opened = AESGCM(data_key).decrypt(nonce, text, binding.encode("secret"))
    except InvalidTag:
        raise CannotOpen from None
    return dict(json.loads(opened))


def rewrap(
    old: X25519PrivateKey, new_public_key: bytes, sealed_data_key: bytes, binding: Binding
) -> bytes:
    """Move to a new vault key without ever opening the credential itself."""
    return _seal_data_key(new_public_key, _open_data_key(old, sealed_data_key, binding), binding)


def _wrapping_key(shared: bytes, one_time_public: bytes, vault_public: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=one_time_public + vault_public,
        info=b"foliotext vault data key v1",
    ).derive(shared)


def _seal_data_key(public_key: bytes, data_key: bytes, binding: Binding) -> bytes:
    one_time = X25519PrivateKey.generate()
    one_time_public = one_time.public_key().public_bytes_raw()
    shared = one_time.exchange(X25519PublicKey.from_public_bytes(public_key))
    nonce = os.urandom(NONCE)
    wrapped = AESGCM(_wrapping_key(shared, one_time_public, public_key)).encrypt(
        nonce, data_key, binding.encode("data key")
    )
    return one_time_public + nonce + wrapped


def _open_data_key(private_key: X25519PrivateKey, sealed: bytes, binding: Binding) -> bytes:
    one_time_public, rest = sealed[:PUBLIC_KEY], sealed[PUBLIC_KEY:]
    nonce, wrapped = rest[:NONCE], rest[NONCE:]
    try:
        shared = private_key.exchange(X25519PublicKey.from_public_bytes(one_time_public))
        vault_public = private_key.public_key().public_bytes_raw()
        return AESGCM(_wrapping_key(shared, one_time_public, vault_public)).decrypt(
            nonce, wrapped, binding.encode("data key")
        )
    except (InvalidTag, ValueError):
        raise CannotOpen from None


def binding_for(
    user_id: uuid.UUID, connection_id: uuid.UUID, provider: str, address: str, sign_in_method: str
) -> Binding:
    return Binding(str(user_id), str(connection_id), provider, address, sign_in_method)
