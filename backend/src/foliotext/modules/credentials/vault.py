"""The vault: seals credentials for the API and opens them for the provider caller only."""

import uuid

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from foliotext.core.database import new_id, now, transaction
from foliotext.core.exceptions import AppError
from foliotext.modules.credentials.key_store import get_key_store
from foliotext.modules.credentials.models import Connection, ConnectionEvent, VaultKey
from foliotext.modules.credentials.sealing import (
    Binding,
    Sealed,
    binding_for,
    open_sealed,
    rewrap,
    seal,
)


class VaultNotReady(AppError):
    status = 503

    def __init__(self) -> None:
        super().__init__("vault_not_ready", "This instance cannot store credentials yet.")


def _binding(connection: Connection) -> Binding:
    return binding_for(
        connection.user_id,
        connection.id,
        connection.provider,
        connection.address,
        connection.sign_in_method,
    )


def active_key(session: Session) -> VaultKey | None:
    return session.scalars(select(VaultKey).where(VaultKey.retired_at.is_(None))).first()


def seal_into(session: Session, connection: Connection, secret: dict[str, str]) -> None:
    """Fill in the sealed columns. Nothing here can read the secret back."""
    key = active_key(session)
    if key is None:
        raise VaultNotReady()
    sealed = seal(key.public_key, secret, _binding(connection))
    connection.sealed_secret = sealed.secret
    connection.sealed_data_key = sealed.data_key
    connection.vault_key_id = key.id


def open_connection(
    session: Session, connection: Connection, *, job_id: uuid.UUID | None
) -> dict[str, str]:
    """For the provider caller. Every opening is recorded, including refused ones."""
    private_key = get_key_store().load(connection.vault_key_id)
    sealed = Sealed(connection.sealed_secret, connection.sealed_data_key)
    action = "refused"
    try:
        secret = open_sealed(private_key, sealed, _binding(connection))
        action = "opened"
        return secret
    finally:
        with transaction() as log_session:
            log_session.add(
                ConnectionEvent(
                    user_id=connection.user_id,
                    connection_id=connection.id,
                    action=action,
                    job_id=job_id,
                )
            )


def create_key() -> uuid.UUID:
    """Make a new vault key and retire the one before it."""
    private_key = X25519PrivateKey.generate()
    key_id = new_id()
    get_key_store().save(key_id, private_key)
    with transaction() as session:
        previous = active_key(session)
        if previous is not None:
            previous.retired_at = now()
            session.flush()
        session.add(VaultKey(id=key_id, public_key=private_key.public_key().public_bytes_raw()))
    return key_id


def move_to_active_key() -> int:
    """Re-seal credentials that still use a retired key, then destroy that key."""
    store = get_key_store()
    moved = 0
    with transaction() as session:
        active = active_key(session)
        if active is None:
            raise VaultNotReady()
        waiting = session.scalars(
            select(Connection).where(Connection.vault_key_id != active.id).with_for_update()
        )
        for connection in waiting:
            connection.sealed_data_key = rewrap(
                store.load(connection.vault_key_id),
                active.public_key,
                connection.sealed_data_key,
                _binding(connection),
            )
            connection.vault_key_id = active.id
            session.add(
                ConnectionEvent(
                    user_id=connection.user_id, connection_id=connection.id, action="rewrapped"
                )
            )
            moved += 1
        retired = list(session.scalars(select(VaultKey.id).where(VaultKey.retired_at.is_not(None))))
    for key_id in retired:
        with transaction() as session:
            in_use = session.scalar(select(func.count()).where(Connection.vault_key_id == key_id))
        if not in_use:
            store.delete(key_id)
    return moved
