"""Every database query about API keys."""

import uuid

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from foliotext.core.database import now
from foliotext.modules.accounts.models import User
from foliotext.modules.api_keys.models import ApiKey


def count_active(session: Session, user_id: uuid.UUID) -> int:
    return (
        session.scalar(
            select(func.count()).where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
        )
        or 0
    )


def active_keys(session: Session, user_id: uuid.UUID) -> list[ApiKey]:
    return list(
        session.scalars(
            select(ApiKey)
            .where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
            .order_by(ApiKey.created_at.desc())
        )
    )


def active_key(session: Session, user_id: uuid.UUID, key_id: uuid.UUID) -> ApiKey | None:
    return session.scalars(
        select(ApiKey).where(
            ApiKey.id == key_id, ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None)
        )
    ).first()


def owner_of(session: Session, key_hash: bytes) -> tuple[User, ApiKey] | None:
    row = session.execute(
        select(User, ApiKey)
        .join(ApiKey, ApiKey.user_id == User.id)
        .where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None))
    ).first()
    return (row[0], row[1]) if row else None


def revoke_all(session: Session, user_id: uuid.UUID) -> None:
    session.execute(
        update(ApiKey)
        .where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
        .values(revoked_at=now())
    )
