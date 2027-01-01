"""Every database query about documents and their pages."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from foliotext.core.database import now
from foliotext.modules.documents.models import Document, Page


def get(
    session: Session, user_id: uuid.UUID, document_id: uuid.UUID, *, lock: bool = False
) -> Document | None:
    statement = select(Document).where(Document.id == document_id, Document.user_id == user_id)
    return session.scalars(statement.with_for_update() if lock else statement).first()


def by_idempotency_key(session: Session, user_id: uuid.UUID, key: str) -> list[Document]:
    return list(
        session.scalars(
            select(Document)
            .where(Document.user_id == user_id, Document.idempotency_key == key)
            .order_by(Document.id)
        )
    )


def listed(
    session: Session,
    user_id: uuid.UUID,
    *,
    before: uuid.UUID | None,
    batch_id: uuid.UUID | None,
    status: str | None,
    limit: int,
) -> list[Document]:
    statement = select(Document).where(Document.user_id == user_id)
    if before:
        statement = statement.where(Document.id < before)
    if batch_id:
        statement = statement.where(Document.batch_id == batch_id)
    if status:
        statement = statement.where(Document.status == status)
    return list(session.scalars(statement.order_by(Document.id.desc()).limit(limit)))


def bytes_stored(session: Session, user_id: uuid.UUID) -> int:
    return int(
        session.scalar(
            select(func.coalesce(func.sum(Document.size_bytes), 0)).where(
                Document.user_id == user_id
            )
        )
        or 0
    )


def pages(session: Session, document_id: uuid.UUID) -> list[Page]:
    return list(
        session.scalars(select(Page).where(Page.document_id == document_id).order_by(Page.number))
    )


def due_for_deletion(session: Session, limit: int = 200) -> list[Document]:
    return list(
        session.scalars(
            select(Document)
            .where(Document.delete_after < now())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
    )
