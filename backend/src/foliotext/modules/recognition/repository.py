"""Every database query about runs, results and usage."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from foliotext.modules.documents.models import Document
from foliotext.modules.recognition.models import PageResult, Run, UsageEntry


def get_run(session: Session, user_id: uuid.UUID, run_id: uuid.UUID) -> Run | None:
    return session.scalars(select(Run).where(Run.id == run_id, Run.user_id == user_id)).first()


def runs_of(session: Session, document_id: uuid.UUID) -> list[Run]:
    return list(
        session.scalars(select(Run).where(Run.document_id == document_id).order_by(Run.id.desc()))
    )


def latest_runs(session: Session, document_ids: list[uuid.UUID]) -> dict[uuid.UUID, Run]:
    rows = session.scalars(
        select(Run)
        .where(Run.document_id.in_(document_ids))
        .order_by(Run.document_id, Run.id.desc())
        .distinct(Run.document_id)
    )
    return {run.document_id: run for run in rows}


def open_runs(session: Session, document_id: uuid.UUID) -> list[Run]:
    return list(
        session.scalars(
            select(Run)
            .where(Run.document_id == document_id, Run.status.in_(("waiting", "reading")))
            .with_for_update()
        )
    )


def pages_done(session: Session, run_ids: list[uuid.UUID]) -> dict[uuid.UUID, int]:
    rows = session.execute(
        select(PageResult.run_id, func.count())
        .where(PageResult.run_id.in_(run_ids))
        .group_by(PageResult.run_id)
    )
    return {run_id: count for run_id, count in rows}


def results(session: Session, run_id: uuid.UUID) -> list[PageResult]:
    return list(
        session.scalars(
            select(PageResult).where(PageResult.run_id == run_id).order_by(PageResult.number)
        )
    )


def result(session: Session, run_id: uuid.UUID, number: int) -> PageResult | None:
    return session.scalars(
        select(PageResult).where(PageResult.run_id == run_id, PageResult.number == number)
    ).first()


def reusable_run(session: Session, run: Run, document: Document) -> Run | None:
    """An earlier finished reading of the same file, engine, version and options."""
    return session.scalars(
        select(Run)
        .join(Document, Document.id == Run.document_id)
        .where(
            Run.user_id == run.user_id,
            Run.id != run.id,
            Run.status == "ready",
            Run.engine_id == run.engine_id,
            Run.engine_version == run.engine_version,
            Run.connection_id.is_not_distinct_from(run.connection_id),
            Run.options == run.options,
            Document.content_hash == document.content_hash,
        )
        .order_by(Run.id.desc())
        .limit(1)
    ).first()


def pages_used(
    session: Session, user_id: uuid.UUID, since: datetime, connection_id: uuid.UUID | None = None
) -> int:
    statement = select(func.count()).where(
        UsageEntry.user_id == user_id, UsageEntry.created_at >= since
    )
    if connection_id:
        statement = statement.where(UsageEntry.connection_id == connection_id)
    return session.scalar(statement) or 0


def usage_by_engine(session: Session, user_id: uuid.UUID, since: datetime) -> dict[str, int]:
    rows = session.execute(
        select(UsageEntry.engine_id, func.count())
        .where(UsageEntry.user_id == user_id, UsageEntry.created_at >= since)
        .group_by(UsageEntry.engine_id)
    )
    return {engine: count for engine, count in rows}


def search(session: Session, user_id: uuid.UUID, words: str, limit: int) -> list[dict[str, Any]]:
    """Newest reading of each page that contains every word. Any language, no stemming."""
    rows = session.execute(
        text(
            """
            SELECT DISTINCT ON (d.id, r.number)
                   d.id AS document_id, d.file_name, r.run_id, r.number AS page,
                   ts_headline('simple', left(r.text, 100000), q,
                               'StartSel=\x02, StopSel=\x03, MaxWords=24, MinWords=10') AS excerpt
            FROM page_results r
            JOIN runs ON runs.id = r.run_id
            JOIN documents d ON d.id = runs.document_id,
                 websearch_to_tsquery('simple', :words) q
            WHERE r.user_id = :user_id AND r.search @@ q
            ORDER BY d.id DESC, r.number, r.run_id DESC
            LIMIT :limit
            """
        ),
        {"words": words, "user_id": user_id, "limit": limit},
    )
    return [dict(row._mapping) for row in rows]
