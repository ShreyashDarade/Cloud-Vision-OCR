"""The work queue, kept in PostgreSQL so a job is saved together with what it is about."""

import random
import uuid
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Index, String, Text, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.core.database import Base, Identified, now

LOCK_TIME = timedelta(minutes=2)
MAX_ATTEMPTS = 4


class Job(Identified, Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_waiting", "run_after", postgresql_where="status <> 'failed'"),)

    kind: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    user_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    status: Mapped[str] = mapped_column(String(12), default="waiting")
    attempts: Mapped[int] = mapped_column(default=0)
    run_after: Mapped[datetime] = mapped_column(default=now)
    locked_until: Mapped[datetime | None]
    lock_id: Mapped[uuid.UUID | None]
    last_error: Mapped[str | None] = mapped_column(Text)


def enqueue(
    session: Session,
    kind: str,
    payload: dict[str, Any],
    *,
    user_id: uuid.UUID | None = None,
    run_after: datetime | None = None,
) -> uuid.UUID:
    job = Job(kind=kind, payload=payload, user_id=user_id, run_after=run_after or now())
    session.add(job)
    session.flush()
    return job.id


def is_queued(session: Session, kind: str, payload: dict[str, Any]) -> bool:
    statement = select(Job.id).where(
        Job.kind == kind, Job.payload == payload, Job.status != "failed"
    )
    return session.scalar(statement.limit(1)) is not None


def claim(session: Session, kinds: list[str]) -> Job | None:
    """Take the next job. The account with the least work in progress goes first."""
    current = now()
    running = (
        select(Job.user_id, func.count().label("busy"))
        .where(Job.status == "running", Job.locked_until > current)
        .group_by(Job.user_id)
        .subquery()
    )
    job = session.scalars(
        select(Job)
        .outerjoin(running, running.c.user_id == Job.user_id)
        .where(
            Job.kind.in_(kinds),
            Job.run_after <= current,
            or_(Job.status == "waiting", (Job.status == "running") & (Job.locked_until < current)),
        )
        .order_by(func.coalesce(running.c.busy, 0), Job.run_after)
        .limit(1)
        .with_for_update(skip_locked=True, of=Job)
    ).first()
    if job is None:
        return None
    job.status = "running"
    job.attempts += 1
    job.lock_id = uuid.uuid4()
    job.locked_until = current + LOCK_TIME
    return job


def renew(session: Session, job: Job) -> bool:
    """Keep the lock. False means another worker has taken the job over."""
    result = session.execute(
        update(Job)
        .where(Job.id == job.id, Job.lock_id == job.lock_id)
        .values(locked_until=now() + LOCK_TIME)
    )
    return bool(result.rowcount)  # type: ignore[attr-defined]


def finish(session: Session, job: Job) -> None:
    row = session.get(Job, job.id)
    if row is not None and row.lock_id == job.lock_id:
        session.delete(row)


def put_back(session: Session, job: Job, reason: str, *, delay: float | None = None) -> bool:
    """Try again later. False means it has used all its attempts."""
    row = session.get(Job, job.id)
    if row is None or row.lock_id != job.lock_id:
        return True
    row.last_error = reason[:500]
    row.locked_until = None
    if row.attempts >= MAX_ATTEMPTS:
        row.status = "failed"
        return False
    wait = delay if delay is not None else 2**row.attempts * (0.5 + random.random())  # noqa: S311
    row.status = "waiting"
    row.run_after = now() + timedelta(seconds=wait)
    return True


def delete_old_failures(session: Session) -> None:
    """Kept for a month, so an operator can see what went wrong."""
    session.execute(
        delete(Job).where(Job.status == "failed", Job.created_at < now() - timedelta(days=30))
    )


def delete_jobs_of(session: Session, user_id: uuid.UUID) -> None:
    session.execute(delete(Job).where(Job.user_id == user_id))
