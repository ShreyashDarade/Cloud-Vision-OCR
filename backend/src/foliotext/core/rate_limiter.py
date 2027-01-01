"""Limits on how often something can be tried, shared by every API process."""

import hashlib
import math
from datetime import datetime, timedelta

from sqlalchemy import String, delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Mapped, mapped_column

from foliotext.core.database import Base, now, transaction
from foliotext.core.exceptions import TooMany


class RateLimit(Base):
    __tablename__ = "rate_limits"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_start: Mapped[datetime]
    count: Mapped[int]


def _key(action: str, subject: str) -> str:
    # Hashed, so the table does not become a list of email and IP addresses.
    return hashlib.sha256(f"{action}:{subject}".encode()).hexdigest()


def count_attempt(action: str, subject: str, *, limit: int, window: timedelta) -> None:
    """Count one attempt in its own transaction, so a failed request still counts."""
    current = now()
    expired = RateLimit.window_start < current - window
    with transaction() as session:
        statement = insert(RateLimit).values(
            key=_key(action, subject), window_start=current, count=1
        )
        from sqlalchemy import case

        row = session.execute(
            statement.on_conflict_do_update(
                index_elements=[RateLimit.key],
                set_={
                    "count": case((expired, 1), else_=RateLimit.count + 1),
                    "window_start": case((expired, current), else_=RateLimit.window_start),
                },
            ).returning(RateLimit.count, RateLimit.window_start)
        ).one()
    if row.count > limit:
        wait = math.ceil((row.window_start + window - current).total_seconds())
        raise TooMany(
            "too_many_attempts",
            "Too many attempts. Please wait before trying again.",
            retry_after=max(wait, 1),
        )


def clear_attempts(action: str, subject: str) -> None:
    with transaction() as session:
        session.execute(delete(RateLimit).where(RateLimit.key == _key(action, subject)))


def remove_old_limits() -> None:
    with transaction() as session:
        session.execute(delete(RateLimit).where(RateLimit.window_start < now() - timedelta(days=1)))
