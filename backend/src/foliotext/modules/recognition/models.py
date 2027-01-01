import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from foliotext.core.database import Base, Identified


class Run(Identified, Base):
    __tablename__ = "runs"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    engine_id: Mapped[str] = mapped_column(String(60))
    engine_version: Mapped[str | None] = mapped_column(String(60))
    connection_id: Mapped[uuid.UUID | None]
    options: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(12), default="waiting")
    problem_code: Mapped[str | None] = mapped_column(String(40))
    problem_message: Mapped[str | None] = mapped_column(String(300))
    finished_at: Mapped[datetime | None]

    def layout_key(self, number: int) -> str:
        """Lines, words and tables are kept as a file: they are large and read rarely."""
        return f"accounts/{self.user_id}/documents/{self.document_id}/runs/{self.id}/{number}.json"


class PageResult(Identified, Base):
    __tablename__ = "page_results"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    page_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pages.id", ondelete="CASCADE"))
    number: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float | None]
    language: Mapped[str | None] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(12))
    corrections: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    dpi: Mapped[int | None]
    flags: Mapped[list[str]] = mapped_column(JSONB, default=list)
    provider_usage: Mapped[dict[str, float]] = mapped_column(JSONB, default=dict)
    milliseconds: Mapped[int] = mapped_column(default=0)
    problem_code: Mapped[str | None] = mapped_column(String(40))
    problem_message: Mapped[str | None] = mapped_column(String(300))


class UsageEntry(Identified, Base):
    __tablename__ = "usage_entries"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    run_id: Mapped[uuid.UUID]
    page_number: Mapped[int]
    engine_id: Mapped[str] = mapped_column(String(60))
    connection_id: Mapped[uuid.UUID | None]
