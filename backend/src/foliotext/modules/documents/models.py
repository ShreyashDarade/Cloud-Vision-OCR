import uuid
from datetime import datetime

from sqlalchemy import BigInteger, ForeignKey, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column

from foliotext.core.database import Base, Identified


class Document(Identified, Base):
    __tablename__ = "documents"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    batch_id: Mapped[uuid.UUID]
    file_name: Mapped[str] = mapped_column(String(255))
    source_link: Mapped[str | None] = mapped_column(String(2000))
    content_hash: Mapped[bytes | None] = mapped_column(LargeBinary)
    media_type: Mapped[str | None] = mapped_column(String(40))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    page_count: Mapped[int | None]
    status: Mapped[str] = mapped_column(String(14))
    problem_code: Mapped[str | None] = mapped_column(String(40))
    problem_message: Mapped[str | None] = mapped_column(String(300))
    delete_after: Mapped[datetime | None]
    idempotency_key: Mapped[str | None] = mapped_column(String(100))

    @property
    def folder(self) -> str:
        return f"accounts/{self.user_id}/documents/{self.id}"


class Page(Identified, Base):
    __tablename__ = "pages"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    number: Mapped[int]
    kind: Mapped[str] = mapped_column(String(14))
    reason: Mapped[str] = mapped_column(String(300))
    source_dpi: Mapped[float | None]
    width_pt: Mapped[float]
    height_pt: Mapped[float]
    hidden_text: Mapped[bool]
