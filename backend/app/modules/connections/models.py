import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, LargeBinary, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, Identified


class VaultKey(Identified, Base):
    __tablename__ = "vault_keys"

    public_key: Mapped[bytes] = mapped_column(LargeBinary)
    retired_at: Mapped[datetime | None]


class Connection(Identified, Base):
    __tablename__ = "connections"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    provider: Mapped[str] = mapped_column(String(40))
    connector_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("connectors.id", ondelete="CASCADE")
    )
    label: Mapped[str] = mapped_column(String(100))
    address: Mapped[str] = mapped_column(String(300))
    sign_in_method: Mapped[str] = mapped_column(String(30))
    last_four: Mapped[str] = mapped_column(String(4))
    sealed_secret: Mapped[bytes] = mapped_column(LargeBinary)
    sealed_data_key: Mapped[bytes] = mapped_column(LargeBinary)
    vault_key_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("vault_keys.id"))
    status: Mapped[str] = mapped_column(String(12), default="checking")
    status_reason: Mapped[str | None] = mapped_column(String(300))
    checked_at: Mapped[datetime | None]
    monthly_page_cap: Mapped[int | None]
    models: Mapped[list[dict[str, str]]] = mapped_column(JSONB, default=list)


class ConnectionEvent(Identified, Base):
    __tablename__ = "connection_events"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    connection_id: Mapped[uuid.UUID]
    action: Mapped[str] = mapped_column(String(20))
    job_id: Mapped[uuid.UUID | None]
