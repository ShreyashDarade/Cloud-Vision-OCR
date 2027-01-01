import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, now


class Subscription(Base):
    """One account's paid plan. Only events from the payment provider change it."""

    __tablename__ = "subscriptions"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(default=now)
    provider_id: Mapped[str] = mapped_column(String(60), unique=True)
    customer_id: Mapped[str] = mapped_column(String(60))
    plan: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(12))
    period_end: Mapped[datetime | None]
    ends: Mapped[bool] = mapped_column(default=False)
    next_plan: Mapped[str | None] = mapped_column(String(40))
    as_of: Mapped[datetime]


class BillingEvent(Base):
    __tablename__ = "billing_events"

    event_id: Mapped[str] = mapped_column(String(60), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(60))
    occurred_at: Mapped[datetime]
    received_at: Mapped[datetime] = mapped_column(default=now)


class CatalogEntry(Base):
    __tablename__ = "billing_catalog"

    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(String(300))
    updated_at: Mapped[datetime] = mapped_column(default=now, onupdate=now)
