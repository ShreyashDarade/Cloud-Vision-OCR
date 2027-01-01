import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from foliotext.core.database import Base, now


class EngineInstall(Base):
    __tablename__ = "engine_installs"

    engine_id: Mapped[str] = mapped_column(String(60), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(default=now)
    status: Mapped[str] = mapped_column(String(12), default="waiting")
    version: Mapped[str | None] = mapped_column(String(60))
    step: Mapped[str | None] = mapped_column(String(200))
    problem_message: Mapped[str | None] = mapped_column(String(300))
    installed_at: Mapped[datetime | None]


class EnabledEngine(Base):
    __tablename__ = "enabled_engines"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    engine_id: Mapped[str] = mapped_column(String(60), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(default=now)
    licence_accepted: Mapped[str] = mapped_column(String(80))
