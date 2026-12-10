"""SQLAlchemy ORM models for minimal non-identifying guidance feedback & session indexing."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from hospital_api.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ChatFeedback(Base):
    """Stores thumbs-up/down ratings without retaining user health disclosures."""

    __tablename__ = "chat_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    message_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_message_masked: Mapped[str] = mapped_column(
        Text, default="[redacted - privacy default]", nullable=False
    )
    bot_reply_preview: Mapped[str] = mapped_column(
        Text, default="[redacted - privacy default]", nullable=False
    )
    intent: Mapped[str | None] = mapped_column(String(48), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    rating: Mapped[str] = mapped_column(String(12), nullable=False)  # "up" | "down"
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ChatSessionIndex(Base):
    """Lightweight anonymous session index (stores generic intent topic, not raw health text)."""

    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(140), default="Guidance session", nullable=False)
    turn_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_intent: Mapped[str | None] = mapped_column(String(48), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )
