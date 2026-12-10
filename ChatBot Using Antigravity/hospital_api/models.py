"""SQLAlchemy ORM model for Lafora Disease Educational & Program Guidance Topics."""

from __future__ import annotations

from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from hospital_api.database import Base


class GuidanceTopic(Base):
    """Curated educational and program-process topic served by GET /program/topics."""

    __tablename__ = "guidance_topics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[str] = mapped_column(Text, nullable=False)
    prompt: Mapped[str] = mapped_column(String(240), nullable=False)
