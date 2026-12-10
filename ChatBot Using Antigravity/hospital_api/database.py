"""Database engine and SQLAlchemy session factory for Hospital + MediBot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


def _default_database_url() -> str:
    """Use /tmp SQLite on Vercel or read-only filesystems when DATABASE_URL is unset."""
    if (
        os.getenv("VERCEL")
        or os.getenv("VERCEL_ENV")
        or os.getenv("VERCEL_URL")
        or not os.access(Path.cwd(), os.W_OK)
    ):
        return "sqlite:////tmp/hospital_medibot.db"
    return "sqlite:///./hospital_medibot.db"


DEFAULT_DB_URL = os.getenv("DATABASE_URL", _default_database_url())


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base."""


def normalize_database_url(database_url: str) -> str:
    """Normalize legacy postgres:// URIs for SQLAlchemy 2.x compatibility."""
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql://", 1)
    return database_url


def make_engine(database_url: str | None = None):
    raw_url = database_url or os.getenv("DATABASE_URL") or _default_database_url()
    url = normalize_database_url(raw_url)
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(url, pool_pre_ping=True, future=True)


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
