"""FastAPI Router for the Lafora Symptom & Program Guidance Data Layer."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Query
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from chatbot.app.services.program_policy import ProgramPolicyEngine
from hospital_api import services
from hospital_api.database import Base, SessionLocal, engine, get_db


router = APIRouter()


@router.api_route("/health", methods=["GET", "HEAD"], tags=["guidance-system"])
def program_health() -> dict[str, str]:
    return {"status": "ok", "service": "lafora-3d-guide"}


@router.get("/program/topics", tags=["program"])
def list_program_topics_endpoint(
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict]:
    return services.list_guidance_topics(db, category=category)


@router.get("/program/policy", tags=["program"])
def get_program_policy_endpoint() -> dict:
    """Return configurable questionnaire structure and verified reference program facts."""
    return ProgramPolicyEngine().get_public_policy()


def cleanup_legacy_lab_tables() -> None:
    """
    Drop legacy hospital/laboratory appointment tables and old PII-bearing indexes
    so no prior clinical booking records or raw queries remain persisted.
    """
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for obsolete in ("appointments", "doctors", "patients"):
            if obsolete in tables:
                conn.execute(text(f"DROP TABLE IF EXISTS {obsolete}"))
        if "chat_sessions" in tables:
            cols = {c["name"] for c in inspector.get_columns("chat_sessions")}
            if "patient_id" in cols:
                conn.execute(text("DROP TABLE IF EXISTS chat_sessions"))


def init_guidance_db() -> None:
    cleanup_legacy_lab_tables()
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        services.seed_initial_guidance_data(db)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_guidance_db()
    yield


def create_program_app() -> FastAPI:
    application = FastAPI(
        title="Lafora Symptom & Genetic-Testing Guidance API",
        version="2.0.0",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_program_app()
