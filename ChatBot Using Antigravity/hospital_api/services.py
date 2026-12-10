"""
Lafora Symptom & Genetic-Testing Guidance Data Services.

Manages educational topics sourced from ``chatbot/data/program_policy.json``
without storing personally identifying patient records, booking slots, or
sensitive questionnaire responses.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from chatbot.app.services.program_policy import ProgramPolicyEngine
from hospital_api.models import GuidanceTopic


def topic_orm_to_dict(topic: GuidanceTopic) -> dict[str, Any]:
    """Serialize ORM topic record to API dictionary."""
    return {
        "id": topic.id,
        "title": topic.title,
        "category": topic.category,
        "summary": topic.summary,
        "details": topic.details,
        "prompt": topic.prompt,
    }


def seed_initial_guidance_data(db: Session) -> None:
    """Populate or synchronize educational Lafora & program guidance topics."""
    policy = ProgramPolicyEngine()
    for item in policy.topics:
        existing = db.get(GuidanceTopic, item["id"])
        if existing is None:
            db.add(
                GuidanceTopic(
                    id=item["id"],
                    title=item["title"],
                    category=item["category"],
                    summary=item["summary"],
                    details=item["details"],
                    prompt=item["prompt"],
                )
            )
        else:
            existing.title = item["title"]
            existing.category = item["category"]
            existing.summary = item["summary"]
            existing.details = item["details"]
            existing.prompt = item["prompt"]
    db.commit()


def list_guidance_topics(db: Session, category: str | None = None) -> list[dict[str, Any]]:
    """Return educational & genetic-testing program topics cleanly."""
    stmt = select(GuidanceTopic).order_by(GuidanceTopic.id.asc())
    if category and category.upper() != "ALL":
        stmt = stmt.where(GuidanceTopic.category == category.strip())
    return [topic_orm_to_dict(row) for row in db.scalars(stmt).all()]
