"""FastAPI Router for MediBot Lafora Symptom & Testing Guidance Chat + SSE."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from chatbot.app.config import settings
from chatbot.app.models.db_models import ChatFeedback, ChatSessionIndex
from chatbot.app.nlp.dialogue import DialogueTurnResult
from chatbot.app.nlp.intent import INTENT_DISPLAY_LABELS
from chatbot.app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    HistoryResponse,
)
from chatbot.app.services.privacy import redact_for_storage
from chatbot.app.services.runtime import MediBotRuntime, get_runtime
from hospital_api.database import get_db


router = APIRouter(tags=["chatbot"])

_STREAM_TOKEN_RE = re.compile(r"\S+\s*|\n+")


def _upsert_session_index(
    db: Session,
    session_id: str,
    result: DialogueTurnResult,
) -> None:
    """
    Persist minimal non-identifying session index metadata for sidebar navigation.
    Stores only topic label (never raw symptom disclosures or user utterances).
    """
    row = db.get(ChatSessionIndex, session_id)
    topic_title = INTENT_DISPLAY_LABELS.get(result.intent, "Guidance session")
    if row is None:
        row = ChatSessionIndex(
            session_id=session_id,
            title=topic_title,
            turn_count=1,
            last_intent=result.intent,
        )
        db.add(row)
    else:
        row.turn_count += 1
        row.last_intent = result.intent
        if result.intent not in {"thanks", "goodbye", "fallback"}:
            row.title = topic_title
    db.commit()


def _execute_turn(
    message: str,
    session_id: str | None,
    runtime: MediBotRuntime,
    db: Session,
) -> tuple[DialogueTurnResult, str]:
    """Run one anonymous DialogueManager turn without persisting health text to DB."""
    result = runtime.dialogue_manager.handle_message(
        message=message,
        session_id=session_id,
    )
    message_id = f"msg-{uuid.uuid4().hex[:12]}"
    _upsert_session_index(
        db=db,
        session_id=result.session_id,
        result=result,
    )
    return result, message_id


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    runtime: MediBotRuntime = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Process a guidance turn synchronously and return reply + NLP explainability."""
    result, message_id = _execute_turn(
        message=payload.message,
        session_id=payload.session_id,
        runtime=runtime,
        db=db,
    )
    return ChatResponse(
        session_id=result.session_id,
        message_id=message_id,
        reply=result.reply,
        intent=result.intent,
        confidence=result.confidence,
        entities=result.entities,
        state=result.state,
        answers=result.answers,
        quick_replies=result.quick_replies,
        card=result.card,
        faq_result=result.faq_result,
        explainability=result.explainability,
    )


@router.get("/chat/stream")
async def chat_stream_endpoint(
    message: str = Query(..., min_length=1, max_length=2000),
    session_id: str | None = Query(default=None, max_length=64),
    runtime: MediBotRuntime = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> EventSourceResponse:
    """SSE endpoint streaming metadata followed by reply tokens."""
    result, message_id = _execute_turn(
        message=message,
        session_id=session_id,
        runtime=runtime,
        db=db,
    )

    metadata_payload: dict[str, Any] = {
        "session_id": result.session_id,
        "message_id": message_id,
        "intent": result.intent,
        "confidence": result.confidence,
        "entities": result.entities,
        "state": result.state,
        "answers": result.answers,
        "quick_replies": result.quick_replies,
        "card": result.card,
        "faq_result": result.faq_result,
        "explainability": result.explainability,
    }

    async def event_generator():
        yield {"event": "metadata", "data": json.dumps(metadata_payload)}
        tokens = _STREAM_TOKEN_RE.findall(result.reply) or [result.reply]
        delay = settings.stream_token_delay_seconds
        for tok in tokens:
            yield {"event": "token", "data": json.dumps({"token": tok})}
            if delay > 0:
                await asyncio.sleep(delay)
        yield {
            "event": "done",
            "data": json.dumps(
                {"session_id": result.session_id, "message_id": message_id}
            ),
        }

    return EventSourceResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/chat/history/{session_id}", response_model=HistoryResponse)
def chat_history_endpoint(
    session_id: str,
    runtime: MediBotRuntime = Depends(get_runtime),
) -> HistoryResponse:
    """Return short-lived Redis session history and active questionnaire answers."""
    ctx = runtime.session_store.get(session_id)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found or expired.",
        )
    return HistoryResponse(
        session_id=ctx.session_id,
        state=ctx.state,
        answers=ctx.answers,
        turn_count=ctx.turn_count,
        messages=ctx.history,
    )


@router.get("/chat/sessions")
def list_chat_sessions(
    db: Session = Depends(get_db),
) -> list[dict]:
    """List recent anonymous guidance sessions."""
    stmt = select(ChatSessionIndex).order_by(ChatSessionIndex.updated_at.desc()).limit(20)
    rows = db.scalars(stmt).all()
    return [
        {
            "session_id": r.session_id,
            "title": r.title,
            "turn_count": r.turn_count,
            "last_intent": r.last_intent,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]


@router.delete("/chat/sessions/{session_id}")
def delete_chat_session(
    session_id: str,
    runtime: MediBotRuntime = Depends(get_runtime),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Erase conversation data and any ephemeral questionnaire state immediately."""
    runtime.session_store.delete(session_id)
    row = db.get(ChatSessionIndex, session_id)
    if row is not None:
        db.delete(row)
        db.commit()
    return {"status": "deleted", "session_id": session_id}


@router.post("/chat/feedback", response_model=FeedbackResponse)
def submit_feedback(
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    """
    Record thumbs-up/down ratings without persisting user health answers or raw
    health disclosures by default (controlled by ``settings.store_sensitive_text``).
    """
    allow = settings.store_sensitive_text
    row = ChatFeedback(
        session_id=payload.session_id,
        message_id=payload.message_id,
        user_message_masked=redact_for_storage(payload.user_message, allow_store=allow),
        bot_reply_preview=redact_for_storage(
            (payload.bot_reply or "")[:500], allow_store=allow
        ),
        intent=payload.intent,
        confidence=payload.confidence,
        rating=payload.rating,
        comment=redact_for_storage(payload.comment, allow_store=allow)
        if payload.comment
        else None,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return FeedbackResponse(
        id=row.id,
        session_id=row.session_id,
        message_id=row.message_id,
        rating=row.rating,
    )


@router.get("/chat/feedback/stats")
def feedback_stats(db: Session = Depends(get_db)) -> dict[str, int]:
    """Return aggregate positive and negative feedback counts."""
    up_count = (
        db.scalar(select(func.count(ChatFeedback.id)).where(ChatFeedback.rating == "up"))
        or 0
    )
    down_count = (
        db.scalar(
            select(func.count(ChatFeedback.id)).where(ChatFeedback.rating == "down")
        )
        or 0
    )
    return {"up": int(up_count), "down": int(down_count), "total": int(up_count + down_count)}
