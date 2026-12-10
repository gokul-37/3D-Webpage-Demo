"""Pydantic request and response schemas for MediBot Lafora Guidance API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Payload for ``POST /chat``."""

    session_id: str | None = Field(default=None, max_length=64)
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    """Structured response returned by ``POST /chat`` (anonymous, non-diagnostic)."""

    session_id: str
    message_id: str
    reply: str
    intent: str
    confidence: float
    entities: dict[str, Any]
    state: str
    answers: dict[str, Any] = Field(default_factory=dict)
    quick_replies: list[str] = Field(default_factory=list)
    card: dict[str, Any] | None = None
    faq_result: dict[str, Any] | None = None
    explainability: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """Payload for ``POST /chat/feedback``."""

    session_id: str = Field(..., min_length=1, max_length=64)
    message_id: str = Field(..., min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)
    user_message: str | None = Field(default=None, max_length=2000)
    bot_reply: str | None = Field(default=None, max_length=4000)
    intent: str | None = None
    confidence: float | None = None


class FeedbackResponse(BaseModel):
    """Confirmation returned after saving anonymized feedback."""

    id: int
    session_id: str
    message_id: str
    rating: str
    status: str = "recorded"


class HistoryMessage(BaseModel):
    """Single message entry inside ``GET /chat/history/{session_id}``."""

    role: str
    content: str
    intent: str | None = None
    confidence: float | None = None
    state: str | None = None
    card: dict[str, Any] | None = None


class HistoryResponse(BaseModel):
    """Ephemeral conversation state returned by ``GET /chat/history/{session_id}``."""

    session_id: str
    state: str
    answers: dict[str, Any] = Field(default_factory=dict)
    turn_count: int = 0
    messages: list[HistoryMessage] = Field(default_factory=list)
