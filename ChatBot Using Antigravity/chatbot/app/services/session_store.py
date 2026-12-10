"""
Ephemeral Redis Session Store for Questionnaire Navigation.

Stores short-lived FSM dialogue state, active questionnaire progress, and
non-identifying session history in Redis (falling back to fakeredis in
dev/test). Health answers use short TTL retention (default 15 minutes) and can
be cleared cleanly on questionnaire exit or restart.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import fakeredis
import redis

from chatbot.app.config import settings


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionContext:
    """Anonymous, short-lived dialogue state persisted in Redis."""

    session_id: str
    state: str = "IDLE"
    active_intent: str | None = None
    answers: dict[str, Any] = field(default_factory=dict)
    pending_question_id: str | None = None
    question_cursor: int = 0
    turn_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    updated_at: str = field(default_factory=_utc_now_iso)

    def clear_questionnaire(self) -> None:
        """Reset all collected questionnaire answers and navigation cursor."""
        self.state = "IDLE"
        self.active_intent = None
        self.answers = {}
        self.pending_question_id = None
        self.question_cursor = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "SessionContext":
        data = json.loads(raw)
        valid_keys = {
            "session_id",
            "state",
            "active_intent",
            "answers",
            "pending_question_id",
            "question_cursor",
            "turn_count",
            "history",
            "updated_at",
        }
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


class SessionStore:
    """Redis session store with short retention TTL and fakeredis fallback."""

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        redis_url: str | None = None,
        ttl_seconds: int | None = None,
        allow_memory_fallback: bool = True,
    ) -> None:
        self.ttl_seconds = ttl_seconds or settings.session_ttl_seconds
        self.key_prefix = "lafora_guide:session:"

        if redis_client is not None:
            self.client = redis_client
            self.backend_name = "custom_redis"
        elif (
            redis_url is None
            and not os.getenv("REDIS_URL")
            and allow_memory_fallback
            and (os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or os.getenv("VERCEL_URL"))
        ):
            # Serverless/Vercel containers without external REDIS_URL use instant in-process fallback
            self.client = fakeredis.FakeRedis(decode_responses=True)
            self.backend_name = "fakeredis"
        else:
            url = redis_url or settings.redis_url
            candidate = redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            try:
                candidate.ping()
                self.client = candidate
                self.backend_name = "redis"
            except (redis.RedisError, OSError):
                if not allow_memory_fallback:
                    raise
                self.client = fakeredis.FakeRedis(decode_responses=True)
                self.backend_name = "fakeredis"

    def _key(self, session_id: str) -> str:
        return f"{self.key_prefix}{session_id}"

    def get_or_create(self, session_id: str | None = None) -> SessionContext:
        """Load an existing session or initialize an anonymous session."""
        sid = session_id or str(uuid.uuid4())
        raw = self.client.get(self._key(sid))
        if raw:
            return SessionContext.from_json(raw)
        ctx = SessionContext(session_id=sid)
        self.save(ctx)
        return ctx

    def get(self, session_id: str) -> SessionContext | None:
        """Return an existing session if present, else ``None``."""
        raw = self.client.get(self._key(session_id))
        if not raw:
            return None
        return SessionContext.from_json(raw)

    def save(self, ctx: SessionContext) -> None:
        """Persist session state in Redis with short sliding TTL."""
        ctx.updated_at = _utc_now_iso()
        # Keep stored session history bounded to prevent long retention
        if len(ctx.history) > 30:
            ctx.history = ctx.history[-30:]
        self.client.setex(self._key(ctx.session_id), self.ttl_seconds, ctx.to_json())

    def delete(self, session_id: str) -> None:
        """Erase a session from Redis immediately."""
        self.client.delete(self._key(session_id))

    def list_sessions(self) -> list[SessionContext]:
        """List active non-expired sessions."""
        sessions: list[SessionContext] = []
        for key in self.client.scan_iter(match=f"{self.key_prefix}*"):
            raw = self.client.get(key)
            if raw:
                sessions.append(SessionContext.from_json(raw))
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions
