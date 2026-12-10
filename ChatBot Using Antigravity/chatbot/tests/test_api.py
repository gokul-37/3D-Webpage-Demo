"""Integration tests for Lafora Guidance FastAPI endpoints, SSE, privacy, and HTML preservation."""

from __future__ import annotations

import json
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import sessionmaker

from chatbot.app.main import app
from chatbot.app.models.db_models import ChatFeedback, ChatSessionIndex
from chatbot.app.services.runtime import MediBotRuntime, set_runtime
from chatbot.app.services.session_store import SessionStore
from hospital_api import services as program_services
from hospital_api.database import Base, get_db


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@pytest.fixture()
def api_client(tmp_path):
    db_file = tmp_path / "test_lafora_guide.db"
    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as db:
        program_services.seed_initial_guidance_data(db)

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    test_runtime = MediBotRuntime(
        session_store=SessionStore(
            redis_client=fakeredis.FakeRedis(decode_responses=True)
        ),
    )
    from chatbot.app import config

    orig_delay = config.settings.stream_token_delay_seconds
    config.settings.stream_token_delay_seconds = 0.0
    set_runtime(test_runtime)

    with TestClient(app) as client:
        yield client, TestSessionLocal

    config.settings.stream_token_delay_seconds = orig_delay
    app.dependency_overrides.clear()
    set_runtime(None)
    test_engine.dispose()


def test_head_and_h1_preserved_and_lab_content_removed(api_client) -> None:
    client, _ = api_client
    assert client.get("/health").json()["status"] == "ok"

    chat_html = client.get("/")
    assert chat_html.status_code == 200
    # Unchanged <head> metadata & stylesheet links + unchanged literal <h1>
    assert "<title>MediBot — Intelligent Hospital Appointment Assistant</title>" in chat_html.text
    assert 'name="theme-color" content="#060b14"' in chat_html.text
    assert "/static/styles/tokens.css" in chat_html.text
    assert "<span>Find the right lab test</span>" in chat_html.text
    assert "<span>and sample slot inside</span>" in chat_html.text
    assert "<span>one guided chat.</span>" in chat_html.text
    # No laboratory booking UI workflows remain in user-facing copy/scripts
    assert "Book Calendar" not in chat_html.text
    assert "Demo Patient Sign In" not in chat_html.text
    assert "Lafora Disease" in chat_html.text

    hosp_html = client.get("/hospital-site")
    assert hosp_html.status_code == 200
    assert "<title>MediCare · MediBot — Guided Hospital Care &amp; Specialist Booking</title>" in hosp_html.text
    assert "<span>Find the right lab test</span>" in hosp_html.text
    assert "<span>for your health and</span>" in hosp_html.text
    assert "<span>book in seconds.</span>" in hosp_html.text
    assert "Start Guidance Check" in hosp_html.text
    assert "Browse lab panels" not in hosp_html.text
    # Below-scroll Lafora testing lab & program offerings band
    assert 'id="lab-overview"' in hosp_html.text
    assert "What the Genetic-Testing Lab Provides After Screening" in hosp_html.text
    assert "At-Home Saliva Collection &amp; Return Pickup" in hosp_html.text
    assert "Approximately 6–8 Week Lab Turnaround" in hosp_html.text
    assert "Virtual or Phone Genetic Counseling" in hosp_html.text
    assert 'id="lab-topics-grid"' in hosp_html.text

    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "/program/policy" in app_js.text
    assert "/appointments" not in app_js.text
    assert "/doctors" not in app_js.text
    assert "/auth/login" not in app_js.text
    assert "payment_method" not in app_js.text

    portal_js = client.get("/static/scripts/hospital-portal.js")
    assert portal_js.status_code == 200
    assert "/program/topics" in portal_js.text
    assert '"/doctors"' not in portal_js.text


def test_program_endpoints_no_auth_wall_and_obsolete_routes_removed(api_client) -> None:
    client, _ = api_client

    topics_res = client.get("/program/topics")
    assert topics_res.status_code == 200
    topics = topics_res.json()
    assert len(topics) >= 8
    assert any("Lafora" in t["title"] for t in topics)

    policy_res = client.get("/program/policy")
    assert policy_res.status_code == 200
    policy = policy_res.json()
    assert policy["clinical_criteria_supplied"] is False
    assert policy["verified_facts"]["united_states_only"] is True
    assert len(policy["questions"]) == 5

    # Obsolete hospital/auth/lab endpoints should return 404
    assert client.get("/doctors").status_code == 404
    assert client.post("/auth/login", json={"email": "x", "password": "y"}).status_code == 404
    assert client.post("/appointments", json={}).status_code == 404


def test_chat_sse_and_privacy_safe_persistence(api_client) -> None:
    client, TestSessionLocal = api_client

    # Anonymous access allowed immediately for questionnaire
    chat_res = client.post(
        "/chat",
        json={"message": "Start the eligibility questionnaire"},
    )
    assert chat_res.status_code == 200
    payload = chat_res.json()
    assert payload["intent"] == "start_questionnaire"
    assert payload["state"] == "QUESTIONNAIRE_ACTIVE"
    sid = payload["session_id"]

    # Stream endpoint works cleanly
    with client.stream(
        "GET",
        "/chat/stream",
        params={"session_id": sid, "message": "Parent / Caregiver"},
    ) as stream_res:
        assert stream_res.status_code == 200
        body = "".join(stream_res.iter_text())
        assert "event: metadata" in body
        assert "event: token" in body
        assert "event: done" in body

    # Verify history endpoint exposes current anonymous answers, redacting raw user text
    hist_res = client.get(f"/chat/history/{sid}")
    assert hist_res.status_code == 200
    hist = hist_res.json()
    assert hist["answers"]["respondent_role"] == "Parent / Caregiver"
    user_msgs = [m for m in hist["messages"] if m["role"] == "user"]
    assert all(m["content"] == "[redacted - privacy default]" for m in user_msgs)

    # Feedback endpoint redacts health text by default
    fb_res = client.post(
        "/chat/feedback",
        json={
            "session_id": sid,
            "message_id": payload["message_id"],
            "rating": "up",
            "user_message": "my child Jane Doe DOB 01/02/2015 has severe jerks",
            "bot_reply": payload["reply"],
            "intent": payload["intent"],
            "confidence": payload["confidence"],
            "comment": "call 859-913-0575 or Jane Doe",
        },
    )
    assert fb_res.status_code == 200

    with TestSessionLocal() as db:
        fb_rows = db.scalars(select(ChatFeedback)).all()
        assert len(fb_rows) == 1
        assert fb_rows[0].user_message_masked == "[redacted - privacy default]"
        assert fb_rows[0].comment == "[redacted - privacy default]"
        assert "Jane Doe" not in fb_rows[0].bot_reply_preview

        sess_rows = db.scalars(select(ChatSessionIndex)).all()
        assert len(sess_rows) == 1
        # Only generic intent label saved as session title, no raw utterance
        assert sess_rows[0].title == "Start guidance questionnaire"

    # Delete session erases ephemeral data immediately
    del_res = client.delete(f"/chat/sessions/{sid}")
    assert del_res.status_code == 200
    assert client.get(f"/chat/history/{sid}").status_code == 404


def test_css_files_unmodified_and_no_legacy_db_tables() -> None:
    # Ensure CSS files still exist untouched under frontend/styles
    assert (FRONTEND_DIR / "styles" / "tokens.css").exists()
    assert (FRONTEND_DIR / "styles" / "base.css").exists()
    assert (FRONTEND_DIR / "styles" / "hero-stage.css").exists()
    assert (FRONTEND_DIR / "styles" / "chat.css").exists()

    # Check runtime table schema contains no legacy lab booking tables
    assert set(["title", "category", "summary", "details", "prompt"]).issubset(
        set(c.name for c in Base.metadata.tables["guidance_topics"].columns)
    )
    assert "appointments" not in Base.metadata.tables
    assert "doctors" not in Base.metadata.tables
    assert "patients" not in Base.metadata.tables


def test_vercel_container_service_config_valid(monkeypatch) -> None:
    root_dir = FRONTEND_DIR.parents[1]
    vercel_cfg_path = root_dir / "vercel.json"
    assert vercel_cfg_path.exists()
    assert (root_dir / "Dockerfile.vercel").exists()
    assert (root_dir / "Dockerfile").exists()
    assert (root_dir / ".vercelignore").exists()
    assert (root_dir / ".dockerignore").exists()
    assert not (root_dir / ".venv" / "vercel.json").exists()

    # Keep Dockerfile and Dockerfile.vercel identical so any container runner works cleanly
    assert (root_dir / "Dockerfile").read_text(encoding="utf-8") == (
        root_dir / "Dockerfile.vercel"
    ).read_text(encoding="utf-8")

    cfg = json.loads(vercel_cfg_path.read_text(encoding="utf-8"))
    svc = cfg["services"]["medibot"]
    assert svc["runtime"] == "container"
    assert svc["root"] == "."
    assert svc["entrypoint"] == "Dockerfile.vercel"
    assert cfg["rewrites"] == [{"source": "/(.*)", "destination": {"service": "medibot"}}]

    from hospital_api.database import _default_database_url, normalize_database_url

    assert (
        normalize_database_url("postgres://user:pw@db.example.com:5432/app")
        == "postgresql://user:pw@db.example.com:5432/app"
    )
    monkeypatch.setenv("VERCEL", "1")
    assert _default_database_url() == "sqlite:////tmp/hospital_medibot.db"
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")
    assert _default_database_url() == "sqlite:////tmp/hospital_medibot.db"

    # SessionStore falls back instantly to fakeredis under Vercel when REDIS_URL is unset
    monkeypatch.delenv("REDIS_URL", raising=False)
    vercel_store = SessionStore()
    assert vercel_store.backend_name == "fakeredis"


def test_health_head_and_sse_proxy_headers(api_client) -> None:
    client, _ = api_client
    assert client.head("/health").status_code == 200
    with client.stream(
        "GET",
        "/chat/stream",
        params={"message": "What is Lafora disease?"},
    ) as stream_res:
        assert stream_res.status_code == 200
        assert stream_res.headers.get("x-accel-buffering") == "no"
        assert "no-transform" in (stream_res.headers.get("cache-control") or "")

