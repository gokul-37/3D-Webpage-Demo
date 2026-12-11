"""Integration tests for the Lafora 3D guidance site and its data endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from chatbot.app.main import app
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

    with TestClient(app) as client:
        yield client, TestSessionLocal

    app.dependency_overrides.clear()
    test_engine.dispose()


def test_3d_guidance_page_is_the_landing_page(api_client) -> None:
    client, _ = api_client
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["service"] == "lafora-3d-guide"

    overview_html = client.get("/")
    assert overview_html.status_code == 200
    assert "<title>MediCare · Lafora Guide — Guided Hospital Care &amp; Specialist Information</title>" in overview_html.text
    assert 'name="theme-color" content="#060b14"' in overview_html.text
    assert "/static/styles/tokens.css" in overview_html.text
    assert "<span>Explore Lafora testing</span>" in overview_html.text
    assert "immersive 3D guide." in overview_html.text
    assert "guidance in chat" not in overview_html.text
    assert "/static/widget.js" not in overview_html.text
    assert 'data-chat-prompt' not in overview_html.text

    hosp_html = client.get("/hospital-site")
    assert hosp_html.status_code == 200
    assert "<title>MediCare · Lafora Guide — Guided Hospital Care &amp; Specialist Information</title>" in hosp_html.text
    assert "<span>Explore Lafora testing</span>" in hosp_html.text
    assert "Explore Testing Information" in hosp_html.text
    assert "Browse lab panels" not in hosp_html.text
    # Below-scroll Lafora testing lab & program offerings band
    assert 'id="lab-overview"' in hosp_html.text
    assert "What the Genetic-Testing Lab Provides After Screening" in hosp_html.text
    assert "At-Home Saliva Collection &amp; Return Pickup" in hosp_html.text
    assert "Approximately 6–8 Week Lab Turnaround" in hosp_html.text
    assert "Virtual or Phone Genetic Counseling" in hosp_html.text
    assert 'id="lab-topics-grid"' in hosp_html.text

    assert client.get("/static/app.js").status_code == 404
    assert client.get("/static/index.html").status_code == 404
    assert client.get("/static/widget.js").status_code == 404
    assert client.get("/static/styles/chat.css").status_code == 404

    portal_js = client.get("/static/scripts/hospital-portal.js")
    assert portal_js.status_code == 200
    assert "/program/topics" in portal_js.text
    assert '"/doctors"' not in portal_js.text
    assert "openMediBotChat" not in portal_js.text
    assert "data-chat-prompt" not in portal_js.text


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


def test_chat_endpoints_are_not_mounted(api_client) -> None:
    client, _ = api_client
    assert client.post("/chat", json={"message": "Hello"}).status_code == 404
    assert client.get("/chat/stream", params={"message": "Hello"}).status_code == 404
    assert client.get("/chat/history/test-session").status_code == 404
    assert client.get("/chat/sessions").status_code == 404
    assert client.post("/chat/feedback", json={}).status_code == 404


def test_css_files_unmodified_and_no_legacy_db_tables() -> None:
    # Ensure CSS files still exist untouched under frontend/styles
    assert (FRONTEND_DIR / "styles" / "tokens.css").exists()
    assert (FRONTEND_DIR / "styles" / "base.css").exists()
    assert (FRONTEND_DIR / "styles" / "hero-stage.css").exists()
    assert not (FRONTEND_DIR / "styles" / "chat.css").exists()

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
    dockerfile_text = (root_dir / "Dockerfile").read_text(encoding="utf-8")
    assert "/app/hospital_api/requirements.txt" in dockerfile_text
    assert 'cp "$SRC/chatbot/app/main.py" /app/chatbot/app/' in dockerfile_text
    assert "train_intent" not in dockerfile_text
    assert "sentence-transformers" not in dockerfile_text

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


def test_health_head_is_available(api_client) -> None:
    client, _ = api_client
    assert client.head("/health").status_code == 200

