"""Configuration settings for the MediBot Lafora Symptom & Testing Guidance Service."""

import os
from pathlib import Path
from pydantic import BaseModel

from hospital_api.database import _default_database_url, normalize_database_url


CHATBOT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = CHATBOT_ROOT.parent
DATA_DIR = CHATBOT_ROOT / "data"
VOCAB_DIR = DATA_DIR / "vocab"
POLICY_PATH = DATA_DIR / "program_policy.json"
TRAINING_DIR = CHATBOT_ROOT / "training"
ARTIFACTS_DIR = TRAINING_DIR / "artifacts"
FRONTEND_DIR = CHATBOT_ROOT / "frontend"


class Settings(BaseModel):
    """Runtime settings for NLP, configurable program policy, and API services."""

    app_name: str = "MediBot — Lafora Symptom & Testing Guidance"
    version: str = "2.0.0"
    spacy_model: str = "en_core_web_sm"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    intent_confidence_threshold: float = 0.45
    faq_confidence_threshold: float = 0.40
    fuzzy_spell_cutoff: float = 82.0
    emergency_number: str = "911 (US) or your local emergency helpline"
    program_name: str = "Lafora Symptom & Genetic-Testing Guidance"
    program_contact_email: str = "info@chelseashope.org"
    program_contact_phone: str = "859-913-0575"
    program_url: str = "https://chelseashope.org/lafora-disease-symptom-checker/"
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    session_ttl_seconds: int = int(os.getenv("SESSION_TTL_SECONDS", "900"))
    store_sensitive_text: bool = (
        os.getenv("STORE_SENSITIVE_TEXT", "false").lower() == "true"
    )
    database_url: str = normalize_database_url(
        os.getenv("DATABASE_URL") or _default_database_url()
    )
    stream_token_delay_seconds: float = float(
        os.getenv("STREAM_TOKEN_DELAY_SECONDS", "0.025")
    )


settings = Settings()
