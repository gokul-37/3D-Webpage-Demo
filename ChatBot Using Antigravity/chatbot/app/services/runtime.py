"""
Application Runtime Container for MediBot Lafora Symptom & Testing Guidance.

Wires the classical NLP/IR pipeline, configurable program policy engine, and
short-lived Redis session store once per worker process cleanly without auth walls.
"""

from __future__ import annotations

from chatbot.app.config import ARTIFACTS_DIR
from chatbot.app.models.db_models import ChatFeedback, ChatSessionIndex  # noqa: F401
from chatbot.app.nlp.composer import ResponseComposer
from chatbot.app.nlp.dialogue import DialogueManager
from chatbot.app.nlp.entities import EntityExtractor
from chatbot.app.nlp.intent import IntentClassifier
from chatbot.app.nlp.retrieval import HybridFAQRetriever
from chatbot.app.services.program_policy import ProgramPolicyEngine
from chatbot.app.services.session_store import SessionStore
from chatbot.training.train_intent import train_and_evaluate
from hospital_api.main import init_guidance_db


class MediBotRuntime:
    """Singleton dependency bundle used by FastAPI chat routers."""

    def __init__(
        self,
        session_store: SessionStore | None = None,
        policy_engine: ProgramPolicyEngine | None = None,
    ) -> None:
        if not (ARTIFACTS_DIR / "intent_models.joblib").exists():
            train_and_evaluate(verbose=False)

        self.intent_classifier = IntentClassifier.load(ARTIFACTS_DIR)
        self.policy_engine = policy_engine or ProgramPolicyEngine()
        self.entity_extractor = EntityExtractor(
            policy_engine=self.policy_engine,
            preprocessor=self.intent_classifier.preprocessor,
        )
        self.faq_retriever = HybridFAQRetriever(
            preprocessor=self.intent_classifier.preprocessor
        )
        self.composer = ResponseComposer(policy_engine=self.policy_engine)
        self.session_store = session_store or SessionStore()
        self.dialogue_manager = DialogueManager(
            intent_classifier=self.intent_classifier,
            entity_extractor=self.entity_extractor,
            policy_engine=self.policy_engine,
            session_store=self.session_store,
            faq_retriever=self.faq_retriever,
            response_composer=self.composer,
        )


_runtime_instance: MediBotRuntime | None = None


def init_databases() -> None:
    """Initialize SQL tables cleanly and purge legacy hospital/lab records."""
    init_guidance_db()


def get_runtime() -> MediBotRuntime:
    """Return or lazily construct the process-wide ``MediBotRuntime``."""
    global _runtime_instance
    if _runtime_instance is None:
        init_databases()
        _runtime_instance = MediBotRuntime()
    return _runtime_instance


def set_runtime(runtime: MediBotRuntime | None) -> None:
    """Override runtime instance (used by automated API tests)."""
    global _runtime_instance
    _runtime_instance = runtime
