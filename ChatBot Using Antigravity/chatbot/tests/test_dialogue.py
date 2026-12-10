"""End-to-end FSM tests for Lafora questionnaire navigation, privacy, FAQs, and safety."""

import logging

import fakeredis
import pytest

from chatbot.app.config import ARTIFACTS_DIR
from chatbot.app.nlp.composer import ResponseComposer
from chatbot.app.nlp.dialogue import DialogueManager, DialogueState
from chatbot.app.nlp.entities import EntityExtractor
from chatbot.app.nlp.intent import IntentClassifier
from chatbot.app.nlp.retrieval import HybridFAQRetriever
from chatbot.app.services.privacy import mask_sensitive_text, redact_for_storage
from chatbot.app.services.program_policy import ProgramPolicyEngine
from chatbot.app.services.session_store import SessionStore
from chatbot.training.train_intent import train_and_evaluate


@pytest.fixture(scope="module")
def classifier() -> IntentClassifier:
    if not (ARTIFACTS_DIR / "intent_models.joblib").exists():
        train_and_evaluate(verbose=False)
    return IntentClassifier.load(ARTIFACTS_DIR)


def _make_manager(classifier: IntentClassifier) -> tuple[DialogueManager, SessionStore]:
    policy = ProgramPolicyEngine()
    store = SessionStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    extractor = EntityExtractor(policy_engine=policy, preprocessor=classifier.preprocessor)
    retriever = HybridFAQRetriever(preprocessor=classifier.preprocessor)
    dm = DialogueManager(
        intent_classifier=classifier,
        entity_extractor=extractor,
        policy_engine=policy,
        session_store=store,
        faq_retriever=retriever,
        response_composer=ResponseComposer(policy_engine=policy),
    )
    return dm, store


def test_questionnaire_skip_edit_midflow_faq_summary_before_outcome(
    classifier: IntentClassifier, caplog
) -> None:
    dm, store = _make_manager(classifier)
    sid = "sess-lafora-e2e"

    # Turn 1: Start questionnaire -> asks question 1 (respondent_role)
    t1 = dm.handle_message("Start the eligibility questionnaire", session_id=sid)
    assert t1.intent == "start_questionnaire"
    assert t1.state == DialogueState.QUESTIONNAIRE_ACTIVE.value
    assert t1.card["card_type"] == "question_picker"
    assert t1.card["question_id"] == "respondent_role"

    # Turn 2: Answer question 1 -> advances to question 2 (us_resident)
    t2 = dm.handle_message("Parent / Caregiver", session_id=sid)
    assert t2.answers["respondent_role"] == "Parent / Caregiver"
    assert t2.card["question_id"] == "us_resident"

    # Turn 3: Answer question 2 -> advances to question 3 (symptom_focus)
    t3 = dm.handle_message("Yes (United States)", session_id=sid)
    assert t3.answers["us_resident"] == "Yes (United States)"
    assert t3.card["question_id"] == "symptom_focus"

    # Turn 4: Mid-flow FAQ interruption preserves collected answers and active step
    t_faq = dm.handle_message("is genetic counseling included by phone or video?", session_id=sid)
    assert t_faq.state == DialogueState.QUESTIONNAIRE_ACTIVE.value
    assert t_faq.answers["respondent_role"] == "Parent / Caregiver"
    assert t_faq.answers["us_resident"] == "Yes (United States)"
    assert "virtually" in t_faq.reply.lower() or "phone" in t_faq.reply.lower()
    assert "progress is saved" in t_faq.reply.lower()

    # Turn 5: Skip question 3 cleanly -> advances to question 4 (symptom_progression)
    t5 = dm.handle_message("skip this question", session_id=sid)
    assert t5.answers["symptom_focus"] == "Skipped"
    assert t5.card["question_id"] == "symptom_progression"

    # Turn 6: Answer question 4 -> advances to question 5 (prior_genetic_testing)
    t6 = dm.handle_message("Yes", session_id=sid)
    assert t6.answers["symptom_progression"] == "Yes"
    assert t6.card["question_id"] == "prior_genetic_testing"

    # Turn 7: Answer question 5 -> MUST show summary BEFORE outcome
    t7 = dm.handle_message("No", session_id=sid)
    assert t7.state == DialogueState.QUESTIONNAIRE_SUMMARY.value
    assert t7.card["card_type"] == "questionnaire_summary"
    assert t7.answers["prior_genetic_testing"] == "No"

    # Turn 8: Correct earlier residence answer from summary without restarting
    t8 = dm.handle_message("actually change US residence to No", session_id=sid)
    assert t8.state == DialogueState.QUESTIONNAIRE_SUMMARY.value
    assert t8.answers["us_resident"] == "No (Outside US)"
    assert t8.answers["respondent_role"] == "Parent / Caregiver"
    assert t8.answers["symptom_focus"] == "Skipped"

    # Turn 9: Confirm summary -> shows neutral outside-region outcome + official staff notice
    t9 = dm.handle_message("Confirm & View Result", session_id=sid)
    assert t9.state == DialogueState.QUESTIONNAIRE_COMPLETED.value
    assert t9.card["card_type"] == "guidance_outcome"
    assert t9.card["outcome_code"] == "outside_stated_region"
    assert "may not fit" in t9.card["outcome_text"].lower()
    assert "does not diagnose" in t9.reply.lower()

    # Check ephemeral session history redacts user utterances by default
    ctx = store.get(sid)
    assert ctx is not None
    user_entries = [m for m in ctx.history if m["role"] == "user"]
    assert all(m["content"] == "[redacted - privacy default]" for m in user_entries)


def test_questionnaire_restart_and_exit_clear_answers(
    classifier: IntentClassifier,
) -> None:
    dm, store = _make_manager(classifier)
    sid = "sess-restart-exit"

    dm.handle_message("Start the eligibility questionnaire", session_id=sid)
    dm.handle_message("Parent / Caregiver", session_id=sid)
    ctx_mid = store.get(sid)
    assert ctx_mid.answers["respondent_role"] == "Parent / Caregiver"

    # Restart clears previous answers and goes back to step 1
    r = dm.handle_message("restart questionnaire", session_id=sid)
    assert r.state == DialogueState.QUESTIONNAIRE_ACTIVE.value
    assert r.answers == {}
    assert r.card["question_id"] == "respondent_role"

    dm.handle_message("Patient", session_id=sid)
    # Exit clears answers and returns IDLE
    ex = dm.handle_message("exit questionnaire", session_id=sid)
    assert ex.state == DialogueState.IDLE.value
    assert ex.answers == {}
    ctx_after = store.get(sid)
    assert ctx_after.answers == {}


def test_urgent_care_bypasses_active_questionnaire_without_triaging(
    classifier: IntentClassifier, caplog
) -> None:
    dm, store = _make_manager(classifier)
    sid = "sess-urgent-lafora"

    dm.handle_message("Start the eligibility questionnaire", session_id=sid)
    dm.handle_message("Parent / Caregiver", session_id=sid)

    with caplog.at_level(logging.INFO):
        res = dm.handle_message(
            "my child is having a continuous seizure that wont stop and phone 9876543210",
            session_id=sid,
        )
    assert res.intent == "urgent_care"
    assert res.card["card_type"] == "urgent_care"
    assert "911" in res.reply
    assert "cannot triage or diagnose" in res.reply.lower()
    assert "9876543210" not in caplog.text

    # Urgent turn must not write health disclosures into session history
    ctx = store.get(sid)
    assert ctx is not None
    assert not any("continuous seizure" in str(m) for m in ctx.history)


def test_non_diagnostic_guard_on_diagnostic_question(
    classifier: IntentClassifier,
) -> None:
    dm, _ = _make_manager(classifier)
    res = dm.handle_message(
        "does my child have Lafora disease based on morning myoclonic jerks?",
        session_id="sess-diag-guard",
    )
    assert "cannot diagnose or rule out lafora disease" in res.reply.lower()
    assert "pediatric neurologist" in res.reply.lower()


def test_privacy_masking_helpers() -> None:
    masked = mask_sensitive_text(
        "My name is John Doe, DOB 05/12/2014, phone 859-913-0575, email parent@example.org"
    )
    assert "John Doe" not in masked
    assert "05/12/2014" not in masked
    assert "859-913-0575" not in masked
    assert "parent@example.org" not in masked
    assert redact_for_storage("sensitive symptom note", allow_store=False) == "[redacted - privacy default]"
