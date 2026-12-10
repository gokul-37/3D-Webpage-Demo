"""Unit tests for ResponseComposer, ProgramPolicyEngine neutrality, and DialogueManager FAQ wiring."""

import random

import fakeredis
import pytest

from chatbot.app.config import ARTIFACTS_DIR
from chatbot.app.nlp.composer import ResponseComposer
from chatbot.app.nlp.dialogue import DialogueManager, DialogueState
from chatbot.app.nlp.entities import EntityExtractor
from chatbot.app.nlp.intent import IntentClassifier
from chatbot.app.nlp.retrieval import HybridFAQRetriever
from chatbot.app.services.program_policy import ProgramPolicyEngine
from chatbot.app.services.session_store import SessionStore
from chatbot.training.train_intent import train_and_evaluate


def test_policy_engine_stays_neutral_unless_explicit_criteria_supplied() -> None:
    engine = ProgramPolicyEngine()
    assert engine.clinical_criteria_supplied is False

    us_answers = {
        "respondent_role": "Parent / Caregiver",
        "us_resident": "Yes (United States)",
        "symptom_focus": "Pediatric seizures / myoclonic jerks",
        "symptom_progression": "Yes",
        "prior_genetic_testing": "No",
    }
    res = engine.evaluate(us_answers)
    assert res.outcome_code == "discuss_with_clinician"
    assert "warrant discussing genetic testing with a qualified clinician" in res.outcome_text.lower()
    assert "confirmed eligible" not in res.outcome_text.lower()
    assert "diagnosed" not in res.outcome_text.lower()

    outside_answers = dict(us_answers, us_resident="No (Outside US)")
    out_res = engine.evaluate(outside_answers)
    assert out_res.outcome_code == "outside_stated_region"
    assert "may not fit" in out_res.outcome_text.lower()


def test_policy_engine_supports_explicit_custom_rules_when_enabled() -> None:
    custom_policy = ProgramPolicyEngine(
        policy_data={
            "clinical_criteria_supplied": True,
            "questions": [
                {
                    "id": "us_resident",
                    "prompt": "US?",
                    "field_label": "Residence",
                    "options": ["Yes (United States)", "No (Outside US)"],
                },
                {
                    "id": "prior_genetic_testing",
                    "prompt": "Prior testing?",
                    "field_label": "Prior",
                    "options": ["No", "Yes"],
                },
            ],
            "explicit_policy_rules": [
                {"question_id": "us_resident", "accepted_values": ["Yes (United States)"]},
                {"question_id": "prior_genetic_testing", "accepted_values": ["No"]},
            ],
            "outcomes": {
                "discuss_clinician_unconfirmed": "Rule criteria matched; staff review still required.",
                "outside_us": "Does not match configured rules; contact staff to confirm.",
            },
        }
    )
    matched = custom_policy.evaluate({"us_resident": "Yes (United States)", "prior_genetic_testing": "No"})
    assert matched.outcome_code == "policy_rules_matched_pending_staff"
    mismatch = custom_policy.evaluate({"us_resident": "Yes (United States)", "prior_genetic_testing": "Yes"})
    assert mismatch.outcome_code == "policy_mismatch"


def test_composer_non_diagnostic_and_outcome_card() -> None:
    policy = ProgramPolicyEngine()
    composer = ResponseComposer(policy_engine=policy, rng=random.Random(7))

    greeting_variants = {
        ResponseComposer(policy_engine=policy, rng=random.Random(s)).compose_greeting()
        for s in range(10)
    }
    assert len(greeting_variants) >= 2
    assert all("lafora" in txt.lower() for txt in greeting_variants)

    diag_reply = composer.compose_symptom_info(asks_for_diagnosis=True)
    assert "cannot diagnose or rule out lafora disease" in diag_reply.lower()

    answers = {
        "respondent_role": "Parent / Caregiver",
        "us_resident": "Yes (United States)",
        "symptom_focus": "Pediatric seizures / myoclonic jerks",
        "symptom_progression": "Yes",
        "prior_genetic_testing": "No",
    }
    eval_res = policy.evaluate(answers)
    md, card = composer.compose_guidance_outcome(answers, eval_res)
    assert "6 to 8 weeks" in md
    assert "saliva" in md.lower()
    assert "does not diagnose or rule out lafora disease" in md.lower()
    assert card["card_type"] == "guidance_outcome"
    assert card["clinical_criteria_supplied"] is False


@pytest.fixture(scope="module")
def dialogue_manager() -> DialogueManager:
    if not (ARTIFACTS_DIR / "intent_models.joblib").exists():
        train_and_evaluate(verbose=False)
    clf = IntentClassifier.load(ARTIFACTS_DIR)
    policy = ProgramPolicyEngine()
    store = SessionStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    retriever = HybridFAQRetriever(preprocessor=clf.preprocessor)
    extractor = EntityExtractor(policy_engine=policy, preprocessor=clf.preprocessor)
    return DialogueManager(
        intent_classifier=clf,
        entity_extractor=extractor,
        policy_engine=policy,
        session_store=store,
        faq_retriever=retriever,
        response_composer=ResponseComposer(policy_engine=policy, rng=random.Random(42)),
    )


def test_faq_query_returns_verified_turnaround_and_confidence(
    dialogue_manager: DialogueManager,
) -> None:
    res = dialogue_manager.handle_message(
        "how long do genetic test results take after submitting the sample?",
        session_id="sess-faq-lafora",
    )
    assert res.intent == "program_faq"
    assert res.faq_result is not None
    assert res.faq_result["above_threshold"] is True
    assert "6 to 8 weeks" in res.reply
    assert "confidence" in res.reply.lower()
