"""Unit and acceptance tests for Lafora Guidance intent dataset, training, and inference."""

import json
from collections import Counter

import pytest

from chatbot.app.config import ARTIFACTS_DIR, DATA_DIR
from chatbot.app.nlp.intent import INTENTS, IntentClassifier, load_intent_dataset
from chatbot.training.train_intent import train_and_evaluate


def test_intent_dataset_meets_minimum_size_and_uniqueness() -> None:
    texts, labels = load_intent_dataset(DATA_DIR / "intents.json")
    counts = Counter(labels)
    assert set(counts.keys()) == set(INTENTS)
    for intent_name in INTENTS:
        assert counts[intent_name] >= 25, f"{intent_name} has < 25 examples"

    normalized_texts = [t.strip().lower() for t in texts]
    assert len(normalized_texts) == len(set(normalized_texts)), "Duplicate examples found"


@pytest.fixture(scope="module")
def trained_classifier() -> IntentClassifier:
    bundle_path = ARTIFACTS_DIR / "intent_models.joblib"
    if not bundle_path.exists():
        train_and_evaluate(verbose=False)
    return IntentClassifier.load(ARTIFACTS_DIR)


def test_saved_eval_report_meets_accuracy_bar(trained_classifier: IntentClassifier) -> None:
    report_path = ARTIFACTS_DIR / "eval_report.json"
    assert report_path.exists()
    with report_path.open("r", encoding="utf-8") as fh:
        report = json.load(fh)

    tfidf_acc = report["tfidf_logreg_test"]["accuracy"]
    svm_acc = report["embedding_svm_test"]["accuracy"]
    cv_svm_acc = report["cross_validation_5fold"]["embedding_svm"]["mean_accuracy"]

    assert tfidf_acc >= 0.70
    assert svm_acc >= 0.85
    assert cv_svm_acc >= 0.80


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("what symptoms are linked with Lafora disease?", "symptom_info"),
        ("start the eligibility questionnaire", "start_questionnaire"),
        ("actually make it Outside US", "questionnaire_action"),
        ("skip this question", "questionnaire_action"),
        ("is the genetic testing program only in the United States?", "program_faq"),
        ("how long do results take after the saliva kit pickup?", "program_faq"),
        ("what is the email or phone for Chelsea's Hope?", "contact_program"),
        ("my child is having a continuous seizure that wont stop", "urgent_care"),
        ("thank you so much", "thanks"),
        ("bye see you later", "goodbye"),
        ("hello there", "greet"),
    ],
)
def test_acceptance_intent_predictions(
    trained_classifier: IntentClassifier, query: str, expected_intent: str
) -> None:
    pred = trained_classifier.predict(query, model_type="embedding_svm")
    assert pred.intent == expected_intent
    assert pred.confidence >= 0.45


def test_tfidf_baseline_model_works(trained_classifier: IntentClassifier) -> None:
    pred = trained_classifier.predict(
        "how long do genetic test results take after submitting the sample?",
        model_type="tfidf_logreg",
    )
    assert pred.intent == "program_faq"
    assert pred.model_used == "tfidf_logreg"


def test_urgent_care_safety_guard_bypasses_flow(
    trained_classifier: IntentClassifier,
) -> None:
    pred = trained_classifier.predict(
        "never mind my child is unresponsive and having a continuous seizure"
    )
    assert pred.intent == "urgent_care"
    assert pred.safety_override is True
    assert pred.confidence == 1.0


def test_out_of_scope_triggers_fallback_with_two_suggestions(
    trained_classifier: IntentClassifier,
) -> None:
    pred = trained_classifier.predict("what is the weather forecast and bitcoin price")
    assert pred.intent == "fallback"
    assert pred.is_low_confidence is True
    assert len(pred.suggested_intents) == 2
    assert "fallback" not in pred.suggested_intents
    assert "urgent_care" not in pred.suggested_intents
