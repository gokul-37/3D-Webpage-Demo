"""
Evaluation & Reporting Utilities for MediBot Intent Classifiers.

Generates accuracy, macro/weighted F1, per-intent precision/recall/F1,
formatted confusion matrices, and live diagnostic probe results. Can be
imported by ``train_intent.py`` or run standalone against saved artifacts:

    python -m chatbot.training.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

from chatbot.app.config import ARTIFACTS_DIR
from chatbot.app.nlp.intent import (
    INTENTS,
    CosineCentroidIntentModel,
    EmbeddingSvmIntentModel,
    IntentClassifier,
    TfidfIntentModel,
    load_intent_dataset,
)
from chatbot.app.nlp.preprocess import TextPreprocessor


SHORT_LABELS: dict[str, str] = {
    "greet": "grt",
    "symptom_info": "sym",
    "start_questionnaire": "qst",
    "questionnaire_action": "act",
    "program_faq": "faq",
    "contact_program": "cnt",
    "urgent_care": "urg",
    "thanks": "thx",
    "goodbye": "bye",
    "fallback": "fbk",
}


def format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    """Render an aligned ASCII confusion matrix table with compact column codes."""
    codes = [SHORT_LABELS.get(lbl, lbl[:3]) for lbl in labels]
    col_w = 5
    axis_label = "actual \\ pred"
    header = f"{axis_label:<20} " + " ".join(f"{c:>{col_w}}" for c in codes)
    sep = "-" * len(header)
    lines = [header, sep]
    for idx, lbl in enumerate(labels):
        row_vals = " ".join(f"{int(val):>{col_w}}" for val in cm[idx])
        lines.append(f"{lbl:<20} {row_vals}")
    return "\n".join(lines)


def evaluate_predictions(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    model_name: str,
) -> dict[str, Any]:
    """Compute accuracy, F1 scores, per-class metrics, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm_text = format_confusion_matrix(cm, labels)

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_text": cm_text,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def cross_validate_models(
    lemma_texts: list[str],
    corrected_texts: list[str],
    embeddings: np.ndarray,
    labels: list[str],
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    """Run stratified k-fold cross-validation across all three architectures."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_arr = np.array(labels)

    scores: dict[str, list[float]] = {
        "tfidf_logreg": [],
        "embedding_cosine": [],
        "embedding_svm": [],
    }

    for train_idx, test_idx in skf.split(embeddings, y_arr):
        y_train = y_arr[train_idx].tolist()
        y_test = y_arr[test_idx].tolist()

        x_train_lemma = [lemma_texts[i] for i in train_idx]
        x_test_lemma = [lemma_texts[i] for i in test_idx]
        tfidf = TfidfIntentModel().fit(x_train_lemma, y_train)
        scores["tfidf_logreg"].append(accuracy_score(y_test, tfidf.predict(x_test_lemma)))

        emb_train = embeddings[train_idx]
        emb_test = embeddings[test_idx]

        centroid = CosineCentroidIntentModel().fit(emb_train, y_train)
        scores["embedding_cosine"].append(accuracy_score(y_test, centroid.predict(emb_test)))

        svm = EmbeddingSvmIntentModel().fit(emb_train, y_train)
        scores["embedding_svm"].append(accuracy_score(y_test, svm.predict(emb_test)))

    return {
        name: {
            "mean_accuracy": round(float(np.mean(vals)), 4),
            "std_accuracy": round(float(np.std(vals)), 4),
        }
        for name, vals in scores.items()
    }


def run_probe_examples(classifier: IntentClassifier) -> list[dict[str, Any]]:
    """Run qualitative sanity probes covering Lafora symptoms, typos, program FAQs, and urgent safety."""
    probes = [
        "what symptoms are associated with Lafora disease?",
        "start the eligibility questionnaire for my child",
        "actually change my US residence answer to No",
        "is the genetic testing program available outside the United States?",
        "how long does it take to get results after the saliva kit pickup?",
        "what is the email or phone number for Chelsea's Hope?",
        "my child is having a continuous seizure that wont stop",
        "can you explain EPM2A symtoms and myoclonc epilespy",
        "skip this question please",
        "thank you so much for your help",
        "bye have a nice day",
        "what is the weather in tokyo tomorrow",
    ]
    results = []
    for query in probes:
        pred = classifier.predict(query, model_type="embedding_svm")
        results.append(
            {
                "query": query,
                "corrected": pred.corrected_text,
                "intent": pred.intent,
                "raw_intent": pred.raw_intent,
                "confidence": pred.confidence,
                "cosine_similarity": pred.cosine_similarity,
                "safety_override": pred.safety_override,
                "corrections": pred.corrections,
                "suggested_intents": pred.suggested_intents,
            }
        )
    return results


def print_saved_evaluation_report(artifacts_dir: Path | None = None) -> None:
    """Load and display the saved evaluation JSON report and live probes."""
    target_dir = artifacts_dir or ARTIFACTS_DIR
    report_path = target_dir / "eval_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at {report_path}. "
            "Run `python -m chatbot.training.train_intent` first."
        )
    with report_path.open("r", encoding="utf-8") as fh:
        report = json.load(fh)

    print("=" * 72)
    print("MediBot Intent Classification Evaluation Report")
    print("=" * 72)
    print(f"Dataset size: {report['dataset_size']} examples across {len(INTENTS)} intents")
    print("\n5-Fold Stratified Cross-Validation Accuracy:")
    for model_key, stats in report["cross_validation_5fold"].items():
        print(
            f"  - {model_key:<20}: {stats['mean_accuracy']*100:.2f}% "
            f"(+/- {stats['std_accuracy']*100:.2f}%)"
        )

    for key in ("tfidf_logreg_test", "embedding_cosine_test", "embedding_svm_test"):
        block = report[key]
        print("\n" + "-" * 72)
        print(
            f"{block['model_name']} | Hold-out Accuracy: {block['accuracy']*100:.2f}% | "
            f"Macro F1: {block['macro_f1']:.4f}"
        )
        print("-" * 72)
        print(block["confusion_matrix_text"])

    classifier = IntentClassifier.load(target_dir)
    print("\n" + "=" * 72)
    print("Live Diagnostic Probes (Embedding + SVM + Preprocessor)")
    print("=" * 72)
    for row in run_probe_examples(classifier):
        corr = f" | typos fixed: {row['corrections']}" if row["corrections"] else ""
        print(
            f"Q: {row['query']!r}\n"
            f"   -> intent={row['intent']} (conf={row['confidence']:.3f}, "
            f"cos={row['cosine_similarity']:.3f}, guard={row['safety_override']}){corr}"
        )


if __name__ == "__main__":
    print_saved_evaluation_report()
