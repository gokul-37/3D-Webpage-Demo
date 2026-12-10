"""
Training Script for MediBot Intent Classification Models.

Trains and benchmarks:
1. Baseline: TF-IDF (1,2-grams) + Logistic Regression
2. Semantic Prototype: all-MiniLM-L6-v2 Embeddings + Nearest Centroid Cosine Similarity
3. Upgraded Production Model: all-MiniLM-L6-v2 Embeddings + Calibrated SVM

Outputs 5-fold CV metrics, held-out 80/20 test accuracy, classification reports,
confusion matrices, and saves both models to ``chatbot/training/artifacts/``.

Usage:
    python -m chatbot.training.train_intent
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from chatbot.app.config import ARTIFACTS_DIR
from chatbot.app.nlp.intent import (
    INTENTS,
    CosineCentroidIntentModel,
    EmbeddingSvmIntentModel,
    IntentClassifier,
    TfidfIntentModel,
    get_embedding_model,
    load_intent_dataset,
)
from chatbot.app.nlp.preprocess import TextPreprocessor
from chatbot.training.evaluate import (
    cross_validate_models,
    evaluate_predictions,
    run_probe_examples,
)


def train_and_evaluate(
    dataset_path: Path | None = None,
    artifacts_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Train baseline and upgraded intent models, evaluate, and persist artifacts."""
    target_artifacts = artifacts_dir or ARTIFACTS_DIR
    target_artifacts.mkdir(parents=True, exist_ok=True)

    raw_texts, labels = load_intent_dataset(dataset_path)
    counts = Counter(labels)

    preprocessor = TextPreprocessor()
    preprocessed = [preprocessor.preprocess(t) for t in raw_texts]
    lemma_texts = [p.lemma_text for p in preprocessed]
    corrected_texts = [p.corrected_text for p in preprocessed]

    encoder = get_embedding_model()
    embeddings: np.ndarray = encoder.encode(
        corrected_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    indices = np.arange(len(raw_texts))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=labels,
        random_state=42,
    )

    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]

    # 1. Baseline: TF-IDF + Logistic Regression
    tfidf_eval_model = TfidfIntentModel().fit(
        [lemma_texts[i] for i in train_idx], y_train
    )
    tfidf_preds = tfidf_eval_model.predict([lemma_texts[i] for i in test_idx])
    tfidf_eval = evaluate_predictions(
        y_test, tfidf_preds, INTENTS, "Baseline: TF-IDF + Logistic Regression"
    )

    # 2. Semantic Prototype: Sentence Embeddings + Cosine Similarity
    centroid_eval_model = CosineCentroidIntentModel().fit(
        embeddings[train_idx], y_train
    )
    centroid_preds = centroid_eval_model.predict(embeddings[test_idx])
    centroid_eval = evaluate_predictions(
        y_test,
        centroid_preds,
        INTENTS,
        "Prototype: all-MiniLM-L6-v2 + Cosine Centroid",
    )

    # 3. Upgraded Production: Sentence Embeddings + Calibrated SVM
    svm_eval_model = EmbeddingSvmIntentModel().fit(embeddings[train_idx], y_train)
    svm_preds = svm_eval_model.predict(embeddings[test_idx])
    svm_eval = evaluate_predictions(
        y_test, svm_preds, INTENTS, "Upgraded: all-MiniLM-L6-v2 + Calibrated SVM"
    )

    # 4. 5-Fold Stratified Cross-Validation on full dataset
    cv_summary = cross_validate_models(
        lemma_texts, corrected_texts, embeddings, labels, n_splits=5
    )

    # 5. Refit production models on 100% of curated dataset before persisting
    final_tfidf = TfidfIntentModel().fit(lemma_texts, labels)
    final_embedding_svm = EmbeddingSvmIntentModel().fit(embeddings, labels)
    classifier = IntentClassifier(
        preprocessor=preprocessor,
        tfidf_model=final_tfidf,
        embedding_svm_model=final_embedding_svm,
    )
    model_path = classifier.save(target_artifacts)

    probes = run_probe_examples(classifier)
    report = {
        "dataset_size": len(raw_texts),
        "test_split_size": len(test_idx),
        "intent_distribution": dict(sorted(counts.items())),
        "cross_validation_5fold": cv_summary,
        "tfidf_logreg_test": tfidf_eval,
        "embedding_cosine_test": centroid_eval,
        "embedding_svm_test": svm_eval,
        "saved_model_path": str(model_path),
        "diagnostic_probes": probes,
    }

    report_path = target_artifacts / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    if verbose:
        print("=" * 76)
        print("MediBot Intent Classifier Training & Comparative Evaluation")
        print("=" * 76)
        print(f"Total Examples: {len(raw_texts)} | Train: {len(train_idx)} | Test: {len(test_idx)}")
        print("Examples per Intent:", dict(sorted(counts.items())))
        print("\n5-Fold Stratified Cross-Validation Accuracy:")
        for key, val in cv_summary.items():
            print(f"  - {key:<20}: {val['mean_accuracy']*100:.2f}% (+/- {val['std_accuracy']*100:.2f}%)")

        for block in (tfidf_eval, centroid_eval, svm_eval):
            print("\n" + "-" * 76)
            print(
                f"{block['model_name']}\n"
                f"Accuracy: {block['accuracy']*100:.2f}% | "
                f"Macro F1: {block['macro_f1']:.4f} | "
                f"Weighted F1: {block['weighted_f1']:.4f}"
            )
            print("-" * 76)
            print(block["classification_report_text"])
            print("Confusion Matrix:")
            print(block["confusion_matrix_text"])

        print("\nSaved model bundle:", model_path)
        print("Saved evaluation report:", report_path)

    return report


if __name__ == "__main__":
    train_and_evaluate(verbose=True)
