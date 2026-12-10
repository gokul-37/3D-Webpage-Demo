"""
Intent Classification Module for MediBot (Classical ML + Dense Embeddings).

Theory & Comparative Architecture
---------------------------------
Intent classification maps an incoming user utterance into one of 10 discrete
Lafora guidance and eligibility-navigation intents:
    ``greet``, ``symptom_info``, ``start_questionnaire``,
    ``questionnaire_action``, ``program_faq``, ``contact_program``,
    ``urgent_care``, ``thanks``, ``goodbye``, ``fallback``.

We implement and compare three progressively stronger non-LLM architectures:

1. **Baseline — TF-IDF + Logistic Regression**:
   Converts lemmatized tokens and bigrams into sparse weighted vectors using
   Term Frequency–Inverse Document Frequency:
       tfidf(t, d) = (1 + log(tf(t, d))) * log((1 + N) / (1 + df(t)) + 1)
   and fits a multinomial Logistic Regression classifier with L2 regularization.
   *Limitation*: Lexical sparsity — unseen synonyms (e.g., "cardiac physician"
   vs. "heart doctor") share zero TF-IDF overlap.

2. **Semantic Prototype — Sentence Embeddings + Cosine Similarity**:
   Encodes each utterance into a 384-dimensional dense vector using
   ``all-MiniLM-L6-v2`` (a distilled Siamese BERT encoder trained via
   contrastive learning on 1B+ sentence pairs). Vectors are L2-normalized so
   inner product equals cosine similarity:
       cos(u, v) = (u . v) / (||u|| * ||v||)
   Each intent is represented by its normalized class centroid; predictions
   rank classes by cosine similarity.

3. **Upgraded Production Model — Sentence Embeddings + Calibrated SVM**:
   Trains a Support Vector Machine (SVM) with probability calibration (Platt
   scaling) over the 384-dimensional dense embeddings. SVMs maximize the
   geometric margin between intent clusters in continuous semantic space,
   handling subtle boundaries (e.g., ``book_appointment`` vs. ``check_availability``
   vs. ``reschedule``) much better than single-centroid nearest-neighbor matching.

Confidence Calibration & Safe Fallback
--------------------------------------
If the top predicted intent probability falls below ``confidence_threshold``
(or if the model predicts ``fallback``), the classifier surfaces the top-2
actionable candidate intents so the dialogue manager can offer quick-reply
clarification chips rather than guessing silently. Critical emergency keywords
bypass statistical ambiguity via a deterministic safety guardrail.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from chatbot.app.config import ARTIFACTS_DIR, DATA_DIR, settings
from chatbot.app.nlp.preprocess import PreprocessedText, TextPreprocessor


INTENTS: list[str] = [
    "greet",
    "symptom_info",
    "start_questionnaire",
    "questionnaire_action",
    "program_faq",
    "contact_program",
    "urgent_care",
    "thanks",
    "goodbye",
    "fallback",
]

INTENT_DISPLAY_LABELS: dict[str, str] = {
    "greet": "Greeting",
    "symptom_info": "Lafora disease & symptom overview",
    "start_questionnaire": "Start guidance questionnaire",
    "questionnaire_action": "Update or navigate questionnaire",
    "program_faq": "No-cost testing, kit & timeline FAQs",
    "contact_program": "Contact program or clinician",
    "urgent_care": "Urgent / emergency medical care",
    "thanks": "Thanks",
    "goodbye": "Goodbye",
    "fallback": "Clarify request",
}


@dataclass
class IntentPrediction:
    """Full classification output including explainability metadata for viva/UI."""

    intent: str
    raw_intent: str
    confidence: float
    cosine_similarity: float
    model_used: str
    is_low_confidence: bool
    safety_override: bool
    top_candidates: list[tuple[str, float]] = field(default_factory=list)
    suggested_intents: list[str] = field(default_factory=list)
    normalized_text: str = ""
    corrected_text: str = ""
    corrections: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction for API responses and logging."""
        return asdict(self)


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = settings.embedding_model_name,
) -> SentenceTransformer:
    """
    Load and cache the SentenceTransformer encoder.

    Prefers the local HuggingFace cache (``local_files_only=True``) to avoid
    network latency/lock stalls when the model is already cached, falling back
    to downloading on first run if absent locally.
    """
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


def load_intent_dataset(dataset_path: Path | None = None) -> tuple[list[str], list[str]]:
    """Load texts and intent labels from ``chatbot/data/intents.json``."""
    path = dataset_path or (DATA_DIR / "intents.json")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    texts = [row["text"] for row in payload["data"]]
    labels = [row["intent"] for row in payload["data"]]
    return texts, labels


class TfidfIntentModel:
    """Baseline classifier: TF-IDF (1,2)-grams + Multinomial Logistic Regression."""

    def __init__(self, random_state: int = 42) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                        lowercase=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        C=3.0,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.classes_: list[str] = []

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfIntentModel":
        """Train TF-IDF + Logistic Regression on preprocessed lemma strings."""
        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return class probability matrix of shape (n_samples, n_classes)."""
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: list[str]) -> list[str]:
        """Return argmax intent labels."""
        return list(self.pipeline.predict(texts))


class CosineCentroidIntentModel:
    """Prototype semantic classifier using L2-normalized embedding centroids."""

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.centroids_: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray, labels: list[str]) -> "CosineCentroidIntentModel":
        """Compute L2-normalized class centroids from training embeddings."""
        unique_classes = sorted(set(labels))
        label_arr = np.array(labels)
        centroids = []
        for cls in unique_classes:
            cls_emb = embeddings[label_arr == cls]
            mean_vec = cls_emb.mean(axis=0)
            norm = np.linalg.norm(mean_vec)
            centroids.append(mean_vec / norm if norm > 0 else mean_vec)
        self.classes_ = unique_classes
        self.centroids_ = np.vstack(centroids)
        return self

    def predict_similarities(self, embeddings: np.ndarray) -> np.ndarray:
        """Return cosine similarity matrix in [-1, 1] of shape (n_samples, n_classes)."""
        if self.centroids_ is None:
            raise RuntimeError("CosineCentroidIntentModel is not fitted.")
        return embeddings @ self.centroids_.T

    def predict(self, embeddings: np.ndarray) -> list[str]:
        """Return nearest-centroid class labels."""
        sims = self.predict_similarities(embeddings)
        idx = np.argmax(sims, axis=1)
        return [self.classes_[i] for i in idx]


class EmbeddingSvmIntentModel:
    """
    Upgraded semantic intent model: SentenceTransformer embeddings + SVM
    (with probability calibration) paired with class-centroid cosine similarity.
    """

    def __init__(self, kernel: str = "rbf", c_value: float = 4.0, random_state: int = 42) -> None:
        self.svm = SVC(
            kernel=kernel,
            C=c_value,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        )
        self.centroid_model = CosineCentroidIntentModel()
        self.classes_: list[str] = []

    def fit(self, embeddings: np.ndarray, labels: list[str]) -> "EmbeddingSvmIntentModel":
        """Fit both the SVM hyperplane classifier and class centroids."""
        self.svm.fit(embeddings, labels)
        self.centroid_model.fit(embeddings, labels)
        self.classes_ = list(self.svm.classes_)
        return self

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """Return calibrated SVM class probabilities."""
        return self.svm.predict_proba(embeddings)

    def predict_cosine(self, embeddings: np.ndarray) -> np.ndarray:
        """Return cosine similarity to each class centroid."""
        return self.centroid_model.predict_similarities(embeddings)

    def predict(self, embeddings: np.ndarray) -> list[str]:
        """Return predicted intent labels from the SVM classifier."""
        return list(self.svm.predict(embeddings))


class IntentClassifier:
    """
    End-to-end MediBot intent classifier wrapping preprocessing, dual model
    inference (upgraded Embedding+SVM default or TF-IDF baseline), cosine
    diagnostic scores, confidence thresholding, and emergency safety overrides.
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor | None = None,
        tfidf_model: TfidfIntentModel | None = None,
        embedding_svm_model: EmbeddingSvmIntentModel | None = None,
        embedding_model_name: str = settings.embedding_model_name,
        confidence_threshold: float = settings.intent_confidence_threshold,
    ) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        self.tfidf_model = tfidf_model
        self.embedding_svm_model = embedding_svm_model
        self.embedding_model_name = embedding_model_name
        self.confidence_threshold = confidence_threshold

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode utterances into L2-normalized 384-d semantic vectors."""
        encoder = get_embedding_model(self.embedding_model_name)
        return encoder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _has_emergency_keyword(self, normalized_text: str, corrected_text: str) -> bool:
        """Check whether critical urgent-care red-flag keywords appear at word boundaries."""
        combined = f"{normalized_text} {corrected_text}"
        keywords = getattr(
            self.preprocessor,
            "urgent_care_keywords",
            getattr(self.preprocessor, "emergency_keywords", []),
        )
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", combined):
                return True
        return False

    def predict(
        self,
        text: str,
        model_type: str = "embedding_svm",
        apply_safety_override: bool = True,
    ) -> IntentPrediction:
        """
        Classify a single user utterance and return full explainability metadata.

        Parameters
        ----------
        text:
            Raw user message.
        model_type:
            ``"embedding_svm"`` (upgraded default) or ``"tfidf_logreg"`` (baseline).
        apply_safety_override:
            If True, life-threatening emergency keywords immediately classify as
            ``emergency`` regardless of statistical confidence.
        """
        prep: PreprocessedText = self.preprocessor.preprocess(text)
        correction_dicts = [
            {"original": c.original, "corrected": c.corrected, "score": c.score}
            for c in prep.corrections
        ]

        if not prep.corrected_text:
            return IntentPrediction(
                intent="fallback",
                raw_intent="fallback",
                confidence=0.0,
                cosine_similarity=0.0,
                model_used=model_type,
                is_low_confidence=True,
                safety_override=False,
                top_candidates=[],
                suggested_intents=["symptom_info", "start_questionnaire"],
                normalized_text=prep.normalized_text,
                corrected_text=prep.corrected_text,
                corrections=correction_dicts,
            )

        if apply_safety_override and self._has_emergency_keyword(
            prep.normalized_text, prep.corrected_text
        ):
            return IntentPrediction(
                intent="urgent_care",
                raw_intent="urgent_care",
                confidence=1.0,
                cosine_similarity=1.0,
                model_used=f"{model_type}+safety_guard",
                is_low_confidence=False,
                safety_override=True,
                top_candidates=[("urgent_care", 1.0)],
                suggested_intents=[],
                normalized_text=prep.normalized_text,
                corrected_text=prep.corrected_text,
                corrections=correction_dicts,
            )

        if model_type == "tfidf_logreg":
            if self.tfidf_model is None:
                raise RuntimeError("TF-IDF baseline model is not loaded.")
            probs = self.tfidf_model.predict_proba([prep.lemma_text])[0]
            classes = self.tfidf_model.classes_
            cos_sim = 0.0
        elif model_type == "embedding_svm":
            if self.embedding_svm_model is None:
                raise RuntimeError("Embedding+SVM model is not loaded.")
            emb = self.encode([prep.corrected_text])
            probs = self.embedding_svm_model.predict_proba(emb)[0]
            classes = self.embedding_svm_model.classes_
            cos_matrix = self.embedding_svm_model.predict_cosine(emb)[0]
            cos_by_class = dict(zip(self.embedding_svm_model.centroid_model.classes_, cos_matrix))
            best_idx = int(np.argmax(probs))
            cos_sim = float(cos_by_class.get(classes[best_idx], 0.0))
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        ranked = sorted(
            zip(classes, probs.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        raw_intent, raw_conf = ranked[0]
        top_candidates = [(lbl, round(float(score), 4)) for lbl, score in ranked[:3]]

        is_low_confidence = (
            raw_conf < self.confidence_threshold or raw_intent == "fallback"
        )
        final_intent = "fallback" if is_low_confidence else raw_intent

        suggested_intents: list[str] = []
        if is_low_confidence:
            suggested_intents = [
                lbl for lbl, _ in ranked if lbl not in {"fallback", "urgent_care"}
            ][:2]

        return IntentPrediction(
            intent=final_intent,
            raw_intent=raw_intent,
            confidence=round(float(raw_conf), 4),
            cosine_similarity=round(float(cos_sim), 4),
            model_used=model_type,
            is_low_confidence=is_low_confidence,
            safety_override=False,
            top_candidates=top_candidates,
            suggested_intents=suggested_intents,
            normalized_text=prep.normalized_text,
            corrected_text=prep.corrected_text,
            corrections=correction_dicts,
        )

    def save(self, artifacts_dir: Path | None = None) -> Path:
        """Persist trained models and metadata to ``training/artifacts``."""
        target_dir = artifacts_dir or ARTIFACTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "tfidf_model": self.tfidf_model,
            "embedding_svm_model": self.embedding_svm_model,
            "embedding_model_name": self.embedding_model_name,
            "confidence_threshold": self.confidence_threshold,
            "intents": INTENTS,
        }
        out_path = target_dir / "intent_models.joblib"
        joblib.dump(bundle, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        artifacts_dir: Path | None = None,
        preprocessor: TextPreprocessor | None = None,
    ) -> "IntentClassifier":
        """Load trained TF-IDF and Embedding+SVM models from disk."""
        target_dir = artifacts_dir or ARTIFACTS_DIR
        bundle_path = target_dir / "intent_models.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Trained intent model not found at {bundle_path}. "
                "Run `python -m chatbot.training.train_intent` first."
            )
        bundle = joblib.load(bundle_path)
        return cls(
            preprocessor=preprocessor or TextPreprocessor(),
            tfidf_model=bundle["tfidf_model"],
            embedding_svm_model=bundle["embedding_svm_model"],
            embedding_model_name=bundle.get(
                "embedding_model_name", settings.embedding_model_name
            ),
            confidence_threshold=bundle.get(
                "confidence_threshold", settings.intent_confidence_threshold
            ),
        )
