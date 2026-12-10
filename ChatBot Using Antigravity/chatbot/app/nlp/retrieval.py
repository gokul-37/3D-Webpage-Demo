"""
Hybrid Retrieval Module (BM25 + Dense Embeddings + Reciprocal Rank Fusion).

Theory & IR Architecture
------------------------
FAQ/knowledge-base retrieval without generative hallucination requires matching
both exact hospital terminology (e.g., ``Aadhaar``, ``OPD``, ``UPI``, ``ICU``)
and paraphrased user questions (e.g., ``"what papers should I carry?"`` vs.
``"what documents do I need to bring?"``). Neither sparse lexical matching nor
dense semantic vectors alone is optimal on all queries, so MediBot implements a
two-stage **Hybrid Retrieval + Reciprocal Rank Fusion (RRF)** pipeline:

1. **Sparse Lexical Retriever (Okapi BM25)**:
   Tokenizes preprocessed content lemmas (post-spell-correction and spaCy
   lemmatization) and scores each FAQ document using BM25Okapi:
       BM25(q, d) = sum_{t in q} IDF(t) * (f(t,d)*(k1+1)) / (f(t,d) + k1*(1 - b + b*|d|/avgdl))
   BM25 rewards rare keyword overlap and saturates repeated term frequencies.

2. **Dense Semantic Retriever (all-MiniLM-L6-v2 Cosine Similarity)**:
   Encodes each FAQ entry (question + keywords + answer summary) and the user
   query into L2-normalized 384-dimensional vectors. Cosine similarity captures
   paraphrases and conceptual matches even with zero lexical token overlap.

3. **Reciprocal Rank Fusion (RRF)**:
   Because BM25 scores (unbounded positive reals) and cosine similarities
   ([-1, 1]) lie on incompatible scales, RRF fuses the ranked lists purely by
   position (Cormack et al., 2009):
       RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_dense(d))    (k = 60)

4. **Confidence Calibration & Threshold Gating**:
   RRF alone always assigns rank 1 to some document even for off-topic queries.
   Therefore, final retrieval confidence combines dense cosine similarity,
   saturating BM25 strength, and normalized RRF rank agreement, and only returns
   an answer when both the composite confidence exceeds ``confidence_threshold``
   and at least one retriever shows meaningful relevance. Otherwise, the module
   explicitly triggers a safe fallback.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from chatbot.app.config import DATA_DIR, settings
from chatbot.app.nlp.intent import get_embedding_model
from chatbot.app.nlp.preprocess import TextPreprocessor


@dataclass
class FAQDocument:
    """Single FAQ knowledge-base item."""

    id: str
    category: str
    question: str
    answer: str
    keywords: list[str] = field(default_factory=list)


@dataclass
class RetrievalCandidate:
    """Per-document scoring breakdown for explainability and viva inspection."""

    faq_id: str
    category: str
    question: str
    answer: str
    bm25_score: float
    bm25_rank: int
    cosine_similarity: float
    dense_rank: int
    rrf_score: float
    confidence: float


@dataclass
class FAQRetrievalResult:
    """Output of hybrid FAQ retrieval with threshold decision and provenance."""

    query: str
    above_threshold: bool
    confidence: float
    threshold: float
    best_match: RetrievalCandidate | None
    top_candidates: list[RetrievalCandidate] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridFAQRetriever:
    """
    RAG-style hybrid retriever (without hallucinated generation) fusing BM25
    lexical search and SentenceTransformer semantic similarity via RRF.
    """

    def __init__(
        self,
        faq_path: Path | None = None,
        preprocessor: TextPreprocessor | None = None,
        embedding_model_name: str = settings.embedding_model_name,
        confidence_threshold: float = settings.faq_confidence_threshold,
        rrf_k: int = 60,
    ) -> None:
        self.faq_path = faq_path or (DATA_DIR / "faq.json")
        self.preprocessor = preprocessor or TextPreprocessor()
        self.embedding_model_name = embedding_model_name
        self.confidence_threshold = confidence_threshold
        self.rrf_k = rrf_k

        self.documents: list[FAQDocument] = self._load_faqs(self.faq_path)
        self._bm25_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._doc_embeddings: np.ndarray | None = None
        self._build_indices()

    @staticmethod
    def _load_faqs(path: Path) -> list[FAQDocument]:
        with path.open("r", encoding="utf-8") as fh:
            rows = json.load(fh)
        return [FAQDocument(**row) for row in rows]

    def _build_indices(self) -> None:
        """Build sparse BM25 inverted index and dense L2-normalized vector index."""
        if not self.documents:
            raise ValueError("FAQ knowledge base is empty.")

        corpus_texts: list[str] = []
        tokenized_docs: list[list[str]] = []
        for doc in self.documents:
            # Index question + keywords + answer for comprehensive lexical & semantic recall
            combined = f"{doc.question} {' '.join(doc.keywords)} {doc.answer}"
            prep = self.preprocessor.preprocess(combined)
            tokens = prep.content_lemmas or prep.lemmas
            tokenized_docs.append(tokens)
            corpus_texts.append(f"{doc.question} ({', '.join(doc.keywords)}). {doc.answer}")

        self._bm25_corpus = tokenized_docs
        self._bm25 = BM25Okapi(tokenized_docs)

        encoder = get_embedding_model(self.embedding_model_name)
        self._doc_embeddings = encoder.encode(
            corpus_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve(self, query: str, top_k: int = 3) -> FAQRetrievalResult:
        """
        Retrieve ranked FAQ answers using BM25 + Cosine Similarity + RRF.

        Returns ``above_threshold=False`` when the query is out-of-domain or
        confidence falls below ``self.confidence_threshold``.
        """
        if not query or not query.strip():
            return FAQRetrievalResult(
                query=query,
                above_threshold=False,
                confidence=0.0,
                threshold=self.confidence_threshold,
                best_match=None,
                top_candidates=[],
            )

        assert self._bm25 is not None and self._doc_embeddings is not None

        prep = self.preprocessor.preprocess(query)
        q_tokens = prep.content_lemmas or prep.lemmas

        bm25_scores = np.array(self._bm25.get_scores(q_tokens), dtype=float)
        encoder = get_embedding_model(self.embedding_model_name)
        q_emb = encoder.encode(
            [prep.corrected_text or query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense_scores = self._doc_embeddings @ q_emb

        # Compute 1-based ranks for BM25 (break ties deterministically) and Dense Cosine
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        dense_order = np.argsort(-dense_scores, kind="mergesort")

        bm25_ranks = np.empty(len(self.documents), dtype=int)
        dense_ranks = np.empty(len(self.documents), dtype=int)
        for rank_idx, doc_idx in enumerate(bm25_order, start=1):
            bm25_ranks[doc_idx] = rank_idx
        for rank_idx, doc_idx in enumerate(dense_order, start=1):
            dense_ranks[doc_idx] = rank_idx

        max_possible_rrf = 2.0 / (self.rrf_k + 1.0)
        candidates: list[RetrievalCandidate] = []

        for idx, doc in enumerate(self.documents):
            bm25_raw = float(bm25_scores[idx])
            cos_raw = float(dense_scores[idx])
            r_bm25 = int(bm25_ranks[idx])
            r_dense = int(dense_ranks[idx])

            # When BM25 has zero lexical overlap, penalize BM25 RRF contribution
            # so irrelevant docs don't receive an inflated rank-only fusion score.
            bm25_rrf = (1.0 / (self.rrf_k + r_bm25)) if bm25_raw > 0 else 0.0
            dense_rrf = 1.0 / (self.rrf_k + r_dense)
            rrf_score = bm25_rrf + dense_rrf

            dense_signal = max(0.0, cos_raw)
            bm25_signal = (bm25_raw / (bm25_raw + 2.5)) if bm25_raw > 0 else 0.0
            rrf_norm = rrf_score / max_possible_rrf

            # Calibrated retrieval confidence combining semantic similarity, lexical strength & RRF agreement
            confidence = 0.58 * dense_signal + 0.22 * bm25_signal + 0.20 * rrf_norm
            candidates.append(
                RetrievalCandidate(
                    faq_id=doc.id,
                    category=doc.category,
                    question=doc.question,
                    answer=doc.answer,
                    bm25_score=round(bm25_raw, 4),
                    bm25_rank=r_bm25,
                    cosine_similarity=round(cos_raw, 4),
                    dense_rank=r_dense,
                    rrf_score=round(rrf_score, 6),
                    confidence=round(float(confidence), 4),
                )
            )

        candidates.sort(key=lambda c: (c.rrf_score, c.cosine_similarity), reverse=True)
        best = candidates[0]

        # Guard against single-word BM25 false positives (e.g. "price" in "bitcoin price")
        # when dense semantic similarity confirms the query is off-domain.
        has_signal = (best.cosine_similarity >= 0.34) or (
            best.cosine_similarity >= 0.25 and best.bm25_score >= 2.0
        )
        above_threshold = (best.confidence >= self.confidence_threshold) and has_signal

        return FAQRetrievalResult(
            query=query,
            above_threshold=above_threshold,
            confidence=best.confidence,
            threshold=self.confidence_threshold,
            best_match=best if above_threshold else None,
            top_candidates=candidates[:top_k],
        )
