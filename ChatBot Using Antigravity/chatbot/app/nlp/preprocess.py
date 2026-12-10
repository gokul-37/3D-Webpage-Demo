"""
Classical NLP Text Preprocessing Module for MediBot.

Theory & Pipeline Architecture
------------------------------
Before downstream intent classification, entity extraction, or lexical
retrieval can operate reliably on messy user utterances (typos, contractions,
morphological inflections, inconsistent casing), text is passed through a
deterministic 4-stage classical NLP pipeline:

1. **Unicode & Whitespace Normalization**:
   Applies NFKC Unicode normalization (converting full-width characters or
   typographic apostrophes/dashes into ASCII-compatible equivalents), collapses
   redundant whitespace, and expands common English & chat contractions
   (e.g., ``can't -> cannot``, ``i'm -> i am``, ``pls -> please``, ``thx -> thanks``).

2. **Domain-Constrained Fuzzy Spell Correction (Damerau-Levenshtein)**:
   User queries frequently misspell clinical terms (e.g., ``apointment``,
   ``cardiolgist``, ``reschedual``). We apply ``rapidfuzz`` using
   Damerau-Levenshtein normalized similarity (which treats adjacent character
   transpositions like ``cancle -> cancel`` as distance 1 rather than 2).
   To prevent *over-correction* of valid short words, timestamps (``5pm``),
   or common English words, correction is gated by:
     - purely alphabetic token check (``token.isalpha()``)
     - minimum length guard (``len(token) >= 4``)
     - safe-English whitelist & known-domain-term bypass
     - high confidence threshold (default ``>= 82.0%``)

3. **Tokenization & Morphological Lemmatization (spaCy)**:
   Using ``spacy`` (``en_core_web_sm``), the spell-corrected text is tokenized
   and lemmatized using context-sensitive Part-of-Speech (POS) tagging.
   Unlike naive stemmers (e.g., Porter) that chop suffixes heuristically
   (``cardiologist -> cardiolog``), lemmatization maps inflected forms to valid
   dictionary base forms (``appointments -> appointment``, ``booking -> book``),
   reducing vocabulary dimensionality for TF-IDF and BM25.

4. **Stopword-Preserving vs. Content-Token Views**:
   Intent classifiers and dialogue managers often rely on negation and
   prepositions (``not``, ``no``, ``cancel``, ``tomorrow``, ``to``), whereas
   keyword/BM25 retrieval benefits from optional stopword filtering. Both views
   are exposed on ``PreprocessedText``.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process
from rapidfuzz.distance import DamerauLevenshtein

from chatbot.app.config import VOCAB_DIR, settings

try:
    import spacy
    from spacy.language import Language
except ImportError:  # pragma: no cover - surfaced clearly if spaCy is absent
    spacy = None  # type: ignore[assignment]
    Language = object  # type: ignore[misc,assignment]


CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "don't": "do not",
    "dont": "do not",
    "didn't": "did not",
    "didnt": "did not",
    "doesn't": "does not",
    "doesnt": "does not",
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "ive": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "youre": "you are",
    "what's": "what is",
    "whats": "what is",
    "where's": "where is",
    "wheres": "where is",
    "who's": "who is",
    "it's": "it is",
    "that's": "that is",
    "let's": "let us",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "tysm": "thank you so much",
    "appt": "appointment",
    "appts": "appointments",
    "cya": "see you",
    "dr.": "dr",
}

_WORD_RE = re.compile(r"\b[a-zA-Z]+\b")
_MULTI_SPACE_RE = re.compile(r"\s+")
_TYPOGRAPHIC_APOSTROPHE_RE = re.compile(r"[’‘`´]")


@dataclass(frozen=True)
class SpellingCorrection:
    """Record of an individual spell-correction rewrite."""

    original: str
    corrected: str
    score: float


@dataclass
class PreprocessedText:
    """Structured output returned by :class:`TextPreprocessor`."""

    raw_text: str
    normalized_text: str
    corrected_text: str
    tokens: list[str]
    lemmas: list[str]
    content_lemmas: list[str]
    lemma_text: str
    corrections: list[SpellingCorrection] = field(default_factory=list)


@lru_cache(maxsize=2)
def get_spacy_nlp(model_name: str = settings.spacy_model) -> Language:
    """Load and cache the spaCy language pipeline."""
    if spacy is None:
        raise RuntimeError(
            "spaCy is not installed. Run `pip install spacy` and download "
            f"`{model_name}`."
        )
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is not downloaded. "
            f"Run `python -m spacy download {model_name}`."
        ) from exc


def load_medical_vocab(vocab_path: Path | None = None) -> dict:
    """Load the domain vocabulary JSON file used for spell correction and NER."""
    path = vocab_path or (VOCAB_DIR / "medical_vocab.json")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _damerau_similarity_percent(s1: str, s2: str, **kwargs) -> float:
    """Return normalized Damerau-Levenshtein similarity scaled to [0, 100]."""
    return DamerauLevenshtein.normalized_similarity(s1, s2) * 100.0


class TextPreprocessor:
    """
    Classical NLP preprocessor combining normalization, domain spell correction,
    and spaCy lemmatization.
    """

    def __init__(
        self,
        vocab_path: Path | None = None,
        spacy_model: str = settings.spacy_model,
        spell_cutoff: float = settings.fuzzy_spell_cutoff,
        min_spell_length: int = 4,
    ) -> None:
        self.spell_cutoff = spell_cutoff
        self.min_spell_length = min_spell_length
        self.nlp = get_spacy_nlp(spacy_model)

        vocab_data = load_medical_vocab(vocab_path)
        self.symptom_topics: dict[str, list[str]] = vocab_data.get(
            "symptom_topics", vocab_data.get("specialties", {})
        )
        # Preserve attribute alias if any downstream caller reads specialty_map
        self.specialty_map = self.symptom_topics
        self.urgent_care_keywords: list[str] = vocab_data.get(
            "urgent_care_keywords", vocab_data.get("emergency_keywords", [])
        )
        self.emergency_keywords = self.urgent_care_keywords
        self.safe_whitelist: set[str] = {
            w.lower() for w in vocab_data.get("safe_english_whitelist", [])
        }

        domain_words: set[str] = {
            w.lower() for w in vocab_data.get("domain_terms", [])
        }
        for topic, aliases in self.symptom_topics.items():
            for token in topic.lower().split():
                domain_words.add(token)
            for alias in aliases:
                for token in alias.lower().split():
                    domain_words.add(token)

        self.domain_vocab: list[str] = sorted(domain_words)
        self.domain_vocab_set: set[str] = domain_words

    def update_vocabulary(self, extra_terms: Iterable[str]) -> None:
        """
        Extend the spell-correction vocabulary dynamically (e.g., with live
        doctor names fetched from PostgreSQL).
        """
        added = False
        for term in extra_terms:
            for part in str(term).lower().split():
                clean = re.sub(r"[^a-z]", "", part)
                if len(clean) >= 3 and clean not in self.domain_vocab_set:
                    self.domain_vocab_set.add(clean)
                    added = True
        if added:
            self.domain_vocab = sorted(self.domain_vocab_set)

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize Unicode, casing, apostrophes, contractions, and spacing."""
        if not text:
            return ""
        cleaned = unicodedata.normalize("NFKC", text)
        cleaned = _TYPOGRAPHIC_APOSTROPHE_RE.sub("'", cleaned)
        cleaned = cleaned.lower().strip()

        # Replace multi-character contractions/slang cleanly at word boundaries.
        tokens = cleaned.split()
        expanded_tokens: list[str] = []
        for tok in tokens:
            stripped = tok.strip(".,!?;:\"'()")
            if not stripped:
                expanded_tokens.append(tok)
                continue
            prefix = tok[: len(tok) - len(tok.lstrip(".,!?;:\"'()"))]
            suffix = tok[len(tok.rstrip(".,!?;:\"'()")) :]
            if stripped in CONTRACTIONS:
                expanded_tokens.append(f"{prefix}{CONTRACTIONS[stripped]}{suffix}")
            else:
                expanded_tokens.append(tok)

        cleaned = " ".join(expanded_tokens)
        cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    def correct_spelling(
        self, normalized_text: str
    ) -> tuple[str, list[SpellingCorrection]]:
        """
        Apply rapidfuzz Damerau-Levenshtein spell correction against the
        hospital/medical vocabulary while guarding short/common English words.
        """
        corrections: list[SpellingCorrection] = []

        def _replace_word(match: re.Match[str]) -> str:
            word = match.group(0)
            lower = word.lower()
            if (
                len(lower) < self.min_spell_length
                or lower in self.domain_vocab_set
                or lower in self.safe_whitelist
            ):
                return word

            best = process.extractOne(
                lower,
                self.domain_vocab,
                scorer=_damerau_similarity_percent,
                score_cutoff=self.spell_cutoff,
            )
            if best is None:
                # Secondary check with WRatio handles doubled/dropped letters well
                # for longer clinical words (>= 6 chars).
                if len(lower) >= 6:
                    best_w = process.extractOne(
                        lower,
                        self.domain_vocab,
                        scorer=fuzz.ratio,
                        score_cutoff=max(self.spell_cutoff, 84.0),
                    )
                    if best_w is not None:
                        candidate, score, _ = best_w
                        if candidate != lower:
                            corrections.append(
                                SpellingCorrection(
                                    original=lower,
                                    corrected=candidate,
                                    score=round(float(score), 2),
                                )
                            )
                            return candidate
                return word

            candidate, score, _ = best
            if candidate != lower:
                corrections.append(
                    SpellingCorrection(
                        original=lower,
                        corrected=candidate,
                        score=round(float(score), 2),
                    )
                )
                return candidate
            return word

        corrected_text = _WORD_RE.sub(_replace_word, normalized_text)
        return corrected_text, corrections

    def preprocess(self, text: str) -> PreprocessedText:
        """Execute full normalization, spell correction, tokenization, and lemmatization."""
        normalized = self.normalize(text)
        corrected, corrections = self.correct_spelling(normalized)

        doc = self.nlp(corrected)
        tokens: list[str] = []
        lemmas: list[str] = []
        content_lemmas: list[str] = []

        for tok in doc:
            if tok.is_space or tok.is_punct:
                continue
            token_lower = tok.text.lower()
            lemma_lower = tok.lemma_.lower()
            tokens.append(token_lower)
            lemmas.append(lemma_lower)
            if not tok.is_stop:
                content_lemmas.append(lemma_lower)

        return PreprocessedText(
            raw_text=text,
            normalized_text=normalized,
            corrected_text=corrected,
            tokens=tokens,
            lemmas=lemmas,
            content_lemmas=content_lemmas,
            lemma_text=" ".join(lemmas),
            corrections=corrections,
        )
