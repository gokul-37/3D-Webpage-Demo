"""
Entity & Questionnaire Action Extraction Module for Lafora Guidance MediBot.

Theory & Multi-Stage Extraction Architecture
--------------------------------------------
Rather than collecting personal identifiers (names, phone numbers, dates of birth,
or medical record numbers), this extractor resolves ONLY non-identifying guidance
concepts needed for patient/caregiver education and configurable questionnaire
navigation:

1. **Deterministic Pattern & Discourse Cues (Regex)**:
   - Questionnaire navigation commands: skip, restart, reset, exit/stop, go back,
     show summary, confirm result.
   - Correction cues ("actually", "instead", "change", "edit", "update") and
     numbered question references ("question 2", "step 3", "second answer").
   - Boundary safety detection: flags explicit requests to diagnose or rule out
     Lafora disease (or prescribe treatments) so the composer always applies
     non-diagnostic clinical guardrails.

2. **Configurable Policy Option Matching (Exact + Fuzzy)**:
   Synchronizes directly with ``ProgramPolicyEngine.questions`` so that
   user replies (e.g., "Yes United States", "Parent", "myoclonic jerks",
   "Unsure", "Skip") map deterministically to approved policy option strings
   without hardcoding hidden clinical criteria.

3. **Symptom & Educational Topic Matching (Alias Map + rapidfuzz)**:
   Maps patient/caregiver symptom descriptions ("morning jerks", "falling",
   "school grades dropping", "epm2a", "laforin") onto educational topic titles
   defined in ``program_policy.json`` and ``medical_vocab.json``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from rapidfuzz import fuzz

from chatbot.app.nlp.preprocess import TextPreprocessor
from chatbot.app.services.program_policy import ProgramPolicyEngine, QuestionnaireQuestion


_WORD_ORDINALS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "one": 1,
    "second": 2,
    "2nd": 2,
    "two": 2,
    "third": 3,
    "3rd": 3,
    "three": 3,
    "fourth": 4,
    "4th": 4,
    "four": 4,
    "fifth": 5,
    "5th": 5,
    "five": 5,
}

_QUESTION_REF_RE = re.compile(
    r"\b(?:question|step|q|item|answer)\s*(?:#\s*)?([1-5]|first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b",
    re.IGNORECASE,
)

_SKIP_RE = re.compile(
    r"\b(?:skip(?:\s+this|\s+question|\s+step)?|prefer\s+not\s+to(?:\s+say|\s+answer)?|pass\s+on\s+this)\b|^pass$",
    re.IGNORECASE,
)

_RESTART_RE = re.compile(
    r"\b(?:restart|start\s+over|begin\s+again|reset\s+(?:the\s+)?questionnaire|redo|clear\s+answers?\s+and\s+restart)\b",
    re.IGNORECASE,
)

_EXIT_RE = re.compile(
    r"\b(?:exit|stop\s+the\s+questionnaire|stop\s+questionnaire|cancel\s+the\s+questionnaire|cancel\s+questionnaire|quit\s+questionnaire|leave\s+questionnaire|end\s+questionnaire)\b|^exit$|^stop$",
    re.IGNORECASE,
)

_GO_BACK_RE = re.compile(
    r"\b(?:go\s+back|back\s+up|previous\s+question|last\s+question|one\s+step\s+back)\b",
    re.IGNORECASE,
)

_CORRECTION_RE = re.compile(
    r"\b(?:actually|instead|change|edit|modify|update|revise|correct|make\s+it|make\s+that|not\s+that|wrong\s+answer)\b",
    re.IGNORECASE,
)

_SUMMARY_RE = re.compile(
    r"\b(?:show\s+summary|review\s+(?:my\s+)?answers|view\s+summary|summarize\s+my\s+answers|summary)\b",
    re.IGNORECASE,
)

_CONFIRM_RE = re.compile(
    r"^(?:yes|yeah|yep|confirm|looks?\s+good|looks?\s+right|proceed|continue|show\s+(?:my\s+)?(?:guidance\s+)?result|confirm\s+(?:&|and)\s+view\s+result|view\s+result)\b",
    re.IGNORECASE,
)

_DIAGNOSIS_REQUEST_RE = re.compile(
    r"\b(?:diagnose|diagnosis|do\s+i\s+have\s+lafora|does\s+(?:my\s+)?(?:child|son|daughter|teen|kid)\s+have\s+lafora|rule\s+out\s+lafora|tell\s+me\s+if\s+(?:it\s+is|they\s+have)\s+lafora|confirm\s+(?:lafora|eligibility)|am\s+i\s+definitely|prescribe|what\s+medication|what\s+dose)\b",
    re.IGNORECASE,
)


# Canonical alias patterns mapping natural user phrases -> configured policy option labels.
_OPTION_ALIAS_RULES: dict[str, dict[str, tuple[str, ...]]] = {
    "respondent_role": {
        "Patient": ("myself", "i am the patient", "patient", "for myself"),
        "Parent / Caregiver": (
            "parent",
            "caregiver",
            "mom",
            "mother",
            "dad",
            "father",
            "guardian",
            "my child",
            "my son",
            "my daughter",
            "my teen",
            "family member",
        ),
        "Healthcare Support": (
            "healthcare",
            "clinician",
            "doctor",
            "nurse",
            "neurologist",
            "counselor",
            "social worker",
            "medical support",
        ),
    },
    "us_resident": {
        "Yes (United States)": (
            "united states",
            "u.s.",
            "usa",
            "us resident",
            "live in the us",
            "live in usa",
            "yes united states",
            "in the us",
            "inside us",
            "american resident",
        ),
        "No (Outside US)": (
            "outside us",
            "outside the us",
            "outside united states",
            "not in the us",
            "international",
            "canada",
            "uk",
            "india",
            "europe",
            "another country",
            "no outside",
        ),
        "Unsure": ("unsure", "not sure"),
    },
    "symptom_focus": {
        "Pediatric seizures / myoclonic jerks": (
            "seizure",
            "seizures",
            "myoclonic",
            "myoclonus",
            "jerks",
            "twitching",
            "epilepsy",
            "convulsion",
            "visual seizure",
        ),
        "Developmental or cognitive changes": (
            "developmental",
            "cognitive",
            "memory",
            "school",
            "learning",
            "regression",
            "focus",
            "attention",
        ),
        "Balance, speech, or coordination changes": (
            "balance",
            "speech",
            "coordination",
            "ataxia",
            "walking",
            "stumbling",
            "dysarthria",
            "apraxia",
            "clumsy",
        ),
        "Unsure / General learning": (
            "general learning",
            "just learning",
            "all of them",
            "unsure / general",
        ),
    },
    "symptom_progression": {
        "Yes": ("persistent", "progressing", "worsening over time", "hard to manage", "ongoing"),
        "No": ("not persistent", "resolved", "stable", "not progressing"),
        "Unsure": ("unsure", "not sure"),
    },
    "prior_genetic_testing": {
        "No": ("no prior", "haven't had genetic", "not tested", "no genetic testing", "never tested"),
        "Yes": ("already tested", "had genetic testing", "completed exome", "epm2a test"),
        "Unsure": ("unsure", "not sure"),
    },
}

_FIELD_TARGET_KEYWORDS: dict[str, tuple[str, ...]] = {
    "respondent_role": ("role", "perspective", "who i am", "parent", "caregiver", "patient"),
    "us_resident": ("resident", "residence", "united states", "us location", "location", "country"),
    "symptom_focus": ("symptom category", "symptom area", "symptom focus", "symptoms"),
    "symptom_progression": ("progression", "symptom course", "persistent", "progressing"),
    "prior_genetic_testing": ("prior testing", "prior genetic", "genetic testing", "previous test"),
}


@dataclass
class ExtractedEntities:
    """Structured non-identifying guidance entities extracted from one user turn."""

    question_target: str | None = None
    answer_value: str | None = None
    explicit_answers: dict[str, str] = field(default_factory=dict)
    symptom_topic: str | None = None
    is_skip: bool = False
    is_correction: bool = False
    is_go_back: bool = False
    is_restart: bool = False
    is_exit: bool = False
    is_summary_request: bool = False
    is_confirm: bool = False
    asks_for_diagnosis: bool = False

    def to_dict(self, non_empty_only: bool = True) -> dict[str, Any]:
        raw = asdict(self)
        if not non_empty_only:
            return raw
        cleaned: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, bool):
                if v:
                    cleaned[k] = v
            elif v:
                cleaned[k] = v
        return cleaned


class EntityExtractor:
    """
    Hybrid entity & policy-option extractor using regex, policy config alignment,
    and rapidfuzz similarity without collecting identifying patient data.
    """

    def __init__(
        self,
        policy_engine: ProgramPolicyEngine,
        preprocessor: TextPreprocessor | None = None,
    ) -> None:
        self.policy_engine = policy_engine
        self.preprocessor = preprocessor or TextPreprocessor()

    def _match_topic(self, text_lower: str) -> str | None:
        """Match symptom/educational topics from vocabulary and policy topic titles."""
        for topic_title, aliases in self.preprocessor.symptom_topics.items():
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias.lower())}\b", text_lower):
                    return topic_title
            if fuzz.partial_ratio(topic_title.lower(), text_lower) >= 84:
                return topic_title

        best_title: str | None = None
        best_score = 0.0
        for row in self.policy_engine.topics:
            title = str(row.get("title", ""))
            if not title:
                continue
            score = fuzz.token_set_ratio(title.lower(), text_lower)
            if score >= 76 and score > best_score:
                best_score = score
                best_title = title
        return best_title

    def _detect_question_target(self, text_lower: str) -> str | None:
        """Identify which configurable question the user wants to edit or jump to."""
        q_match = _QUESTION_REF_RE.search(text_lower)
        if q_match:
            token = q_match.group(1).lower()
            idx = int(token) if token.isdigit() else _WORD_ORDINALS.get(token, 0)
            q_obj = self.policy_engine.get_question(idx - 1)
            if q_obj is not None:
                return q_obj.id

        for q_id, keywords in _FIELD_TARGET_KEYWORDS.items():
            if q_id in self.policy_engine.question_map:
                for kw in keywords:
                    if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                        return q_id
        return None

    @staticmethod
    def _match_question_option(
        question: QuestionnaireQuestion,
        text_lower: str,
        allow_short_yes_no: bool = True,
    ) -> str | None:
        """Match an utterance strictly to one approved option of ``question``."""
        cleaned = re.sub(r"[^a-z0-9\s/]+", " ", text_lower).strip()
        # Exact option check (case-insensitive)
        for opt in question.options:
            opt_lower = opt.lower()
            if cleaned == opt_lower or re.sub(r"[^a-z0-9\s]+", " ", opt_lower).strip() == cleaned:
                return opt

        words = cleaned.split()
        # Check targeted/active short replies OR explicit edit suffix ("... answer to No")
        if allow_short_yes_no:
            explicit_clause = re.search(
                r"\b(?:to|as|make\s+it|make\s+that)\s+(yes|yeah|no|nope|unsure)\b",
                cleaned,
            )
            last_word = words[-1] if words else ""
            if explicit_clause:
                tok = explicit_clause.group(1)
            elif len(words) <= 5 or last_word in {"yes", "no", "unsure"}:
                tok = (
                    "yes"
                    if any(w in {"yes", "yeah", "yep"} for w in words)
                    else ("no" if (words and (words[0] in {"no", "nope"} or last_word in {"no", "nope"})) else ("unsure" if ("unsure" in cleaned or "not sure" in cleaned or "dont know" in cleaned) else ""))
                )
            else:
                tok = ""

            if tok in {"yes", "yeah"}:
                for opt in question.options:
                    if opt.lower().startswith("yes"):
                        return opt
            elif tok in {"no", "nope"} or "outside us" in cleaned:
                for opt in question.options:
                    if opt.lower().startswith("no"):
                        return opt
            elif tok == "unsure":
                for opt in question.options:
                    if "unsure" in opt.lower():
                        return opt

        # Domain-specific option alias phrases
        rules = _OPTION_ALIAS_RULES.get(question.id, {})
        for option_label, aliases in rules.items():
            if option_label not in question.options:
                continue
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", text_lower):
                    return option_label

        # Fuzzy match against multi-word policy options
        best_opt: str | None = None
        best_score = 0.0
        for opt in question.options:
            if len(opt) <= 5:
                continue
            score = fuzz.token_set_ratio(opt.lower(), cleaned)
            if score >= 80 and score > best_score:
                best_score = score
                best_opt = opt
        return best_opt

    def extract(
        self,
        text: str,
        active_question_id: str | None = None,
    ) -> ExtractedEntities:
        """Extract questionnaire answers, navigation actions, and safety cues."""
        prep = self.preprocessor.preprocess(text)
        text_lower = prep.corrected_text or prep.normalized_text or text.lower().strip()

        is_skip = bool(_SKIP_RE.search(text_lower)) or text_lower == "skip"
        is_restart = bool(_RESTART_RE.search(text_lower))
        is_exit = bool(_EXIT_RE.search(text_lower))
        is_go_back = bool(_GO_BACK_RE.search(text_lower))
        is_correction = bool(_CORRECTION_RE.search(text_lower)) or text_lower.startswith("no,")
        is_summary = bool(_SUMMARY_RE.search(text_lower))
        is_confirm = bool(_CONFIRM_RE.search(text_lower))
        asks_diag = bool(_DIAGNOSIS_REQUEST_RE.search(text_lower))

        topic = self._match_topic(text_lower)
        question_target = self._detect_question_target(text_lower)

        answer_value: str | None = None
        if active_question_id and active_question_id in self.policy_engine.question_map:
            answer_value = self._match_question_option(
                self.policy_engine.question_map[active_question_id],
                text_lower,
                allow_short_yes_no=True,
            )

        explicit_answers: dict[str, str] = {}
        # Scan each configured question for unambiguous non-generic answers (role, US residence, symptom category).
        for q in self.policy_engine.questions:
            if question_target and q.id != question_target and is_correction:
                continue
            matched = self._match_question_option(
                q,
                text_lower,
                allow_short_yes_no=(q.id == question_target),
            )
            if not matched:
                continue
            # Avoid mapping bare "yes"/"no" across unrelated binary/location questions unless explicitly targeted.
            is_generic_binary = matched.lower() in {"yes", "no", "unsure", "skip"} or (
                question_target != q.id
                and matched in {"Yes (United States)", "No (Outside US)"}
                and len(re.sub(r"[^a-z0-9\s]+", " ", text_lower).split()) <= 2
            )
            if not is_generic_binary:
                explicit_answers[q.id] = matched
            elif question_target == q.id:
                explicit_answers[q.id] = matched
                answer_value = answer_value or matched

        if question_target and question_target in self.policy_engine.question_map and answer_value is None:
            answer_value = self._match_question_option(
                self.policy_engine.question_map[question_target],
                text_lower,
                allow_short_yes_no=True,
            )
            if answer_value:
                explicit_answers[question_target] = answer_value

        return ExtractedEntities(
            question_target=question_target,
            answer_value=answer_value,
            explicit_answers=explicit_answers,
            symptom_topic=topic,
            is_skip=is_skip,
            is_correction=is_correction,
            is_go_back=is_go_back,
            is_restart=is_restart,
            is_exit=is_exit,
            is_summary_request=is_summary,
            is_confirm=is_confirm,
            asks_for_diagnosis=asks_diag,
        )
