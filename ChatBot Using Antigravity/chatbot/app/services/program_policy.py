"""
Configurable Program Policy & Questionnaire Evaluator for Lafora Guidance.

Separates verified facts from Chelsea's Hope / Probably Genetic reference
materials from explicit inclusion/exclusion rules. When ``clinical_criteria_supplied``
is False (default), the evaluator NEVER invents diagnostic rules or claims
confirmed eligibility—returning only neutral educational guidance and advising
confirmation with program staff or a qualified clinician.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chatbot.app.config import POLICY_PATH


@dataclass
class QuestionnaireQuestion:
    """Single configurable questionnaire prompt and allowed response options."""

    id: str
    prompt: str
    field_label: str
    options: list[str]
    allow_skip: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyEvaluationResult:
    """Neutral summary outcome produced after user reviews answers."""

    outcome_code: str
    outcome_text: str
    answered_count: int
    skipped_count: int
    clinical_criteria_supplied: bool
    verified_facts: dict[str, Any] = field(default_factory=dict)
    contact: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProgramPolicyEngine:
    """Loads ``program_policy.json`` and evaluates answers strictly by explicit rules."""

    def __init__(self, policy_path: Path | None = None, policy_data: dict[str, Any] | None = None) -> None:
        self.policy_path = policy_path or POLICY_PATH
        if policy_data is not None:
            self.raw: dict[str, Any] = policy_data
        else:
            with self.policy_path.open("r", encoding="utf-8") as fh:
                self.raw = json.load(fh)

        self.questions: list[QuestionnaireQuestion] = [
            QuestionnaireQuestion(**q) for q in self.raw.get("questions", [])
        ]
        self.question_map: dict[str, QuestionnaireQuestion] = {
            q.id: q for q in self.questions
        }

    @property
    def clinical_criteria_supplied(self) -> bool:
        return bool(self.raw.get("clinical_criteria_supplied", False))

    @property
    def verified_facts(self) -> dict[str, Any]:
        return dict(self.raw.get("verified_facts", {}))

    @property
    def contact(self) -> dict[str, str]:
        return dict(self.raw.get("contact", {}))

    @property
    def urgent_care_message(self) -> str:
        return str(self.raw.get("urgent_care", {}).get("message", ""))

    @property
    def topics(self) -> list[dict[str, Any]]:
        return list(self.raw.get("topics", []))

    def list_categories(self) -> list[str]:
        return sorted({t["category"] for t in self.topics if t.get("category")})

    def get_question(self, index: int) -> QuestionnaireQuestion | None:
        if 0 <= index < len(self.questions):
            return self.questions[index]
        return None

    def get_public_policy(self) -> dict[str, Any]:
        """Expose non-identifying configurable questions and verified reference facts."""
        return {
            "program_name": self.raw.get("program_name"),
            "reference_program": self.raw.get("reference_program"),
            "clinical_criteria_supplied": self.clinical_criteria_supplied,
            "official_confirmation_required_note": self.raw.get(
                "official_confirmation_required_note"
            ),
            "verified_facts": self.verified_facts,
            "contact": self.contact,
            "questions": [q.to_dict() for q in self.questions],
        }

    def evaluate(self, answers: dict[str, str]) -> PolicyEvaluationResult:
        """
        Produce a neutral, non-diagnostic outcome strictly aligned with policy config.

        Only applies clinical rules when explicitly supplied and enabled via
        ``clinical_criteria_supplied=True``. Otherwise defers official eligibility
        to program staff while applying stated US geographic availability notes.
        """
        outcomes = self.raw.get("outcomes", {})
        answered = [
            v for v in answers.values() if v and v.lower() not in {"skipped", "skip"}
        ]
        skipped = [
            k for k, v in answers.items() if not v or v.lower() in {"skipped", "skip"}
        ]
        us_val = (answers.get("us_resident") or "").lower()

        if us_val.startswith("no") or "outside" in us_val:
            return PolicyEvaluationResult(
                outcome_code="outside_stated_region",
                outcome_text=outcomes.get(
                    "outside_us",
                    "This program may not fit the information provided; contact the program to confirm.",
                ),
                answered_count=len(answered),
                skipped_count=len(skipped),
                clinical_criteria_supplied=self.clinical_criteria_supplied,
                verified_facts=self.verified_facts,
                contact=self.contact,
            )

        if self.clinical_criteria_supplied and self.raw.get("explicit_policy_rules"):
            matched_all = True
            for rule in self.raw["explicit_policy_rules"]:
                field = rule.get("question_id")
                accepted = {str(x).lower() for x in rule.get("accepted_values", [])}
                actual = (answers.get(field) or "").lower()
                if accepted and actual not in accepted:
                    matched_all = False
                    break
            code = "policy_rules_matched_pending_staff" if matched_all else "policy_mismatch"
            text = (
                outcomes.get("discuss_clinician_unconfirmed")
                if matched_all
                else outcomes.get(
                    "outside_us",
                    "This program may not fit the information provided; contact the program to confirm.",
                )
            )
            return PolicyEvaluationResult(
                outcome_code=code,
                outcome_text=text,
                answered_count=len(answered),
                skipped_count=len(skipped),
                clinical_criteria_supplied=True,
                verified_facts=self.verified_facts,
                contact=self.contact,
            )

        if len(answered) < 2:
            return PolicyEvaluationResult(
                outcome_code="insufficient_info",
                outcome_text=outcomes.get(
                    "insufficient_info",
                    "Contact the program or speak with a healthcare professional for guidance.",
                ),
                answered_count=len(answered),
                skipped_count=len(skipped),
                clinical_criteria_supplied=self.clinical_criteria_supplied,
                verified_facts=self.verified_facts,
                contact=self.contact,
            )

        return PolicyEvaluationResult(
            outcome_code="discuss_with_clinician",
            outcome_text=outcomes.get(
                "discuss_clinician_unconfirmed",
                "The information you shared may warrant discussing genetic testing with a qualified clinician.",
            ),
            answered_count=len(answered),
            skipped_count=len(skipped),
            clinical_criteria_supplied=self.clinical_criteria_supplied,
            verified_facts=self.verified_facts,
            contact=self.contact,
        )
