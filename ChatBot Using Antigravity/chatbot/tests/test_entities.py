"""Unit tests for Lafora questionnaire entity & policy-option extraction (no PII)."""

import pytest

from chatbot.app.nlp.entities import EntityExtractor
from chatbot.app.nlp.preprocess import TextPreprocessor
from chatbot.app.services.program_policy import ProgramPolicyEngine


@pytest.fixture(scope="module")
def extractor() -> EntityExtractor:
    return EntityExtractor(
        policy_engine=ProgramPolicyEngine(),
        preprocessor=TextPreprocessor(),
    )


def test_extracts_active_step_option_without_cross_polluting_other_steps(
    extractor: EntityExtractor,
) -> None:
    ent = extractor.extract("Yes", active_question_id="prior_genetic_testing")
    assert ent.answer_value == "Yes"
    assert "us_resident" not in ent.explicit_answers


def test_extracts_explicit_answers_from_natural_caregiver_utterance(
    extractor: EntityExtractor,
) -> None:
    ent = extractor.extract(
        "I am a parent in the United States asking about pediatric myoclonic seizures"
    )
    assert ent.explicit_answers["respondent_role"] == "Parent / Caregiver"
    assert ent.explicit_answers["us_resident"] == "Yes (United States)"
    assert (
        ent.explicit_answers["symptom_focus"]
        == "Pediatric seizures / myoclonic jerks"
    )


def test_extracts_correction_target_and_value(extractor: EntityExtractor) -> None:
    ent = extractor.extract("actually change my US residence answer to No")
    assert ent.is_correction is True
    assert ent.question_target == "us_resident"
    assert ent.answer_value == "No (Outside US)"

    ent_q5 = extractor.extract("edit question 5 to Unsure")
    assert ent_q5.is_correction is True
    assert ent_q5.question_target == "prior_genetic_testing"
    assert ent_q5.answer_value == "Unsure"


def test_navigation_flags_skip_restart_exit_goback_confirm(
    extractor: EntityExtractor,
) -> None:
    assert extractor.extract("skip this question").is_skip is True
    assert extractor.extract("restart the questionnaire").is_restart is True
    assert extractor.extract("exit questionnaire").is_exit is True
    assert extractor.extract("go back one step").is_go_back is True
    assert extractor.extract("Confirm & View Result").is_confirm is True


def test_detects_diagnosis_request_boundary_and_symptom_topic(
    extractor: EntityExtractor,
) -> None:
    ent = extractor.extract("does my child have Lafora disease based on ataxia and speech changes?")
    assert ent.asks_for_diagnosis is True
    assert ent.symptom_topic == "Ataxia, Speech & Coordination"
