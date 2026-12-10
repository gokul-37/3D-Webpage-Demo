"""Unit tests for Lafora guidance NLP preprocessing and domain spell correction."""

import pytest

from chatbot.app.nlp.preprocess import TextPreprocessor


@pytest.fixture(scope="module")
def preprocessor() -> TextPreprocessor:
    return TextPreprocessor()


def test_normalization_and_contractions(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("  Hey! I'm gonna   pls check what's   this... ")
    assert "i am" in res.normalized_text
    assert "please" in res.normalized_text
    assert "what is" in res.normalized_text
    assert "......" not in res.normalized_text


def test_lafora_domain_spell_correction(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess(
        "tell me about myoclonic symtoms and genetic questionaire councling"
    )
    assert "symptoms" in res.corrected_text
    assert "questionnaire" in res.corrected_text
    assert "counseling" in res.corrected_text
    corrected_pairs = {(c.original, c.corrected) for c in res.corrections}
    assert ("symtoms", "symptoms") in corrected_pairs
    assert ("questionaire", "questionnaire") in corrected_pairs


def test_epilepsy_and_program_typos(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("does epilespy program check elgibility at home")
    assert "epilepsy" in res.corrected_text
    assert "eligibility" in res.corrected_text


def test_does_not_overcorrect_safe_english_words(
    preprocessor: TextPreprocessor,
) -> None:
    text = "how long does it take to receive results after sending the saliva kit"
    res = preprocessor.preprocess(text)
    assert res.corrections == []
    assert "receive" in res.tokens
    assert "saliva" in res.tokens
    assert "results" in res.tokens


def test_lemmatization_reduces_plurals(preprocessor: TextPreprocessor) -> None:
    res = preprocessor.preprocess("seizures and symptoms in adolescents")
    assert "seizure" in res.lemmas
    assert "symptom" in res.lemmas
    assert "adolescent" in res.lemmas


def test_urgent_care_keywords_loaded(preprocessor: TextPreprocessor) -> None:
    assert "continuous seizure" in preprocessor.urgent_care_keywords
    assert "unresponsive" in preprocessor.urgent_care_keywords
