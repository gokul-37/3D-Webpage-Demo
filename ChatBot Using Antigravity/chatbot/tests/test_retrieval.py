"""Unit and acceptance tests for hybrid BM25 + Embedding + RRF FAQ retrieval."""

import pytest

from chatbot.app.nlp.preprocess import TextPreprocessor
from chatbot.app.nlp.retrieval import HybridFAQRetriever


@pytest.fixture(scope="module")
def retriever() -> HybridFAQRetriever:
    return HybridFAQRetriever(preprocessor=TextPreprocessor())


@pytest.mark.parametrize(
    ("query", "expected_faq_id"),
    [
        ("what is Lafora disease?", "faq_lafora_overview"),
        ("what symptoms are associated with pediatric epilepsy?", "faq_lafora_symptoms"),
        ("does the Chelsea's Hope genetic testing program cost anything?", "faq_program_overview"),
        ("is this genetic testing program available only in the United States?", "faq_us_availability"),
        ("does this site diagnose Lafora disease or confirm eligibility?", "faq_eligibility_decisions"),
        ("how does the at-home saliva kit and return pickup work?", "faq_sample_kit_pickup"),
        ("how long do results take after the lab receives the kit?", "faq_result_turnaround"),
        ("is genetic counseling included by phone or video?", "faq_genetic_counseling"),
        ("what personal data do you collect or store?", "faq_privacy_data"),
        ("how do I contact Chelsea's Hope by email or phone?", "faq_contact_chelseas_hope"),
    ],
)
def test_hybrid_retrieval_matches_expected_faq(
    retriever: HybridFAQRetriever, query: str, expected_faq_id: str
) -> None:
    res = retriever.retrieve(query)
    assert res.above_threshold is True
    assert res.best_match is not None
    assert res.best_match.faq_id == expected_faq_id
    assert res.confidence >= res.threshold
    assert res.best_match.rrf_score > 0


def test_hybrid_retrieval_handles_typos_in_faq_query(
    retriever: HybridFAQRetriever,
) -> None:
    res = retriever.retrieve("is genetic councling included by phone or virtual")
    assert res.above_threshold is True
    assert res.best_match is not None
    assert res.best_match.faq_id == "faq_genetic_counseling"


def test_hybrid_retrieval_triggers_fallback_below_threshold(
    retriever: HybridFAQRetriever,
) -> None:
    res = retriever.retrieve("how do i bake chocolate cookies and check bitcoin price")
    assert res.above_threshold is False
    assert res.best_match is None
    assert res.confidence < res.threshold or res.top_candidates[0].cosine_similarity < 0.34
