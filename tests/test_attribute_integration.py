import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.core.geographic_candidate import GeographicCandidate
from src.knowledge.candidate_enricher import (
    CandidateEnrichmentResult,
    EnrichedCandidate,
)
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    GeographicLocation,
    GeographicProfile,
    KnowledgeSource,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.explanation import ExplanationGenerator
from src.reasoning.observation import (
    GeographicObservation,
    GeographicObservationSet,
    ObservationProvenance,
)
from src.reasoning.reranker import CandidateReranker

SOURCE = KnowledgeSource(
    name="Integration test knowledge",
    url="https://example.com",
    version="test-v1",
)


def make_candidate(
    rank,
    score,
    country_code,
    language,
    domain,
    calling_code,
):
    candidate = GeographicCandidate(
        latitude=20.0,
        longitude=70.0,
        score=score,
        rank=rank,
        source="test",
    )

    location = GeographicLocation(
        latitude=candidate.latitude,
        longitude=candidate.longitude,
        country_code=country_code,
        country_name=country_code,
    )

    attributes = (
        GeographicAttribute(
            name="languages",
            value={language: language},
            source=SOURCE,
            geographic_scope="country",
        ),
        GeographicAttribute(
            name="internet_domains",
            value=[domain],
            source=SOURCE,
            geographic_scope="country",
        ),
        GeographicAttribute(
            name="calling_codes",
            value=[calling_code],
            source=SOURCE,
            geographic_scope="country",
        ),
    )

    return EnrichedCandidate(
        candidate=candidate,
        profile=GeographicProfile(
            location=location,
            attributes=attributes,
        ),
    )


def make_enrichment():
    return CandidateEnrichmentResult(
        candidates=(
            make_candidate(
                rank=1,
                score=0.51,
                country_code="GB",
                language="eng",
                domain=".uk",
                calling_code="+44",
            ),
            make_candidate(
                rank=2,
                score=0.49,
                country_code="IN",
                language="hin",
                domain=".in",
                calling_code="+91",
            ),
        ),
        execution_time_ms=0.0,
    )


def make_script(index=0):
    return GeographicObservation(
        observation_id=f"script:{index}",
        family="linguistic",
        feature_type="writing_script",
        value={
            "text": "भारत",
            "dominant_script": "Devanagari",
            "letter_count": 3,
            "is_mixed": False,
        },
        provenance=ObservationProvenance(
            source="ocr",
            extractor_result_index=0,
            evidence_indices=(index,),
            correlation_id=f"ocr:{index}",
        ),
        detection_confidence=0.9,
        confidence_status="model_reported",
    )


def make_text(text, index=1):
    return GeographicObservation(
        observation_id=f"text:{index}",
        family="text",
        feature_type="detected_text",
        value={
            "observation": text,
            "measurements": {},
        },
        provenance=ObservationProvenance(
            source="ocr",
            extractor_result_index=0,
            evidence_indices=(index,),
            correlation_id=f"ocr:{index}",
        ),
        detection_confidence=0.9,
        confidence_status="model_reported",
    )


def make_analysis(retained=(0, 1, 2)):
    return SimpleNamespace(
        observations=(),
        linguistic_evidence=tuple(
            SimpleNamespace(
                evidence_index=index,
                retained_for_geographic_matching=True,
            )
            for index in retained
        ),
    )


def run_fusion(
    observations=(),
    configuration=None,
    strength=1.0,
    retained=(0, 1, 2),
):
    reranker = CandidateReranker(
        configuration=configuration,
        fusion_strength=strength,
    )

    return reranker.rerank(
        make_enrichment(),
        make_analysis(retained),
        observations=GeographicObservationSet(
            observations=tuple(observations),
        ),
    )


def test_default_configuration():
    configuration = ReasoningConfiguration()

    assert configuration.enable_geographic_text
    assert configuration.enable_scripts
    assert configuration.enable_identifiers


@pytest.mark.parametrize(
    "name",
    [
        "enable_geographic_text",
        "enable_scripts",
        "enable_identifiers",
    ],
)
def test_invalid_switch(name):
    with pytest.raises(ValueError):
        ReasoningConfiguration(**{name: 1})


def test_legacy_reranker_call():
    result = CandidateReranker().rerank(
        make_enrichment(),
        make_analysis(),
    )

    assert result.candidate_count == 2
    assert result.best_hypothesis.original_rank == 1
    assert not result.top_candidate_changed


def test_empty_observations_preserve_baseline():
    result = run_fusion()

    assert result.best_hypothesis.original_rank == 1

    assert all(item.evidence_support == 0 for item in result.hypotheses)


def test_script_changes_top_candidate():
    result = run_fusion(
        observations=(make_script(),),
    )

    best = result.best_hypothesis

    assert best.original_rank == 2
    assert best.reranked_rank == 1
    assert best.attribute_support == pytest.approx(0.225)
    assert best.text_support == 0
    assert result.top_candidate_changed


def test_domain_changes_top_candidate():
    result = run_fusion(
        observations=(make_text("www.example.in"),),
    )

    assert result.best_hypothesis.original_rank == 2

    assert result.best_hypothesis.attribute_support == pytest.approx(0.45)


def test_calling_code_changes_top_candidate():
    result = run_fusion(
        observations=(make_text("Tel: +91 9876543210"),),
    )

    assert result.best_hypothesis.original_rank == 2

    assert result.best_hypothesis.attribute_support == pytest.approx(0.36)


def test_combined_attribute_support():
    result = run_fusion(
        observations=(
            make_script(),
            make_text("www.example.in", index=1),
            make_text(
                "Tel: +91 9876543210",
                index=2,
            ),
        ),
    )

    best = result.best_hypothesis

    assert best.attribute_support == pytest.approx(0.225 + 0.45 + 0.36)

    assert best.applied_attribute_contribution_count == 3
    assert best.applied_text_contribution_count == 0
    assert best.applied_contribution_count == 3


def test_score_accounting():
    result = run_fusion(
        observations=(make_script(),),
    )

    for hypothesis in result.hypotheses:
        assert hypothesis.evidence_support == pytest.approx(
            hypothesis.text_support + hypothesis.attribute_support
        )

        assert hypothesis.fused_score == pytest.approx(
            hypothesis.baseline_log_score + hypothesis.evidence_support
        )


def test_invalid_support_accounting():
    result = run_fusion(
        observations=(make_script(),),
    )

    with pytest.raises(ValueError):
        replace(
            result.best_hypothesis,
            evidence_support=10.0,
        )


def test_disabled_scripts():
    result = run_fusion(
        observations=(make_script(),),
        configuration=ReasoningConfiguration(
            enable_scripts=False,
        ),
    )

    assert result.best_hypothesis.original_rank == 1

    assert all(not item.attribute_contributions for item in result.hypotheses)


def test_disabled_identifiers():
    result = run_fusion(
        observations=(make_text("www.example.in"),),
        configuration=ReasoningConfiguration(
            enable_identifiers=False,
        ),
    )

    assert result.best_hypothesis.original_rank == 1


def test_all_evidence_disabled():
    result = run_fusion(
        observations=(
            make_script(),
            make_text("www.example.in"),
        ),
        configuration=ReasoningConfiguration(
            enable_geographic_text=False,
            enable_scripts=False,
            enable_identifiers=False,
        ),
    )

    assert result.best_hypothesis.original_rank == 1

    assert all(item.evidence_support == 0 for item in result.hypotheses)


def test_zero_strength():
    result = run_fusion(
        observations=(
            make_script(),
            make_text("www.example.in"),
        ),
        strength=0,
    )

    assert result.best_hypothesis.original_rank == 1

    assert all(item.evidence_support == 0 for item in result.hypotheses)


def test_strength_scaling():
    result = run_fusion(
        observations=(make_script(),),
        strength=2.0,
    )

    assert result.best_hypothesis.attribute_support == pytest.approx(0.45)


def test_context_exclusion():
    result = run_fusion(
        observations=(make_script(),),
        retained=(),
    )

    assert result.best_hypothesis.original_rank == 1


def test_duplicate_script_suppression():
    result = run_fusion(
        observations=(
            make_script(index=0),
            make_script(index=1),
        ),
    )

    best = result.best_hypothesis

    assert len(best.attribute_contributions) == 2

    assert best.applied_attribute_contribution_count == 1

    assert best.attribute_support == pytest.approx(0.225)


def test_original_candidates_preserved():
    result = run_fusion(
        observations=(make_script(),),
    )

    assert result.candidate_count == 2

    scores = {item.original_rank: item.original_score for item in result.hypotheses}

    assert scores == {
        1: 0.51,
        2: 0.49,
    }


def test_sequential_reranked_ranks():
    result = run_fusion(
        observations=(make_script(),),
    )

    assert tuple(item.reranked_rank for item in result.hypotheses) == (1, 2)


def test_explanation_contains_attribute_support():
    result = run_fusion(
        observations=(make_script(),),
    )

    explanation = ExplanationGenerator().generate(
        result.best_hypothesis,
    )

    assert "Text support: 0.000000" in explanation
    assert "Attribute support: 0.225000" in explanation
    assert "writing_scripts" in explanation
    assert "Devanagari" in explanation
    assert "Applied: True" in explanation
    assert "Knowledge source:" in explanation
    assert "not calibrated geographic probabilities" in explanation


def test_summary_contains_attribute_support():
    result = run_fusion(
        observations=(make_script(),),
    )

    summary = ExplanationGenerator().generate_summary(
        result,
    )

    assert "Writing scripts enabled: True" in summary

    assert "Best candidate attribute support: 0.225000" in summary

    assert "Applied attribute contributions: 1" in summary


def test_attribute_contributions_serializable():
    result = run_fusion(
        observations=(make_script(),),
    )

    payload = json.loads(
        json.dumps(
            asdict(result.best_hypothesis),
            allow_nan=False,
        )
    )

    contributions = payload["attribute_contributions"]

    assert len(contributions) == 1
    assert contributions[0]["applied"] is True


def test_empty_candidate_pool():
    result = CandidateReranker().rerank(
        CandidateEnrichmentResult(
            candidates=(),
            execution_time_ms=0.0,
        ),
        make_analysis(),
        observations=GeographicObservationSet(
            observations=(make_script(),),
        ),
    )

    assert result.candidate_count == 0
    assert result.best_hypothesis is None
    assert not result.top_candidate_changed


def test_duplicate_candidate_ranks():
    enrichment = make_enrichment()

    duplicate = replace(
        enrichment,
        candidates=(
            enrichment.candidates[0],
            enrichment.candidates[0],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Duplicate candidate ranks",
    ):
        CandidateReranker().rerank(
            duplicate,
            make_analysis(),
        )
