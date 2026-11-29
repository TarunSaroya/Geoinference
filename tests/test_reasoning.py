from dataclasses import replace
from math import log

import pytest

from src.core.geographic_candidate import GeographicCandidate
from src.knowledge.candidate_enricher import (
    CandidateEnrichmentResult,
    EnrichedCandidate,
)
from src.knowledge.geographic_profile import (
    GeographicLocation,
    GeographicProfile,
)
from src.knowledge.geographic_text_evidence import (
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace
from src.reasoning.explanation import ExplanationGenerator
from src.reasoning.reranker import CandidateReranker
from src.reasoning.scorer import GeoScorer


def make_candidate(
    rank=1,
    score=0.5,
    latitude=10.0,
    longitude=20.0,
):
    return EnrichedCandidate(
        candidate=GeographicCandidate(
            latitude=latitude,
            longitude=longitude,
            score=score,
            rank=rank,
            source="test",
        ),
        profile=GeographicProfile(
            location=GeographicLocation(
                latitude=latitude,
                longitude=longitude,
                country_code="AA",
                country_name="Example Country",
            )
        ),
    )


def make_observation(
    index=0,
    confidence=0.9,
    text="Example City",
    place_id=1,
):
    place = GeographicPlace(
        geonames_id=place_id,
        name="Example City",
        ascii_name="Example City",
        latitude=10.0,
        longitude=20.0,
        country_code="AA",
        feature_class="P",
        feature_code="PPL",
        alternate_names=("Example Town",),
    )

    match = GeographicTextMatch(
        matched_text=text,
        entity_type="populated_place",
        places=(place,),
    )

    return GeographicTextEvidence(
        evidence_index=index,
        original_text=text,
        ocr_confidence=confidence,
        matches=(match,),
        classification="possible_location_text",
    )


def make_enrichment(*candidates):
    return CandidateEnrichmentResult(
        candidates=tuple(candidates),
        execution_time_ms=0.0,
    )


def make_analysis(*observations):
    return GeographicTextAnalysis(
        observations=tuple(observations),
        execution_time_ms=0.0,
    )


@pytest.mark.parametrize(
    "strength",
    [-1, float("inf"), float("nan")],
)
def test_invalid_fusion_strength(strength):
    with pytest.raises(ValueError):
        GeoScorer(fusion_strength=strength)


def test_baseline_log_score():
    hypothesis = GeoScorer().score(
        make_candidate(score=0.5),
        (),
    )

    assert hypothesis.baseline_log_score == pytest.approx(log(0.5))

    assert hypothesis.fused_score == pytest.approx(log(0.5))


def test_zero_score_is_supported():
    hypothesis = GeoScorer().score(
        make_candidate(score=0),
        (),
    )

    assert hypothesis.baseline_log_score == pytest.approx(log(1e-12))


def test_invalid_baseline_score():
    with pytest.raises(ValueError):
        GeoScorer().score(
            make_candidate(score=1.5),
            (),
        )


def test_positive_evidence_support():
    hypothesis = GeoScorer().score(
        make_candidate(),
        (make_observation(),),
    )

    assert hypothesis.evidence_support == pytest.approx(3.6)
    assert hypothesis.applied_contribution_count == 1


def test_fused_score_decomposition():
    hypothesis = GeoScorer().score(
        make_candidate(),
        (make_observation(),),
    )

    assert hypothesis.fused_score == pytest.approx(
        hypothesis.baseline_log_score + hypothesis.evidence_support
    )

    assert hypothesis.evidence_support == pytest.approx(
        sum(item.score_delta for item in hypothesis.contributions)
    )


def test_fusion_strength_scaling():
    hypothesis = GeoScorer(
        fusion_strength=2.0,
    ).score(
        make_candidate(),
        (make_observation(),),
    )

    assert hypothesis.evidence_support == pytest.approx(7.2)


def test_disabled_fusion():
    hypothesis = GeoScorer(
        fusion_strength=0.0,
    ).score(
        make_candidate(),
        (make_observation(),),
    )

    assert hypothesis.evidence_support == 0.0
    assert hypothesis.applied_contribution_count == 0
    assert len(hypothesis.contributions) == 1

    assert hypothesis.fused_score == (hypothesis.baseline_log_score)


def test_duplicate_phrase_not_counted_twice():
    observations = (
        make_observation(index=0),
        make_observation(index=1),
    )

    hypothesis = GeoScorer().score(
        make_candidate(),
        observations,
    )

    assert len(hypothesis.contributions) == 2
    assert hypothesis.applied_contribution_count == 1
    assert hypothesis.evidence_support == pytest.approx(3.6)


def test_duplicate_phrase_normalized():
    observations = (
        make_observation(
            index=0,
            text="Example City",
        ),
        make_observation(
            index=1,
            text="EXAMPLE CITY",
        ),
    )

    hypothesis = GeoScorer().score(
        make_candidate(),
        observations,
    )

    assert hypothesis.applied_contribution_count == 1


def test_stronger_duplicate_selected():
    observations = (
        make_observation(
            index=0,
            confidence=0.2,
        ),
        make_observation(
            index=1,
            confidence=0.9,
        ),
    )

    hypothesis = GeoScorer().score(
        make_candidate(),
        observations,
    )

    assert not hypothesis.contributions[0].applied
    assert hypothesis.contributions[1].applied
    assert hypothesis.evidence_support == pytest.approx(3.6)


def test_alias_entity_not_counted_twice():
    observations = (
        make_observation(
            index=0,
            text="Example City",
        ),
        make_observation(
            index=1,
            text="Example Town",
        ),
    )

    hypothesis = GeoScorer().score(
        make_candidate(),
        observations,
    )

    assert hypothesis.applied_contribution_count == 1

    assert hypothesis.contributions[1].reason == "Duplicate geographic entity"


def test_original_candidate_preserved():
    candidate = make_candidate()

    hypothesis = GeoScorer().score(
        candidate,
        (make_observation(),),
    )

    assert hypothesis.candidate is candidate.candidate
    assert candidate.candidate.rank == 1
    assert candidate.candidate.score == 0.5


def test_empty_reranking():
    result = CandidateReranker().rerank(
        make_enrichment(),
        make_analysis(),
    )

    assert result.candidate_count == 0
    assert result.best_hypothesis is None
    assert result.baseline_hypothesis is None
    assert not result.top_candidate_changed


def test_baseline_order_without_evidence():
    enrichment = make_enrichment(
        make_candidate(rank=1, score=0.8),
        make_candidate(rank=2, score=0.2),
    )

    result = CandidateReranker().rerank(
        enrichment,
        make_analysis(),
    )

    assert [item.original_rank for item in result.hypotheses] == [1, 2]

    assert result.changed_candidate_count == 0


def test_evidence_can_change_top_candidate():
    enrichment = make_enrichment(
        make_candidate(
            rank=1,
            score=0.8,
            latitude=30.0,
        ),
        make_candidate(
            rank=2,
            score=0.2,
            latitude=10.0,
        ),
    )

    result = CandidateReranker().rerank(
        enrichment,
        make_analysis(make_observation()),
    )

    assert result.best_hypothesis.original_rank == 2
    assert result.best_hypothesis.reranked_rank == 1
    assert result.best_hypothesis.rank_change == 1
    assert result.top_candidate_changed
    assert result.changed_candidate_count == 2


def test_disabled_fusion_preserves_baseline():
    enrichment = make_enrichment(
        make_candidate(
            rank=1,
            score=0.8,
            latitude=30.0,
        ),
        make_candidate(
            rank=2,
            score=0.2,
        ),
    )

    result = CandidateReranker(
        fusion_strength=0.0,
    ).rerank(
        enrichment,
        make_analysis(make_observation()),
    )

    assert result.best_hypothesis.original_rank == 1
    assert not result.top_candidate_changed


def test_ties_resolved_by_original_rank():
    enrichment = make_enrichment(
        make_candidate(rank=2, score=0.5),
        make_candidate(rank=1, score=0.5),
    )

    result = CandidateReranker().rerank(
        enrichment,
        make_analysis(),
    )

    assert result.best_hypothesis.original_rank == 1


def test_all_candidates_preserved():
    candidates = tuple(
        make_candidate(
            rank=index,
            score=1 / index,
        )
        for index in range(1, 11)
    )

    result = CandidateReranker().rerank(
        make_enrichment(*candidates),
        make_analysis(make_observation()),
    )

    assert result.candidate_count == 10

    original = {item.candidate.rank: item.candidate for item in candidates}

    for hypothesis in result.hypotheses:
        assert hypothesis.candidate is original[hypothesis.original_rank]


def test_duplicate_candidate_ranks_rejected():
    with pytest.raises(ValueError):
        CandidateReranker().rerank(
            make_enrichment(
                make_candidate(rank=1),
                make_candidate(rank=1),
            ),
            make_analysis(),
        )


def test_rejected_observation_has_no_support():
    observation = replace(
        make_observation(),
        classification="ui_text",
    )

    hypothesis = GeoScorer().score(
        make_candidate(),
        (observation,),
    )

    assert hypothesis.evidence_support == 0.0
    assert hypothesis.applied_contribution_count == 0


def test_hypothesis_rejects_inconsistent_score():
    hypothesis = GeoScorer().score(
        make_candidate(),
        (make_observation(),),
    )

    with pytest.raises(ValueError):
        replace(
            hypothesis,
            fused_score=100.0,
        )


def test_explanation_contains_actual_contributions():
    hypothesis = GeoScorer().score(
        make_candidate(),
        (make_observation(),),
    )

    explanation = ExplanationGenerator().generate(hypothesis)

    assert "Example City" in explanation
    assert "Score contribution: +3.600000" in explanation
    assert "Reliability: 0.900000" in explanation
    assert "not calibrated" in explanation


def test_summary_reports_rank_change():
    result = CandidateReranker().rerank(
        make_enrichment(
            make_candidate(
                rank=1,
                score=0.8,
                latitude=30.0,
            ),
            make_candidate(
                rank=2,
                score=0.2,
            ),
        ),
        make_analysis(make_observation()),
    )

    summary = ExplanationGenerator().generate_summary(result)

    assert "Top candidate changed: True" in summary
    assert "Candidates evaluated: 2" in summary
