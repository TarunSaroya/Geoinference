from dataclasses import replace

from src.core.application_result import ApplicationResult
from src.core.geographic_candidate import GeographicCandidate
from src.core.prediction import GeographicPrediction
from src.core.result import ExtractorResult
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
from src.reasoning.reranker import CandidateReranker


def make_application_result():
    prediction = GeographicPrediction(
        source="geoclip",
        candidates=(
            GeographicCandidate(
                latitude=26.9124,
                longitude=75.7873,
                score=0.8,
                rank=1,
                source="geoclip",
            ),
        ),
        execution_time_ms=100,
        model_loading_time_ms=0,
        device="cpu",
        model_version="test",
        score_type="test",
    )

    return ApplicationResult(
        extractor_results=(
            ExtractorResult(
                extractor="test_success",
                success=True,
                confidence=0.9,
            ),
            ExtractorResult(
                extractor="test_failure",
                success=False,
                confidence=0.0,
            ),
        ),
        evidence=(),
        geographic_metas=(),
        geographic_prediction=prediction,
        execution_time_ms=200,
    )


def make_reasoned_result():
    result = make_application_result()

    second_candidate = GeographicCandidate(
        latitude=28.6139,
        longitude=77.2090,
        score=0.2,
        rank=2,
        source="geoclip",
    )

    prediction = replace(
        result.geographic_prediction,
        candidates=(
            result.baseline_candidate,
            second_candidate,
        ),
    )

    enriched_candidates = tuple(
        EnrichedCandidate(
            candidate=candidate,
            profile=GeographicProfile(
                location=GeographicLocation(
                    latitude=candidate.latitude,
                    longitude=candidate.longitude,
                    country_code="IN",
                    country_name="India",
                )
            ),
        )
        for candidate in prediction.candidates
    )

    enrichment = CandidateEnrichmentResult(
        candidates=enriched_candidates,
        execution_time_ms=1.0,
    )

    place = GeographicPlace(
        geonames_id=1,
        name="New Delhi",
        ascii_name="New Delhi",
        latitude=28.6139,
        longitude=77.2090,
        country_code="IN",
        feature_class="P",
        feature_code="PPL",
    )

    analysis = GeographicTextAnalysis(
        observations=(
            GeographicTextEvidence(
                evidence_index=0,
                original_text="New Delhi",
                ocr_confidence=0.99,
                matches=(
                    GeographicTextMatch(
                        matched_text="new delhi",
                        entity_type="populated_place",
                        places=(place,),
                    ),
                ),
                classification="possible_location_text",
            ),
        ),
        execution_time_ms=1.0,
    )

    reasoning = CandidateReranker().rerank(
        enrichment,
        analysis,
    )

    return replace(
        result,
        geographic_prediction=prediction,
        candidate_enrichment=enrichment,
        geographic_text_analysis=analysis,
        reasoning_result=reasoning,
    )


def test_application_result():
    result = make_application_result()

    assert result.successful_extractors == 1
    assert result.failed_extractors == 1
    assert result.evidence_count == 0
    assert result.meta_count == 0
    assert result.geographic_prediction.candidate_count == 1

    candidate = result.geographic_prediction.best_candidate

    assert candidate is not None
    assert candidate.latitude == 26.9124
    assert candidate.longitude == 75.7873


def test_reasoning_is_optional():
    result = make_application_result()

    assert result.reasoning_result is None
    assert not result.reasoning_available


def test_reasoning_time_without_reasoning():
    result = make_application_result()

    assert result.reasoning_execution_time_ms == 0.0


def test_reranked_count_without_reasoning():
    result = make_application_result()

    assert result.reranked_candidate_count == 0


def test_baseline_candidate():
    result = make_application_result()

    assert result.baseline_candidate is result.geographic_prediction.best_candidate


def test_best_candidate_falls_back_to_baseline():
    result = make_application_result()

    assert result.best_candidate is result.baseline_candidate


def test_ranked_candidates_fall_back_to_baseline():
    result = make_application_result()

    assert result.ranked_candidates == result.geographic_prediction.candidates


def test_no_hypothesis_without_reasoning():
    result = make_application_result()

    assert result.best_hypothesis is None


def test_top_candidate_unchanged_without_reasoning():
    result = make_application_result()

    assert not result.top_candidate_changed


def test_reasoning_available():
    result = make_reasoned_result()

    assert result.reasoning_available
    assert result.reranked_candidate_count == 2


def test_reasoning_execution_time():
    result = make_reasoned_result()

    assert (
        result.reasoning_execution_time_ms == result.reasoning_result.execution_time_ms
    )


def test_best_candidate_uses_reasoning():
    result = make_reasoned_result()

    assert result.best_candidate.rank == 2
    assert result.baseline_candidate.rank == 1


def test_best_hypothesis_uses_reasoning():
    result = make_reasoned_result()

    assert result.best_hypothesis.original_rank == 2
    assert result.best_hypothesis.reranked_rank == 1


def test_ranked_candidates_follow_fused_order():
    result = make_reasoned_result()

    assert [candidate.rank for candidate in result.ranked_candidates] == [2, 1]


def test_original_prediction_remains_unchanged():
    result = make_reasoned_result()

    assert [
        candidate.rank for candidate in result.geographic_prediction.candidates
    ] == [1, 2]

    assert [
        candidate.score for candidate in result.geographic_prediction.candidates
    ] == [0.8, 0.2]


def test_top_candidate_changed():
    result = make_reasoned_result()

    assert result.top_candidate_changed


def test_geographic_knowledge_counts():
    result = make_reasoned_result()

    assert result.enriched_candidate_count == 2
    assert result.geographic_text_match_count == 1


def test_empty_prediction():
    result = make_application_result()

    result = replace(
        result,
        geographic_prediction=replace(
            result.geographic_prediction,
            candidates=(),
        ),
    )

    assert result.best_candidate is None
    assert result.baseline_candidate is None
    assert result.ranked_candidates == ()
