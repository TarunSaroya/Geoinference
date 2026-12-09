from dataclasses import asdict

import pytest

from src.knowledge.geographic_text_evidence import (
    ExcludedTextEvidence,
    GeographicTextAnalysis,
    GeographicTextEvidence,
)


def test_retained_text_without_geographic_match():
    observation = GeographicTextEvidence(
        evidence_index=4,
        original_text="Bonjour",
        ocr_confidence=0.8,
        matches=(),
        classification="possible_location_text",
    )

    analysis = GeographicTextAnalysis(
        observations=(observation,),
        execution_time_ms=1.0,
    )

    evidence = analysis.linguistic_evidence

    assert len(evidence) == 1
    assert evidence[0].evidence_index == 4
    assert evidence[0].text == "Bonjour"
    assert evidence[0].script_analysis.dominant_script == "Latin"
    assert evidence[0].retained_for_geographic_matching


def test_excluded_text_preserved():
    excluded = ExcludedTextEvidence(
        evidence_index=2,
        original_text="서울",
        ocr_confidence=0.1,
        reason="Low OCR confidence",
    )

    analysis = GeographicTextAnalysis(
        observations=(),
        execution_time_ms=1.0,
        excluded_observations=(excluded,),
    )

    evidence = analysis.linguistic_evidence

    assert len(evidence) == 1
    assert evidence[0].evidence_index == 2
    assert evidence[0].script_analysis.dominant_script == "Hangul"
    assert not evidence[0].retained_for_geographic_matching
    assert evidence[0].exclusion_reason == "Low OCR confidence"


def test_reconstructed_observation_preserves_sources():
    observation = GeographicTextEvidence(
        evidence_index=3,
        original_text="NEW YORK",
        ocr_confidence=0.4,
        matches=(),
        classification="possible_location_text",
        source_evidence_indices=(3, 7),
        source_texts=("NEW", "YORK"),
        source_confidences=(0.9, 0.4),
    )

    analysis = GeographicTextAnalysis(
        observations=(observation,),
        execution_time_ms=1.0,
    )

    evidence = analysis.linguistic_evidence

    assert len(evidence) == 2

    assert evidence[0].text == "NEW"
    assert evidence[0].ocr_confidence == 0.9

    assert evidence[1].text == "YORK"
    assert evidence[1].ocr_confidence == 0.4


def test_inconsistent_provenance_rejected():
    observation = GeographicTextEvidence(
        evidence_index=3,
        original_text="NEW YORK",
        ocr_confidence=0.4,
        matches=(),
        classification="possible_location_text",
        source_evidence_indices=(3, 7),
        source_texts=("NEW",),
        source_confidences=(0.9, 0.4),
    )

    analysis = GeographicTextAnalysis(
        observations=(observation,),
        execution_time_ms=1.0,
    )

    with pytest.raises(ValueError):
        _ = analysis.linguistic_evidence


def test_linguistic_evidence_serializable():
    observation = GeographicTextEvidence(
        evidence_index=0,
        original_text="Paris",
        ocr_confidence=0.9,
        matches=(),
        classification="possible_location_text",
    )

    analysis = GeographicTextAnalysis(
        observations=(observation,),
        execution_time_ms=1.0,
    )

    serialized = asdict(analysis.linguistic_evidence[0])

    assert serialized["text"] == "Paris"

    assert serialized["script_analysis"]["distributions"][0]["script"] == "Latin"


def test_empty_analysis():
    analysis = GeographicTextAnalysis(
        observations=(),
        execution_time_ms=0.0,
    )

    assert analysis.linguistic_evidence == ()
