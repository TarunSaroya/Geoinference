import pytest

from src.core.evidence import Evidence
from src.core.meta import GeographicMeta
from src.reasoning.observation_builder import (
    GeographicObservationBuilder,
)


def semantic_evidence(
    class_name="vegetation",
    confidence=0.9,
):
    return Evidence(
        evidence_type="semantic_scene",
        value=class_name,
        confidence=confidence,
        source="semantic_scene",
        metadata={"coverage": 0.4},
    )


def geographic_meta(
    meta_type="vegetation_presence",
    source="semantic_scene",
    confidence=0.9,
    metadata=None,
):
    return GeographicMeta(
        meta_type=meta_type,
        observation="Visual feature detected",
        confidence=confidence,
        geographic_relevance="high",
        source=source,
        metadata=({"coverage": 0.4} if metadata is None else metadata),
    )


def road_evidence():
    return Evidence(
        evidence_type="road",
        value={"line_count": 20},
        confidence=0.5,
        source="road",
    )


def ocr_evidence(text="INDIA"):
    return Evidence(
        evidence_type="text",
        value=text,
        confidence=0.8,
        source="ocr",
    )


def test_semantic_evidence_and_meta_are_combined():
    result = GeographicObservationBuilder().build(
        evidence=[semantic_evidence()],
        metas=[geographic_meta()],
        extractor_result_index=2,
    )

    assert result.observation_count == 1

    item = result.observations[0]

    assert item.family == "environment"
    assert item.feature_type == "vegetation_presence"

    assert item.provenance.evidence_indices == (0,)
    assert item.provenance.meta_indices == (0,)

    assert item.detection_confidence == 0.9
    assert item.confidence_status == "model_reported"

    assert item.geographic_reliability is None
    assert not item.eligible_for_scoring


def test_global_provenance_offsets():
    result = GeographicObservationBuilder().build(
        evidence=[semantic_evidence()],
        metas=[geographic_meta()],
        extractor_result_index=2,
        evidence_offset=10,
        meta_offset=20,
    )

    item = result.observations[0]

    assert item.observation_id == "meta:20"

    assert item.provenance.evidence_indices == (10,)
    assert item.provenance.meta_indices == (20,)

    assert item.provenance.extractor_result_index == 2


def test_semantic_matching_uses_class():
    result = GeographicObservationBuilder().build(
        evidence=[
            semantic_evidence("building"),
            semantic_evidence("vegetation"),
        ],
        metas=[geographic_meta()],
        extractor_result_index=2,
    )

    assert result.observation_count == 2

    first, second = result.observations

    assert first.provenance.evidence_indices == (1,)
    assert second.provenance.evidence_indices == (0,)

    assert second.family == "architecture"


def test_unrepresented_semantic_evidence_preserved():
    result = GeographicObservationBuilder().build(
        evidence=[semantic_evidence("sky")],
        metas=[],
        extractor_result_index=2,
    )

    assert result.observation_count == 1

    item = result.observations[0]

    assert item.feature_type == "semantic_sky"
    assert item.family == "environment"

    assert item.provenance.evidence_indices == (0,)
    assert item.provenance.meta_indices == ()


def test_road_observations_share_correlation():
    metas = [
        geographic_meta(
            meta_type="road_geometry",
            source="road",
            confidence=0.5,
        ),
        geographic_meta(
            meta_type="lane_marking_candidates",
            source="road",
            confidence=0.0,
            metadata={
                "confidence_status": "not_calibrated",
                "candidate_count": 3,
            },
        ),
        geographic_meta(
            meta_type="lane_marking_distribution",
            source="road",
            confidence=0.0,
            metadata={
                "confidence_status": "not_calibrated",
            },
        ),
    ]

    result = GeographicObservationBuilder().build(
        evidence=[road_evidence()],
        metas=metas,
        extractor_result_index=3,
    )

    assert result.observation_count == 3
    assert result.correlation_group_count == 1

    for item in result.observations:
        assert item.provenance.evidence_indices == (0,)
        assert item.provenance.correlation_id == "extractor:3:road"

    first, second, third = result.observations

    assert first.confidence_status == "heuristic"
    assert first.detection_confidence == 0.5

    assert second.detection_confidence is None
    assert third.detection_confidence is None


def test_pole_candidates_share_semantic_provenance():
    result = GeographicObservationBuilder().build(
        evidence=[semantic_evidence("pole")],
        metas=[
            geographic_meta("pole_presence"),
            geographic_meta(
                "utility_pole_candidates",
                confidence=0.0,
                metadata={
                    "confidence_status": "not_calibrated",
                },
            ),
        ],
        extractor_result_index=2,
    )

    assert result.observation_count == 2
    assert result.correlation_group_count == 1

    first, second = result.observations

    assert first.family == "infrastructure"
    assert second.family == "infrastructure"

    assert first.provenance.evidence_indices == (0,)
    assert second.provenance.evidence_indices == (0,)

    assert second.detection_confidence is None


def test_wiring_without_raw_evidence():
    result = GeographicObservationBuilder().build(
        evidence=[],
        metas=[
            geographic_meta(
                meta_type="overhead_wire_candidates",
                source="wiring",
                confidence=0.0,
                metadata={
                    "confidence_status": "not_calibrated",
                },
            )
        ],
        extractor_result_index=5,
        meta_offset=30,
    )

    item = result.observations[0]

    assert item.family == "infrastructure"
    assert item.detection_confidence is None

    assert item.provenance.evidence_indices == ()
    assert item.provenance.meta_indices == (30,)

    assert not item.eligible_for_scoring


def test_ocr_text_and_script_share_provenance():
    result = GeographicObservationBuilder().build(
        evidence=[ocr_evidence("भारत")],
        metas=[],
        extractor_result_index=4,
        evidence_offset=39,
    )

    assert result.observation_count == 2
    assert result.correlation_group_count == 1

    text, script = result.observations

    assert text.family == "text"
    assert script.family == "linguistic"

    assert script.feature_type == "writing_script"

    assert script.value["dominant_script"] == "Devanagari"

    assert script.provenance.evidence_indices == (39,)

    assert text.provenance.correlation_id == script.provenance.correlation_id

    assert not script.eligible_for_scoring


def test_numeric_ocr_does_not_create_script_observation():
    result = GeographicObservationBuilder().build(
        evidence=[ocr_evidence("12345")],
        metas=[],
        extractor_result_index=4,
    )

    assert result.observation_count == 1

    assert result.observations[0].family == "text"


def test_mixed_script_observation():
    result = GeographicObservationBuilder().build(
        evidence=[ocr_evidence("INDIA भारत")],
        metas=[],
        extractor_result_index=4,
    )

    script = result.get_family("linguistic")[0]

    assert script.value["is_mixed"]

    scripts = {item["script"] for item in script.value["distributions"]}

    assert scripts == {"Latin", "Devanagari"}


def test_scene_features_share_correlation():
    evidence = [
        Evidence(
            evidence_type="scene",
            value=100,
            confidence=0.5,
            source="scene",
            metadata={"feature": "brightness"},
        ),
        Evidence(
            evidence_type="scene",
            value=50,
            confidence=0.5,
            source="scene",
            metadata={"feature": "contrast"},
        ),
    ]

    result = GeographicObservationBuilder().build(
        evidence=evidence,
        metas=[],
        extractor_result_index=1,
    )

    assert result.observation_count == 2
    assert result.correlation_group_count == 1

    assert result.family_counts == {"scene": 2}


def test_unknown_evidence_type_is_unsupported():
    evidence = Evidence(
        evidence_type="unknown_feature",
        value="example",
        confidence=0.5,
        source="experimental",
    )

    result = GeographicObservationBuilder().build(
        evidence=[evidence],
        metas=[],
        extractor_result_index=0,
    )

    assert result.unsupported_count == 1

    assert result.eligible_count == 0


def test_no_false_semantic_provenance():
    result = GeographicObservationBuilder().build(
        evidence=[semantic_evidence("building")],
        metas=[geographic_meta("vegetation_presence")],
        extractor_result_index=2,
    )

    first, second = result.observations

    assert first.provenance.evidence_indices == ()
    assert second.provenance.evidence_indices == (0,)


def test_observation_values_are_copied():
    meta = geographic_meta(
        metadata={"nested": {"coverage": 0.4}},
    )

    result = GeographicObservationBuilder().build(
        evidence=[],
        metas=[meta],
        extractor_result_index=2,
    )

    meta.metadata["nested"]["coverage"] = 0.9

    measurements = result.observations[0].value["measurements"]

    assert measurements["nested"]["coverage"] == 0.4


def test_evidence_warnings_preserved():
    evidence = road_evidence()

    evidence.warnings.append("Experimental road detector")

    result = GeographicObservationBuilder().build(
        evidence=[evidence],
        metas=[],
        extractor_result_index=3,
    )

    assert "Experimental road detector" in result.observations[0].limitations


@pytest.mark.parametrize(
    "overrides",
    [
        {"extractor_result_index": -1},
        {"evidence_offset": -1},
        {"meta_offset": -1},
    ],
)
def test_invalid_offsets(overrides):
    parameters = {
        "evidence": [],
        "metas": [],
        "extractor_result_index": 0,
    }

    parameters.update(overrides)

    with pytest.raises(ValueError):
        GeographicObservationBuilder().build(**parameters)


def test_empty_extractor_output():
    result = GeographicObservationBuilder().build(
        evidence=[],
        metas=[],
        extractor_result_index=0,
    )

    assert result.observation_count == 0


def test_builder_is_deterministic():
    builder = GeographicObservationBuilder()

    parameters = {
        "evidence": [semantic_evidence()],
        "metas": [geographic_meta()],
        "extractor_result_index": 2,
    }

    first = builder.build(**parameters)
    second = builder.build(**parameters)

    assert first == second


def test_all_new_observations_are_score_neutral():
    result = GeographicObservationBuilder().build(
        evidence=[
            semantic_evidence(),
            semantic_evidence("building"),
        ],
        metas=[geographic_meta()],
        extractor_result_index=2,
    )

    assert result.eligible_count == 0

    for item in result.observations:
        assert item.geographic_reliability is None
        assert not item.eligible_for_scoring
