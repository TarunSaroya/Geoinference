import pytest

from src.core.evidence import Evidence
from src.evaluation.text_annotation import AnnotationBounds
from src.evaluation.text_prediction_adapter import (
    TextPredictionAdapter,
    build_linguistic_evidence,
    extract_ocr_predictions,
    normalize_evidence_bounds,
)
from src.knowledge.geographic_text_evidence import (
    ExcludedTextEvidence,
    GeographicName,
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
    SuppressedGeographicTextMatch,
)
from src.reasoning.configuration import ReasoningConfiguration


def ocr_evidence(
    text="INDIA",
    confidence=0.9,
    polygon=None,
):
    if polygon is None:
        polygon = [
            [100, 50],
            [300, 50],
            [300, 100],
            [100, 100],
        ]

    return Evidence(
        evidence_type="text",
        value=text,
        confidence=confidence,
        source="ocr",
        location={
            "bounding_box": polygon,
            "image_width": 1000,
            "image_height": 500,
        },
    )


def country_match():
    return GeographicTextMatch(
        matched_text="INDIA",
        entity_type="country",
        geographic_names=(
            GeographicName(
                name="India",
                entity_type="country",
                country_code="IN",
                entity_id="IN",
                source="test",
            ),
        ),
    )


def observation(
    confidence=0.9,
    matches=None,
    suppressed=(),
    indices=(),
):
    return GeographicTextEvidence(
        evidence_index=0,
        original_text="INDIA",
        ocr_confidence=confidence,
        matches=((country_match(),) if matches is None else matches),
        classification="possible_location_text",
        source_evidence_indices=indices,
        suppressed_matches=suppressed,
    )


def analysis(
    observations=(),
    excluded=(),
):
    return GeographicTextAnalysis(
        observations=observations,
        execution_time_ms=1.0,
        excluded_observations=excluded,
    )


def test_normalize_pixel_coordinates():
    bounds = normalize_evidence_bounds(ocr_evidence())

    assert bounds == AnnotationBounds(
        0.1,
        0.1,
        0.3,
        0.2,
    )


def test_rotated_polygon():
    evidence = ocr_evidence(
        polygon=[
            [100, 60],
            [300, 40],
            [310, 90],
            [110, 110],
        ]
    )

    bounds = normalize_evidence_bounds(evidence)

    assert bounds == AnnotationBounds(
        0.1,
        0.08,
        0.31,
        0.22,
    )


def test_clip_polygon_at_image_boundary():
    evidence = ocr_evidence(
        polygon=[
            [-10, -10],
            [100, -10],
            [100, 100],
            [-10, 100],
        ]
    )

    bounds = normalize_evidence_bounds(evidence)

    assert bounds == AnnotationBounds(
        0.0,
        0.0,
        0.1,
        0.2,
    )


@pytest.mark.parametrize(
    "width",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_image_width(width):
    evidence = ocr_evidence()
    evidence.location["image_width"] = width

    with pytest.raises(ValueError):
        normalize_evidence_bounds(evidence)


def test_missing_location():
    evidence = ocr_evidence()
    evidence.location = None

    with pytest.raises(ValueError):
        normalize_evidence_bounds(evidence)


def test_invalid_polygon():
    evidence = ocr_evidence(polygon=[[10, 20]])

    with pytest.raises(ValueError):
        normalize_evidence_bounds(evidence)


def test_invalid_geometry_preserved():
    evidence = ocr_evidence()
    evidence.location = None

    result = extract_ocr_predictions([evidence])

    assert len(result) == 1
    assert result[0].bbox is None
    assert result[0].geometry_error is not None


def test_preserve_original_evidence_index():
    scene = Evidence(
        evidence_type="scene",
        value="urban",
        confidence=0.9,
        source="scene",
    )

    predictions = extract_ocr_predictions([scene, ocr_evidence()])

    assert len(predictions) == 1
    assert predictions[0].evidence_index == 1


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        extract_ocr_predictions([ocr_evidence(confidence=confidence)])


def test_accepted_interpretation():
    adapter = TextPredictionAdapter()

    result = adapter.adapt_evidence(
        [ocr_evidence()],
        analysis(observations=(observation(),)),
    )

    assert result.retained_indices == (0,)
    assert result.excluded_indices == ()
    assert len(result.interpretations) == 1

    item = result.interpretations[0]

    assert item.status == "accepted"
    assert item.reliability == pytest.approx(0.9)
    assert item.entity.country_code == "IN"

    assessment = item.reliability_assessment

    assert assessment is not None
    assert assessment.entity_type == "country"
    assert assessment.phrase_factor == 1.0
    assert assessment.accepted

    assert assessment.reliability == pytest.approx(item.reliability)


def test_legacy_country_reliability():
    configuration = ReasoningConfiguration(enable_entity_aware_reliability=False)

    adapter = TextPredictionAdapter(configuration)

    result = adapter.adapt_evidence(
        [ocr_evidence()],
        analysis(observations=(observation(),)),
    )

    item = result.interpretations[0]

    assert item.status == "accepted"
    assert item.reliability == pytest.approx(0.45)

    assessment = item.reliability_assessment

    assert assessment is not None
    assert assessment.phrase_factor == 0.5
    assert assessment.entity_type == "country"


def test_rejected_interpretation():
    adapter = TextPredictionAdapter()

    result = adapter.adapt_evidence(
        [ocr_evidence(confidence=0.01)],
        analysis(observations=(observation(confidence=0.01),)),
    )

    item = result.interpretations[0]

    assert item.status == "rejected"
    assert len(result.retrieved_entities) == 1
    assert result.accepted_entities == ()

    assert item.reliability_assessment is not None
    assert not item.reliability_assessment.accepted


def test_suppressed_interpretation():
    adapter = TextPredictionAdapter()

    result = adapter.adapt_evidence(
        [ocr_evidence()],
        analysis(
            observations=(
                observation(
                    matches=(),
                    suppressed=(
                        SuppressedGeographicTextMatch(
                            match=country_match(),
                            reason="Context suppression",
                        ),
                    ),
                ),
            )
        ),
    )

    item = result.interpretations[0]

    assert item.status == "suppressed"
    assert item.reliability is None
    assert item.reliability_assessment is None
    assert item.reason == "Context suppression"
    assert result.retrieved_entities == ()


def test_excluded_observation():
    result = TextPredictionAdapter().adapt_evidence(
        [ocr_evidence()],
        analysis(
            excluded=(
                ExcludedTextEvidence(
                    evidence_index=0,
                    original_text="INDIA",
                    ocr_confidence=0.9,
                    reason="Test exclusion",
                ),
            )
        ),
    )

    assert result.retained_indices == ()
    assert result.excluded_indices == (0,)

    assert result.exclusion_reasons == ((0, "Test exclusion"),)

    assert len(result.linguistic_evidence) == 1

    item = result.linguistic_evidence[0]

    assert item.evidence_index == 0
    assert item.text == "INDIA"
    assert item.ocr_confidence == pytest.approx(0.9)
    assert item.script_analysis.dominant_script == "Latin"
    assert not item.retained_for_geographic_matching
    assert item.exclusion_reason == "Test exclusion"


def test_reconstructed_observation():
    result = TextPredictionAdapter().adapt_evidence(
        [
            ocr_evidence("IN", confidence=0.95),
            ocr_evidence("DIA", confidence=0.6),
        ],
        analysis(
            observations=(
                observation(
                    confidence=0.6,
                    indices=(0, 1),
                ),
            )
        ),
    )

    assert result.retained_indices == (0, 1)
    assert result.reconstructed_observation_count == 1

    assert result.interpretations[0].evidence_indices == (
        0,
        1,
    )

    assert len(result.linguistic_evidence) == 2

    first, second = result.linguistic_evidence

    assert first.evidence_index == 0
    assert first.text == "IN"
    assert first.ocr_confidence == pytest.approx(0.95)

    assert second.evidence_index == 1
    assert second.text == "DIA"
    assert second.ocr_confidence == pytest.approx(0.6)

    assert first.retained_for_geographic_matching
    assert second.retained_for_geographic_matching

    assert first.exclusion_reason is None
    assert second.exclusion_reason is None

    assert first.script_analysis.dominant_script == "Latin"
    assert second.script_analysis.dominant_script == "Latin"


def test_unknown_evidence_index():
    with pytest.raises(ValueError):
        TextPredictionAdapter().adapt_evidence(
            [ocr_evidence()],
            analysis(observations=(observation(indices=(5,)),)),
        )


def test_unaccounted_evidence():
    with pytest.raises(ValueError):
        TextPredictionAdapter().adapt_evidence(
            [ocr_evidence()],
            analysis(),
        )


def test_empty_evidence():
    result = TextPredictionAdapter().adapt_evidence(
        [],
        analysis(),
    )

    assert result.detections == ()
    assert result.interpretations == ()
    assert result.linguistic_evidence == ()
    assert result.valid_geometry_count == 0


def test_linguistic_evidence_without_geographic_match():
    result = TextPredictionAdapter().adapt_evidence(
        [ocr_evidence("Bonjour")],
        analysis(observations=(observation(matches=()),)),
    )

    assert result.interpretations == ()
    assert len(result.linguistic_evidence) == 1

    item = result.linguistic_evidence[0]

    assert item.text == "Bonjour"
    assert item.script_analysis.dominant_script == "Latin"
    assert item.retained_for_geographic_matching


def test_linguistic_evidence_preserves_original_indices():
    scene = Evidence(
        evidence_type="scene",
        value="urban",
        confidence=0.9,
        source="scene",
    )

    result = TextPredictionAdapter().adapt_evidence(
        [
            scene,
            ocr_evidence("भारत", confidence=0.7),
            ocr_evidence("12345", confidence=0.8),
        ],
        analysis(
            observations=(
                observation(
                    matches=(),
                    indices=(1,),
                ),
            ),
            excluded=(
                ExcludedTextEvidence(
                    evidence_index=2,
                    original_text="12345",
                    ocr_confidence=0.8,
                    reason="Numeric text",
                ),
            ),
        ),
    )

    assert len(result.linguistic_evidence) == 2

    first, second = result.linguistic_evidence

    assert first.evidence_index == 1
    assert first.text == "भारत"
    assert first.ocr_confidence == pytest.approx(0.7)

    assert first.script_analysis.dominant_script == "Devanagari"

    assert first.retained_for_geographic_matching

    assert second.evidence_index == 2
    assert second.text == "12345"
    assert second.script_analysis.letter_count == 0
    assert second.script_analysis.dominant_script is None
    assert not second.retained_for_geographic_matching
    assert second.exclusion_reason == "Numeric text"


def test_linguistic_evidence_preserves_invalid_geometry():
    evidence = ocr_evidence("서울")
    evidence.location = None

    result = TextPredictionAdapter().adapt_evidence(
        [evidence],
        analysis(observations=(observation(matches=()),)),
    )

    assert result.invalid_geometry_count == 1
    assert len(result.linguistic_evidence) == 1

    item = result.linguistic_evidence[0]

    assert item.text == "서울"
    assert item.script_analysis.dominant_script == "Hangul"


def test_linguistic_evidence_sorted_by_original_index():
    detections = extract_ocr_predictions(
        [
            ocr_evidence("FIRST"),
            ocr_evidence("SECOND"),
        ]
    )

    result = build_linguistic_evidence(
        detections=tuple(reversed(detections)),
        retained_indices={0, 1},
        exclusion_reasons={},
    )

    assert tuple(item.evidence_index for item in result) == (0, 1)

    assert tuple(item.text for item in result) == ("FIRST", "SECOND")


def test_duplicate_linguistic_detection_rejected():
    detections = extract_ocr_predictions([ocr_evidence()])

    with pytest.raises(
        ValueError,
        match="Duplicate OCR evidence indices",
    ):
        build_linguistic_evidence(
            detections=detections + detections,
            retained_indices={0},
            exclusion_reasons={},
        )


def test_conflicting_linguistic_decisions_rejected():
    detections = extract_ocr_predictions([ocr_evidence()])

    with pytest.raises(
        ValueError,
        match="both retained and excluded",
    ):
        build_linguistic_evidence(
            detections=detections,
            retained_indices={0},
            exclusion_reasons={
                0: "Conflicting decision",
            },
        )


def test_incomplete_linguistic_decisions_rejected():
    detections = extract_ocr_predictions([ocr_evidence()])

    with pytest.raises(
        ValueError,
        match="Incomplete linguistic evidence",
    ):
        build_linguistic_evidence(
            detections=detections,
            retained_indices=set(),
            exclusion_reasons={},
        )


def test_duplicate_exclusion_decision_rejected():
    excluded = ExcludedTextEvidence(
        evidence_index=0,
        original_text="INDIA",
        ocr_confidence=0.9,
        reason="Test exclusion",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate OCR exclusion decision",
    ):
        TextPredictionAdapter().adapt_evidence(
            [ocr_evidence()],
            analysis(
                excluded=(excluded, excluded),
            ),
        )
