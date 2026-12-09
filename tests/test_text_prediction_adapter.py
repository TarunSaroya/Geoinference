import pytest

from src.core.evidence import Evidence
from src.evaluation.text_annotation import AnnotationBounds
from src.evaluation.text_prediction_adapter import (
    TextPredictionAdapter,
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
    assert item.reliability == pytest.approx(0.45)
    assert item.entity.country_code == "IN"


def test_rejected_interpretation():
    adapter = TextPredictionAdapter()

    result = adapter.adapt_evidence(
        [ocr_evidence(confidence=0.01)],
        analysis(observations=(observation(confidence=0.01),)),
    )

    assert result.interpretations[0].status == "rejected"
    assert len(result.retrieved_entities) == 1
    assert result.accepted_entities == ()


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


def test_reconstructed_observation():
    result = TextPredictionAdapter().adapt_evidence(
        [
            ocr_evidence("IN"),
            ocr_evidence("DIA"),
        ],
        analysis(observations=(observation(indices=(0, 1)),)),
    )

    assert result.retained_indices == (0, 1)
    assert result.reconstructed_observation_count == 1

    assert result.interpretations[0].evidence_indices == (
        0,
        1,
    )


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
    assert result.valid_geometry_count == 0
