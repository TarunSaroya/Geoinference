from pathlib import Path

import pytest

from src.evaluation.text_annotation import (
    AnnotationBounds,
    GeographicReferentAnnotation,
    ImageTextAnnotation,
    TextRegionAnnotation,
)
from src.evaluation.text_evaluation_metrics import (
    GeographicEntityKey,
)
from src.evaluation.text_evaluator import ImageTextEvaluator
from src.evaluation.text_prediction_adapter import (
    EntityInterpretation,
    OCRPrediction,
    TextPredictionBundle,
)

BOUNDS = AnnotationBounds(
    0.1,
    0.1,
    0.4,
    0.2,
)


def region(
    text="INDIA",
    geographic_use="direct",
    legibility="clear",
    bbox=BOUNDS,
):
    referents = ()

    if geographic_use == "direct":
        referents = (
            GeographicReferentAnnotation(
                text="INDIA",
                entity_type="country",
                name="India",
                country_code="IN",
                relationship="institutional_affiliation",
            ),
        )

    return TextRegionAnnotation(
        transcription=text,
        bbox=bbox,
        legibility=legibility,
        role="government_vehicle",
        script="Latin",
        geographic_use=geographic_use,
        referents=referents,
    )


def annotation(regions=None):
    return ImageTextAnnotation(
        image_id="test_image",
        image_path=Path("test.jpg"),
        annotation_status="review_required",
        text_regions=((region(),) if regions is None else tuple(regions)),
    )


def detection(
    text="INDIA",
    bbox=BOUNDS,
    index=7,
):
    return OCRPrediction(
        evidence_index=index,
        text=text,
        confidence=0.9,
        bbox=bbox,
    )


def interpretation(
    status="accepted",
    country="IN",
    indices=(7,),
):
    return EntityInterpretation(
        entity=GeographicEntityKey(
            entity_type="country",
            country_code=country,
            name="India",
        ),
        evidence_indices=indices,
        matched_text="INDIA",
        status=status,
        reliability=(None if status == "suppressed" else 0.4),
        reason="Test interpretation",
    )


def prediction(
    detections=None,
    retained=(7,),
    excluded=(),
    interpretations=(),
):
    return TextPredictionBundle(
        detections=((detection(),) if detections is None else tuple(detections)),
        retained_indices=retained,
        excluded_indices=excluded,
        interpretations=interpretations,
        reconstructed_observation_count=0,
    )


def test_perfect_evaluation():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(interpretations=(interpretation(),)),
    )

    assert result.matching.true_positives == 1
    assert result.regions[0].evidence_index == 7
    assert result.recognition_results[0].exact_match
    assert result.context_metrics.true_positives == 1
    assert result.retrieved_entities.true_positives == 1
    assert result.accepted_entities.true_positives == 1
    assert result.regions[0].failure_categories == ()


def test_recognition_error():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(detections=[detection("IND1A")]),
    )

    assert result.recognition_results[0].character_errors == 1

    assert "recognition_mismatch" in (result.regions[0].failure_categories)


def test_missed_detection_penalizes_end_to_end():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(
            detections=[],
            retained=(),
        ),
    )

    assert result.matching.false_negatives == 1
    assert result.recognition_results == ()

    recognition = result.end_to_end_recognition_results[0]

    assert recognition.character_error_rate == 1.0
    assert recognition.word_error_rate == 1.0


def test_partial_text_not_scored_for_recognition():
    result = ImageTextEvaluator().evaluate(
        annotation([region(legibility="partial")]),
        prediction(),
    )

    assert result.matching.true_positives == 1
    assert result.recognition_results == ()
    assert result.end_to_end_recognition_results == ()


def test_unreadable_text_not_scored():
    result = ImageTextEvaluator().evaluate(
        annotation(
            [
                region(
                    text="",
                    geographic_use="uncertain",
                    legibility="unreadable",
                )
            ]
        ),
        prediction(),
    )

    assert result.recognition_results == ()
    assert result.uncertain_matched_count == 1


def test_direct_evidence_excluded():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(
            retained=(),
            excluded=(7,),
        ),
    )

    assert result.context_metrics.false_negatives == 1

    assert "direct_evidence_excluded" in (result.regions[0].failure_categories)


def test_non_geographic_text_retained():
    result = ImageTextEvaluator().evaluate(
        annotation([region(geographic_use="none")]),
        prediction(),
    )

    assert result.context_metrics.false_positives == 1

    assert "non_geographic_text_retained" in (result.regions[0].failure_categories)


def test_non_geographic_text_excluded():
    result = ImageTextEvaluator().evaluate(
        annotation([region(geographic_use="none")]),
        prediction(
            retained=(),
            excluded=(7,),
        ),
    )

    assert result.context_metrics.true_negatives == 1


def test_indirect_text_separate():
    result = ImageTextEvaluator().evaluate(
        annotation([region(geographic_use="indirect")]),
        prediction(),
    )

    assert result.context_metrics.sample_count == 0
    assert result.indirect_matched_count == 1
    assert result.indirect_retained_count == 1


def test_uncertain_text_excluded_from_context_metrics():
    result = ImageTextEvaluator().evaluate(
        annotation([region(geographic_use="uncertain")]),
        prediction(),
    )

    assert result.context_metrics.sample_count == 0
    assert result.uncertain_matched_count == 1


def test_correct_entity_not_retrieved():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(),
    )

    assert result.retrieved_entities.false_negatives == 1

    assert "correct_entity_not_retrieved" in (result.regions[0].failure_categories)


def test_correct_entity_rejected():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(interpretations=(interpretation(status="rejected"),)),
    )

    assert result.retrieved_entities.true_positives == 1
    assert result.accepted_entities.false_negatives == 1

    assert "correct_entity_rejected" in (result.regions[0].failure_categories)


def test_correct_entity_suppressed():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(interpretations=(interpretation(status="suppressed"),)),
    )

    assert result.retrieved_entities.false_negatives == 1

    assert "correct_entity_suppressed" in (result.regions[0].failure_categories)


def test_wrong_entity():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(interpretations=(interpretation(country="US"),)),
    )

    assert result.retrieved_entities.false_positives == 1
    assert result.retrieved_entities.false_negatives == 1


def test_unmatched_prediction_preserved():
    extra = detection(
        text="EXTRA",
        bbox=AnnotationBounds(
            0.7,
            0.7,
            0.9,
            0.9,
        ),
        index=8,
    )

    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(
            detections=[detection(), extra],
            retained=(7, 8),
        ),
    )

    assert result.unmatched_evidence_indices == (8,)


def test_invalid_geometry_reported():
    result = ImageTextEvaluator().evaluate(
        annotation(),
        prediction(detections=[detection(bbox=None)]),
    )

    assert result.invalid_geometry_indices == (7,)
    assert result.matching.false_negatives == 1


def test_empty_annotation():
    result = ImageTextEvaluator().evaluate(
        annotation([]),
        prediction(),
    )

    assert result.regions == ()
    assert result.unmatched_evidence_indices == (7,)


def test_case_insensitive_recognition():
    result = ImageTextEvaluator(case_sensitive=False).evaluate(
        annotation(),
        prediction(detections=[detection("India")]),
    )

    assert result.recognition_results[0].exact_match


def test_image_level_entity_deduplication():
    second_bounds = AnnotationBounds(
        0.5,
        0.5,
        0.8,
        0.6,
    )

    result = ImageTextEvaluator().evaluate(
        annotation(
            [
                region(),
                region(bbox=second_bounds),
            ]
        ),
        prediction(
            detections=[
                detection(),
                detection(
                    bbox=second_bounds,
                    index=8,
                ),
            ],
            retained=(7, 8),
            interpretations=(
                interpretation(),
                interpretation(indices=(8,)),
            ),
        ),
    )

    assert result.matching.true_positives == 2
    assert result.retrieved_entities.true_positives == 1
    assert result.accepted_entities.true_positives == 1


def test_invalid_iou_threshold():
    with pytest.raises(ValueError):
        ImageTextEvaluator(iou_threshold=0)
