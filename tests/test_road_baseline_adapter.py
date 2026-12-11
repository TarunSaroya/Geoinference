from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.core.image import ImageData
from src.core.result import ExtractorResult
from src.evaluation.road_annotation import (
    DrivingSideAnnotation,
    ImageRoadAnnotation,
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)
from src.evaluation.road_baseline_adapter import (
    BASELINE_NAME,
    UNSUPPORTED_FEATURES,
    RoadBaselineDiagnostics,
    adapt_road_baseline,
    evaluate_road_baseline,
)
from src.evaluation.road_categorical_metrics import (
    ROAD_CATEGORICAL_ATTRIBUTES,
    RoadCategoricalConfiguration,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    RoadSpatialConfiguration,
)
from src.extractors.road import RoadExtractor


@pytest.fixture
def legacy_data() -> dict:
    return {
        "road_region": {
            "x": 0,
            "y": 45,
            "width": 200,
            "height": 55,
        },
        "line_count": 1,
        "mean_line_length": 80.0,
        "weighted_line_angle": -15.0,
        "line_density": 0.01,
        "lines": [
            {
                "x1": 10,
                "y1": 90,
                "x2": 90,
                "y2": 70,
                "angle": -15.0,
                "length": 80.0,
            }
        ],
        "surface_features": {
            "mean_brightness": 110.0,
            "brightness_std": 20.0,
            "mean_saturation": 30.0,
            "mean_value": 120.0,
        },
        "lane_marking_analysis": {
            "method": "bright_low_saturation_regions",
            "candidate_count": 1,
            "candidates": [
                {
                    "bounding_box": {
                        "x_min": 10,
                        "y_min": 60,
                        "x_max": 15,
                        "y_max": 90,
                    },
                    "centroid": {
                        "x": 0.0625,
                        "y": 0.75,
                    },
                    "pixel_area": 100,
                    "aspect_ratio": 6.0,
                    "orientation": "vertical",
                }
            ],
            "spatial_distribution": {
                "left": 1,
                "center": 0,
                "right": 0,
            },
            "interpretation": ("Potential lane markings; not verified."),
        },
    }


@pytest.fixture
def legacy_result(legacy_data: dict) -> ExtractorResult:
    return ExtractorResult(
        extractor="road",
        success=True,
        confidence=0.5,
        data=legacy_data,
        execution_time_ms=12.5,
    )


@pytest.fixture
def diagnostics(
    legacy_result: ExtractorResult,
) -> RoadBaselineDiagnostics:
    return adapt_road_baseline(legacy_result).diagnostics


@pytest.fixture
def visible_annotation() -> ImageRoadAnnotation:
    polygon = RoadAnnotationPolygon(
        points=(
            RoadAnnotationPoint(0.1, 0.5),
            RoadAnnotationPoint(0.9, 0.5),
            RoadAnnotationPoint(0.9, 0.9),
            RoadAnnotationPoint(0.1, 0.9),
        )
    )

    region = RoadRegionAnnotation(
        region_id="road_1",
        polygon=polygon,
        material="asphalt",
    )

    marking = RoadMarkingAnnotation(
        marking_id="marking_1",
        polylines=(
            RoadAnnotationPolyline(
                points=(
                    RoadAnnotationPoint(0.5, 0.55),
                    RoadAnnotationPoint(0.5, 0.85),
                )
            ),
        ),
        color="white",
        pattern="solid",
        role="center",
    )

    return ImageRoadAnnotation(
        image_id="visible_image",
        image_path=Path("visible_image.jpg"),
        annotation_status="verified",
        road_visibility="visible",
        marking_visibility="visible",
        road_regions=(region,),
        road_markings=(marking,),
        driving_side=DrivingSideAnnotation(
            side="right",
            notes="Visible traffic direction and lane arrangement.",
        ),
    )


@pytest.fixture
def absent_annotation() -> ImageRoadAnnotation:
    return ImageRoadAnnotation(
        image_id="absent_image",
        image_path=Path("absent_image.jpg"),
        annotation_status="verified",
        road_visibility="absent",
        marking_visibility="absent",
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
            notes="No visible traffic arrangement.",
        ),
        image_notes="Pedestrian plaza without vehicular roads.",
    )


def test_preserves_diagnostic_values(
    legacy_result: ExtractorResult,
) -> None:
    prediction = adapt_road_baseline(legacy_result)
    diagnostic = prediction.diagnostics

    assert prediction.source == BASELINE_NAME
    assert diagnostic.line_count == 1
    assert diagnostic.mean_line_length == 80.0
    assert diagnostic.weighted_line_angle == -15.0
    assert diagnostic.line_density == 0.01

    assert diagnostic.mean_brightness == 110.0
    assert diagnostic.brightness_std == 20.0
    assert diagnostic.mean_saturation == 30.0
    assert diagnostic.mean_value == 120.0

    assert diagnostic.marking_candidate_count == 1
    assert diagnostic.left_candidate_count == 1
    assert diagnostic.center_candidate_count == 0
    assert diagnostic.right_candidate_count == 0

    assert diagnostic.execution_time_ms == 12.5
    assert diagnostic.has_detected_lines
    assert diagnostic.has_marking_candidates


def test_preserves_unsupported_features(
    legacy_result: ExtractorResult,
) -> None:
    prediction = adapt_road_baseline(legacy_result)

    assert prediction.unsupported_features == UNSUPPORTED_FEATURES
    assert len(prediction.unsupported_features) == 10
    assert len(set(prediction.unsupported_features)) == 10


@pytest.mark.parametrize(
    "attribute",
    [
        "road_visibility",
        "road_regions",
        "road_polygons",
        "marking_visibility",
        "road_markings",
        "driving_side",
    ],
)
def test_unsupported_predictions_are_none(
    legacy_result: ExtractorResult,
    attribute: str,
) -> None:
    prediction = adapt_road_baseline(legacy_result)

    assert getattr(prediction, attribute) is None


def test_adapter_does_not_modify_result(
    legacy_result: ExtractorResult,
) -> None:
    original = deepcopy(legacy_result.data)

    adapt_road_baseline(legacy_result)

    assert legacy_result.data == original


def test_explicit_execution_time(
    legacy_result: ExtractorResult,
) -> None:
    prediction = adapt_road_baseline(
        legacy_result,
        execution_time_ms=25.0,
    )

    assert prediction.diagnostics.execution_time_ms == 25.0
    assert legacy_result.execution_time_ms == 12.5


def test_zero_execution_time_override(
    legacy_result: ExtractorResult,
) -> None:
    prediction = adapt_road_baseline(
        legacy_result,
        execution_time_ms=0.0,
    )

    assert prediction.diagnostics.execution_time_ms == 0.0


def test_wrong_extractor_rejected(
    legacy_data: dict,
) -> None:
    result = ExtractorResult(
        extractor="semantic_scene",
        success=True,
        confidence=1.0,
        data=legacy_data,
    )

    with pytest.raises(ValueError, match="road extractor"):
        adapt_road_baseline(result)


def test_failed_extraction_rejected(
    legacy_data: dict,
) -> None:
    result = ExtractorResult(
        extractor="road",
        success=False,
        confidence=0.0,
        data=legacy_data,
    )

    with pytest.raises(ValueError, match="unsuccessful"):
        adapt_road_baseline(result)


@pytest.mark.parametrize(
    "field",
    [
        "line_count",
        "lines",
        "mean_line_length",
        "weighted_line_angle",
        "line_density",
        "surface_features",
        "lane_marking_analysis",
    ],
)
def test_missing_required_field_rejected(
    legacy_result: ExtractorResult,
    field: str,
) -> None:
    del legacy_result.data[field]

    with pytest.raises(ValueError, match="Malformed"):
        adapt_road_baseline(legacy_result)


def test_missing_nested_field_rejected(
    legacy_result: ExtractorResult,
) -> None:
    del legacy_result.data["surface_features"]["mean_value"]

    with pytest.raises(ValueError, match="Malformed"):
        adapt_road_baseline(legacy_result)


def test_invalid_nested_structure_rejected(
    legacy_result: ExtractorResult,
) -> None:
    legacy_result.data["surface_features"] = None

    with pytest.raises(ValueError, match="Malformed"):
        adapt_road_baseline(legacy_result)


def test_inconsistent_line_count_rejected(
    legacy_result: ExtractorResult,
) -> None:
    legacy_result.data["line_count"] = 2

    with pytest.raises(ValueError, match="Line count"):
        adapt_road_baseline(legacy_result)


def test_inconsistent_candidate_count_rejected(
    legacy_result: ExtractorResult,
) -> None:
    legacy_result.data["lane_marking_analysis"]["candidate_count"] = 2

    with pytest.raises(ValueError, match="Candidate count"):
        adapt_road_baseline(legacy_result)


def test_inconsistent_distribution_rejected(
    legacy_result: ExtractorResult,
) -> None:
    distribution = legacy_result.data["lane_marking_analysis"]["spatial_distribution"]

    distribution["right"] = 1

    with pytest.raises(ValueError, match="distribution"):
        adapt_road_baseline(legacy_result)


def test_unexpected_marking_method_rejected(
    legacy_result: ExtractorResult,
) -> None:
    legacy_result.data["lane_marking_analysis"]["method"] = "different_algorithm"

    with pytest.raises(ValueError, match="method"):
        adapt_road_baseline(legacy_result)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("line_count", -1),
        ("line_count", True),
        ("line_count", 1.5),
        ("marking_candidate_count", -1),
        ("marking_candidate_count", 31),
        ("left_candidate_count", -1),
        ("center_candidate_count", False),
        ("right_candidate_count", 1.5),
        ("mean_line_length", -1.0),
        ("mean_line_length", float("nan")),
        ("line_density", float("inf")),
        ("line_density", -0.1),
        ("weighted_line_angle", -181.0),
        ("weighted_line_angle", 181.0),
        ("weighted_line_angle", float("nan")),
        ("mean_brightness", -1.0),
        ("mean_brightness", 256.0),
        ("mean_saturation", 256.0),
        ("mean_value", 256.0),
        ("brightness_std", -1.0),
        ("execution_time_ms", -1.0),
        ("execution_time_ms", float("inf")),
        ("execution_time_ms", True),
    ],
)
def test_invalid_diagnostic_values_rejected(
    diagnostics: RoadBaselineDiagnostics,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        replace(diagnostics, **{field: value})


@pytest.mark.parametrize("angle", [-180.0, 0.0, 180.0])
def test_valid_angle_boundaries(
    diagnostics: RoadBaselineDiagnostics,
    angle: float,
) -> None:
    updated = replace(
        diagnostics,
        weighted_line_angle=angle,
    )

    assert updated.weighted_line_angle == angle


def test_zero_candidates_do_not_imply_absent_markings(
    legacy_result: ExtractorResult,
) -> None:
    marking = legacy_result.data["lane_marking_analysis"]

    marking["candidate_count"] = 0
    marking["candidates"] = []
    marking["spatial_distribution"] = {
        "left": 0,
        "center": 0,
        "right": 0,
    }

    prediction = adapt_road_baseline(legacy_result)

    assert not prediction.diagnostics.has_marking_candidates
    assert prediction.marking_visibility is None
    assert prediction.road_markings is None


def test_zero_lines_do_not_imply_absent_road(
    legacy_result: ExtractorResult,
) -> None:
    legacy_result.data["line_count"] = 0
    legacy_result.data["lines"] = []
    legacy_result.data["mean_line_length"] = 0.0
    legacy_result.data["weighted_line_angle"] = 0.0
    legacy_result.data["line_density"] = 0.0

    prediction = adapt_road_baseline(legacy_result)

    assert not prediction.diagnostics.has_detected_lines
    assert prediction.road_visibility is None
    assert prediction.road_polygons is None


def test_visible_reference_spatial_outputs_unavailable(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
) -> None:
    evaluation = evaluate_road_baseline(
        annotation=visible_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    assert evaluation.image_id == visible_annotation.image_id
    assert evaluation.execution_time_ms == 12.5

    assert evaluation.spatial.road_status == "missing_prediction"
    assert evaluation.spatial.marking_status == "missing_prediction"

    assert evaluation.spatial.road_surface is None
    assert evaluation.spatial.marking_localization is None
    assert evaluation.spatial.marking_matching is None

    assert not evaluation.spatial.road_evaluated
    assert not evaluation.spatial.markings_evaluated


@pytest.mark.parametrize(
    "attribute",
    ROAD_CATEGORICAL_ATTRIBUTES,
)
def test_visible_reference_categorical_outputs_unavailable(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
    attribute: str,
) -> None:
    evaluation = evaluate_road_baseline(
        annotation=visible_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    metrics = evaluation.categorical.get_metrics(attribute)

    assert metrics.evaluable_count == 1
    assert metrics.missing_prediction_count == 1

    assert metrics.correct_count == 0
    assert metrics.incorrect_count == 0
    assert metrics.missed_detection_count == 0
    assert metrics.abstained_count == 0

    assert metrics.classification_accuracy is None
    assert metrics.classification_coverage == 0.0
    assert metrics.missing_prediction_rate == 1.0


def test_absent_reference_not_counted_as_correctly_empty(
    legacy_result: ExtractorResult,
    absent_annotation: ImageRoadAnnotation,
) -> None:
    evaluation = evaluate_road_baseline(
        annotation=absent_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    assert evaluation.spatial.road_status == "missing_prediction"
    assert evaluation.spatial.marking_status == "missing_prediction"

    assert evaluation.spatial.road_surface is None
    assert evaluation.spatial.marking_matching is None

    for attribute in (
        "road_visibility",
        "marking_visibility",
    ):
        metrics = evaluation.categorical.get_metrics(attribute)

        assert metrics.correct_count == 0
        assert metrics.missing_prediction_count == 1


def test_indeterminate_driving_side_excluded(
    legacy_result: ExtractorResult,
    absent_annotation: ImageRoadAnnotation,
) -> None:
    evaluation = evaluate_road_baseline(
        annotation=absent_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    metrics = evaluation.categorical.get_metrics("driving_side")

    assert metrics.excluded_reference_count == 1
    assert metrics.evaluable_count == 0
    assert metrics.classification_accuracy is None
    assert metrics.end_to_end_accuracy is None


def test_uncertain_reference_excluded(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
) -> None:
    annotation = replace(
        visible_annotation,
        road_visibility="uncertain",
        marking_visibility="uncertain",
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
            notes="Traffic direction cannot be established.",
        ),
        image_notes="Road boundaries and markings are uncertain.",
    )

    evaluation = evaluate_road_baseline(
        annotation=annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    assert evaluation.spatial.road_status == "excluded_uncertain"
    assert evaluation.spatial.marking_status == "excluded_uncertain"

    for attribute in ROAD_CATEGORICAL_ATTRIBUTES:
        metrics = evaluation.categorical.get_metrics(attribute)

        assert metrics.excluded_reference_count == 1
        assert metrics.evaluable_count == 0


def test_unverified_annotation_rejected(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
) -> None:
    annotation = replace(
        visible_annotation,
        annotation_status="review_required",
    )

    with pytest.raises(ValueError, match="verified"):
        evaluate_road_baseline(
            annotation=annotation,
            dimensions=ImageDimensions(200, 100),
            prediction=adapt_road_baseline(legacy_result),
        )


def test_custom_configuration_preserved(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
) -> None:
    configuration = RoadCategoricalConfiguration(
        region_match_threshold=0.7,
        spatial_configuration=RoadSpatialConfiguration(
            marking_tolerance_fraction=0.01,
            marking_match_threshold=0.6,
        ),
    )

    evaluation = evaluate_road_baseline(
        annotation=visible_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
        configuration=configuration,
    )

    assert evaluation.categorical.configuration == configuration
    assert evaluation.spatial.configuration == configuration.spatial_configuration


def test_mismatched_evaluation_identity_rejected(
    legacy_result: ExtractorResult,
    visible_annotation: ImageRoadAnnotation,
) -> None:
    evaluation = evaluate_road_baseline(
        annotation=visible_annotation,
        dimensions=ImageDimensions(200, 100),
        prediction=adapt_road_baseline(legacy_result),
    )

    mismatched = replace(
        evaluation.categorical,
        image_id="different_image",
    )

    with pytest.raises(ValueError, match="identities"):
        replace(
            evaluation,
            categorical=mismatched,
        )


def test_real_extractor_on_blank_image() -> None:
    frame = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    image = ImageData(
        image=frame,
        width=300,
        height=200,
        channels=3,
    )

    result = RoadExtractor().extract(image)

    prediction = adapt_road_baseline(
        result,
        execution_time_ms=1.0,
    )

    diagnostic = prediction.diagnostics

    assert diagnostic.line_count == 0
    assert diagnostic.marking_candidate_count == 0
    assert diagnostic.mean_brightness == 0.0
    assert diagnostic.mean_saturation == 0.0

    assert prediction.road_visibility is None
    assert prediction.marking_visibility is None


def test_real_extractor_on_bright_stripe() -> None:
    frame = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    frame[120:190, 145:155] = 255

    image = ImageData(
        image=frame,
        width=300,
        height=200,
        channels=3,
    )

    result = RoadExtractor().extract(image)

    prediction = adapt_road_baseline(
        result,
        execution_time_ms=1.0,
    )

    assert prediction.diagnostics.marking_candidate_count >= 1
    assert prediction.diagnostics.has_marking_candidates

    # A bright stripe is only a candidate, not a verified marking.
    assert prediction.road_markings is None
    assert prediction.marking_visibility is None


def test_real_extractor_on_uniform_white_image() -> None:
    frame = np.full(
        (200, 300, 3),
        255,
        dtype=np.uint8,
    )

    image = ImageData(
        image=frame,
        width=300,
        height=200,
        channels=3,
    )

    result = RoadExtractor().extract(image)

    prediction = adapt_road_baseline(
        result,
        execution_time_ms=1.0,
    )

    assert prediction.diagnostics.mean_brightness == 255.0
    assert prediction.diagnostics.mean_value == 255.0

    # Brightness alone cannot establish the road material.
    assert prediction.road_regions is None
    assert prediction.road_visibility is None
