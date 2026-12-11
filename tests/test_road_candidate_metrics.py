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
from src.evaluation.road_candidate_metrics import (
    RoadCandidateConfiguration,
    RoadMarkingCandidate,
    evaluate_road_candidates,
    extract_road_marking_candidates,
)
from src.evaluation.road_spatial_metrics import ImageDimensions
from src.extractors.road import RoadExtractor


@pytest.fixture
def dimensions() -> ImageDimensions:
    return ImageDimensions(100, 100)


@pytest.fixture
def configuration() -> RoadCandidateConfiguration:
    return RoadCandidateConfiguration(
        tolerance_fraction=0.000001,
        minimum_marking_coverage=0.5,
    )


@pytest.fixture
def candidate() -> RoadMarkingCandidate:
    return RoadMarkingCandidate(
        candidate_index=0,
        x_min=45,
        y_min=50,
        x_max=55,
        y_max=90,
        pixel_area=300,
    )


@pytest.fixture
def annotation() -> ImageRoadAnnotation:
    region = RoadRegionAnnotation(
        region_id="road_1",
        polygon=RoadAnnotationPolygon(
            points=(
                RoadAnnotationPoint(0.1, 0.4),
                RoadAnnotationPoint(0.9, 0.4),
                RoadAnnotationPoint(0.9, 1.0),
                RoadAnnotationPoint(0.1, 1.0),
            )
        ),
        material="asphalt",
    )

    marking = RoadMarkingAnnotation(
        marking_id="marking_1",
        polylines=(
            RoadAnnotationPolyline(
                points=(
                    RoadAnnotationPoint(0.5, 0.5),
                    RoadAnnotationPoint(0.5, 0.9),
                )
            ),
        ),
        color="white",
        pattern="solid",
        role="center",
    )

    return ImageRoadAnnotation(
        image_id="sample",
        image_path=Path("sample.jpg"),
        annotation_status="verified",
        road_visibility="visible",
        marking_visibility="visible",
        road_regions=(region,),
        road_markings=(marking,),
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
            notes="Traffic direction is unclear.",
        ),
    )


@pytest.fixture
def absent_annotation(
    annotation: ImageRoadAnnotation,
) -> ImageRoadAnnotation:
    return replace(
        annotation,
        marking_visibility="absent",
        road_markings=(),
        image_notes="No visible traffic markings.",
    )


@pytest.fixture
def legacy_result() -> ExtractorResult:
    return ExtractorResult(
        extractor="road",
        success=True,
        confidence=0.5,
        data={
            "lane_marking_analysis": {
                "method": "bright_low_saturation_regions",
                "candidate_count": 1,
                "candidates": [
                    {
                        "bounding_box": {
                            "x_min": 45,
                            "y_min": 50,
                            "x_max": 55,
                            "y_max": 90,
                        },
                        "pixel_area": 300,
                    }
                ],
            }
        },
    )


def test_default_configuration() -> None:
    configuration = RoadCandidateConfiguration()

    assert configuration.tolerance_fraction == 0.005
    assert configuration.minimum_marking_coverage == 0.5


@pytest.mark.parametrize(
    "field",
    [
        "tolerance_fraction",
        "minimum_marking_coverage",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -0.1,
        1.1,
        True,
        float("nan"),
        float("inf"),
        "0.5",
    ],
)
def test_invalid_configuration(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        RoadCandidateConfiguration(**{field: value})


def test_candidate_area(
    candidate: RoadMarkingCandidate,
) -> None:
    assert candidate.bounding_box_area == 400
    assert candidate.pixel_area == 300


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_index", -1),
        ("candidate_index", True),
        ("x_min", -1),
        ("y_min", -1),
        ("x_min", 55),
        ("y_min", 90),
        ("x_max", 45),
        ("y_max", 50),
        ("x_max", 44),
        ("y_max", 49),
        ("x_min", 45.5),
        ("pixel_area", 0),
        ("pixel_area", -1),
        ("pixel_area", 401),
        ("pixel_area", True),
    ],
)
def test_invalid_candidate(
    candidate: RoadMarkingCandidate,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        replace(candidate, **{field: value})


def test_candidate_image_boundary(
    candidate: RoadMarkingCandidate,
    dimensions: ImageDimensions,
) -> None:
    updated = replace(
        candidate,
        x_max=100,
        y_max=100,
    )

    updated.validate_dimensions(dimensions)


@pytest.mark.parametrize(
    "field",
    ["x_max", "y_max"],
)
def test_candidate_outside_image(
    candidate: RoadMarkingCandidate,
    dimensions: ImageDimensions,
    field: str,
) -> None:
    updated = replace(candidate, **{field: 101})

    with pytest.raises(ValueError, match="dimensions"):
        updated.validate_dimensions(dimensions)


def test_extract_candidate(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    extracted = extract_road_marking_candidates(
        legacy_result,
        dimensions,
    )

    assert extracted == (candidate,)


def test_extract_empty_candidates(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    analysis = legacy_result.data["lane_marking_analysis"]
    analysis["candidate_count"] = 0
    analysis["candidates"] = []

    assert (
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )
        == ()
    )


@pytest.mark.parametrize(
    "value",
    [-1, 0, 2, 31, True, 1.0],
)
def test_invalid_candidate_count(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
    value: object,
) -> None:
    legacy_result.data["lane_marking_analysis"]["candidate_count"] = value

    with pytest.raises(ValueError, match="count"):
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )


def test_invalid_candidate_sequence(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    legacy_result.data["lane_marking_analysis"]["candidates"] = None

    with pytest.raises(ValueError, match="sequence"):
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )


def test_missing_candidate_bounds(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    del legacy_result.data["lane_marking_analysis"]["candidates"][0]["bounding_box"]

    with pytest.raises(ValueError, match="Malformed"):
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )


def test_missing_analysis(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    legacy_result.data.clear()

    with pytest.raises(ValueError, match="Malformed"):
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )


def test_wrong_extractor(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    result = ExtractorResult(
        extractor="semantic_scene",
        success=True,
        confidence=1.0,
        data=legacy_result.data,
    )

    with pytest.raises(ValueError, match="road extractor"):
        extract_road_marking_candidates(
            result,
            dimensions,
        )


def test_failed_extractor(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    result = ExtractorResult(
        extractor="road",
        success=False,
        confidence=0.0,
        data=legacy_result.data,
    )

    with pytest.raises(ValueError, match="unsuccessful"):
        extract_road_marking_candidates(
            result,
            dimensions,
        )


def test_unexpected_method(
    legacy_result: ExtractorResult,
    dimensions: ImageDimensions,
) -> None:
    legacy_result.data["lane_marking_analysis"]["method"] = "other"

    with pytest.raises(ValueError, match="method"):
        extract_road_marking_candidates(
            legacy_result,
            dimensions,
        )


def test_perfect_candidate_coverage(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )

    assert evaluation.is_evaluated
    assert evaluation.candidate_count == 1
    assert evaluation.supported_candidate_count == 1
    assert evaluation.unsupported_candidate_count == 0

    assert evaluation.candidate_precision == 1.0
    assert evaluation.marking_instance_recall == 1.0
    assert evaluation.centerline_coverage == 1.0

    assert evaluation.annotation_marking_count == 1
    assert evaluation.recalled_marking_count == 1

    assert evaluation.annotation_length_pixels == pytest.approx(40)
    assert evaluation.covered_length_pixels == pytest.approx(40)
    assert evaluation.candidate_image_coverage == pytest.approx(0.04)

    assert evaluation.assessments[0].supported_marking_ids == ("marking_1",)


def test_unrelated_candidate(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    unrelated = replace(
        candidate,
        x_min=10,
        x_max=20,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (unrelated,),
    )

    assert evaluation.supported_candidate_count == 0
    assert evaluation.unsupported_candidate_count == 1
    assert evaluation.candidate_precision == 0.0
    assert evaluation.marking_instance_recall == 0.0
    assert evaluation.centerline_coverage == 0.0


def test_no_candidates_with_visible_markings(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
) -> None:
    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (),
    )

    assert evaluation.is_evaluated
    assert evaluation.candidate_count == 0
    assert evaluation.candidate_precision is None
    assert evaluation.marking_instance_recall == 0.0
    assert evaluation.centerline_coverage == 0.0
    assert evaluation.candidate_image_coverage == 0.0
    assert not evaluation.is_correctly_empty


def test_no_candidates_with_absent_markings(
    absent_annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
) -> None:
    evaluation = evaluate_road_candidates(
        absent_annotation,
        dimensions,
        (),
    )

    assert evaluation.is_correctly_empty
    assert evaluation.candidate_precision is None
    assert evaluation.marking_instance_recall is None
    assert evaluation.centerline_coverage is None


def test_candidate_on_absent_reference(
    absent_annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    evaluation = evaluate_road_candidates(
        absent_annotation,
        dimensions,
        (candidate,),
    )

    assert evaluation.supported_candidate_count == 0
    assert evaluation.unsupported_candidate_count == 1
    assert evaluation.candidate_precision == 0.0
    assert evaluation.marking_instance_recall is None
    assert evaluation.centerline_coverage is None
    assert not evaluation.is_correctly_empty


def test_partial_coverage_below_recall_threshold(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
    configuration: RoadCandidateConfiguration,
) -> None:
    partial = replace(
        candidate,
        y_max=60,
        pixel_area=80,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (partial,),
        configuration,
    )

    assert evaluation.candidate_precision == 1.0
    assert evaluation.centerline_coverage == pytest.approx(
        0.25,
        abs=0.00001,
    )
    assert evaluation.marking_instance_recall == 0.0


def test_partial_coverage_above_recall_threshold(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
    configuration: RoadCandidateConfiguration,
) -> None:
    partial = replace(
        candidate,
        y_max=80,
        pixel_area=200,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (partial,),
        configuration,
    )

    assert evaluation.centerline_coverage == pytest.approx(
        0.75,
        abs=0.00001,
    )
    assert evaluation.marking_instance_recall == 1.0


def test_custom_recall_threshold(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
    configuration: RoadCandidateConfiguration,
) -> None:
    partial = replace(
        candidate,
        y_max=80,
        pixel_area=200,
    )

    configuration = replace(
        configuration,
        minimum_marking_coverage=0.9,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (partial,),
        configuration,
    )

    assert evaluation.marking_instance_recall == 0.0


def test_overlapping_candidates_not_double_counted(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    duplicate_geometry = replace(
        candidate,
        candidate_index=1,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate, duplicate_geometry),
    )

    assert evaluation.candidate_count == 2
    assert evaluation.supported_candidate_count == 2

    assert evaluation.candidate_union_area_pixels == 400
    assert evaluation.covered_length_pixels == pytest.approx(40)
    assert evaluation.centerline_coverage == 1.0


def test_mixed_supported_and_unsupported_candidates(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    unrelated = replace(
        candidate,
        candidate_index=1,
        x_min=10,
        x_max=20,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate, unrelated),
    )

    assert evaluation.supported_candidate_count == 1
    assert evaluation.unsupported_candidate_count == 1
    assert evaluation.candidate_precision == 0.5
    assert evaluation.marking_instance_recall == 1.0


def test_multiple_candidates_recover_one_marking(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    first = replace(
        candidate,
        y_max=70,
        pixel_area=150,
    )

    second = replace(
        candidate,
        candidate_index=1,
        y_min=70,
        pixel_area=150,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (first, second),
    )

    assert evaluation.supported_candidate_count == 2
    assert evaluation.recalled_marking_count == 1
    assert evaluation.centerline_coverage == 1.0


def test_one_candidate_supports_multiple_markings(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    second_marking = RoadMarkingAnnotation(
        marking_id="marking_2",
        polylines=(
            RoadAnnotationPolyline(
                points=(
                    RoadAnnotationPoint(0.52, 0.5),
                    RoadAnnotationPoint(0.52, 0.9),
                )
            ),
        ),
        color="white",
        pattern="solid",
        role="center",
    )

    annotation = replace(
        annotation,
        road_markings=(
            *annotation.road_markings,
            second_marking,
        ),
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )

    assert evaluation.supported_candidate_count == 1
    assert evaluation.recalled_marking_count == 2
    assert evaluation.marking_instance_recall == 1.0
    assert evaluation.assessments[0].supported_marking_ids == (
        "marking_1",
        "marking_2",
    )


def test_spatial_tolerance(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    shifted = replace(
        candidate,
        x_min=51,
        x_max=61,
    )

    strict = evaluate_road_candidates(
        annotation,
        dimensions,
        (shifted,),
        RoadCandidateConfiguration(
            tolerance_fraction=0.001,
        ),
    )

    relaxed = evaluate_road_candidates(
        annotation,
        dimensions,
        (shifted,),
        RoadCandidateConfiguration(
            tolerance_fraction=0.01,
        ),
    )

    assert strict.candidate_precision == 0.0
    assert relaxed.candidate_precision == 1.0


def test_duplicate_candidate_indices_rejected(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_road_candidates(
            annotation,
            dimensions,
            (candidate, candidate),
        )


def test_invalid_candidate_type_rejected(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
) -> None:
    with pytest.raises(ValueError, match="RoadMarkingCandidate"):
        evaluate_road_candidates(
            annotation,
            dimensions,
            (None,),
        )


def test_unverified_annotation_rejected(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
) -> None:
    annotation = replace(
        annotation,
        annotation_status="review_required",
    )

    with pytest.raises(ValueError, match="verified"):
        evaluate_road_candidates(
            annotation,
            dimensions,
            (candidate,),
        )


@pytest.mark.parametrize(
    "visibility",
    ["uncertain", "not_visible"],
)
def test_excluded_marking_visibility(
    absent_annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidate: RoadMarkingCandidate,
    visibility: str,
) -> None:
    annotation = replace(
        absent_annotation,
        marking_visibility=visibility,
        image_notes="Markings cannot be reliably assessed.",
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )

    assert evaluation.status == f"excluded_{visibility}"
    assert not evaluation.is_evaluated

    assert evaluation.candidate_count == 1
    assert evaluation.candidate_image_coverage == pytest.approx(0.04)

    assert evaluation.supported_candidate_count is None
    assert evaluation.unsupported_candidate_count is None
    assert evaluation.annotation_marking_count is None
    assert evaluation.recalled_marking_count is None

    assert evaluation.candidate_precision is None
    assert evaluation.marking_instance_recall is None
    assert evaluation.centerline_coverage is None

    assert not evaluation.is_correctly_empty


def test_full_image_candidate_exposes_low_specificity(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
) -> None:
    large = RoadMarkingCandidate(
        candidate_index=0,
        x_min=0,
        y_min=0,
        x_max=100,
        y_max=100,
        pixel_area=10000,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        (large,),
    )

    assert evaluation.marking_instance_recall == 1.0
    assert evaluation.centerline_coverage == 1.0
    assert evaluation.candidate_image_coverage == 1.0


def test_real_extractor_blank_image(
    annotation: ImageRoadAnnotation,
) -> None:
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

    dimensions = ImageDimensions(300, 200)
    result = RoadExtractor().extract(image)

    candidates = extract_road_marking_candidates(
        result,
        dimensions,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        candidates,
    )

    assert evaluation.candidate_count == 0
    assert evaluation.centerline_coverage == 0.0


def test_real_extractor_bright_stripe(
    annotation: ImageRoadAnnotation,
) -> None:
    frame = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    frame[100:180, 145:155] = 255

    image = ImageData(
        image=frame,
        width=300,
        height=200,
        channels=3,
    )

    dimensions = ImageDimensions(300, 200)
    result = RoadExtractor().extract(image)

    candidates = extract_road_marking_candidates(
        result,
        dimensions,
    )

    evaluation = evaluate_road_candidates(
        annotation,
        dimensions,
        candidates,
    )

    assert evaluation.candidate_count >= 1
    assert evaluation.supported_candidate_count >= 1
    assert evaluation.centerline_coverage == pytest.approx(1.0)
    assert evaluation.marking_instance_recall == 1.0
