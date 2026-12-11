from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from src.evaluation.road_annotation import (
    DrivingSideAnnotation,
    ImageRoadAnnotation,
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    MarkingLocalizationMetrics,
    RoadSpatialConfiguration,
    RoadSurfaceMetrics,
    evaluate_image_road_spatial,
    evaluate_marking_localization,
    evaluate_road_surface,
    match_road_markings,
)


def rectangle(
    x_min,
    y_min,
    x_max,
    y_max,
):
    return RoadAnnotationPolygon(
        points=(
            RoadAnnotationPoint(x_min, y_min),
            RoadAnnotationPoint(x_max, y_min),
            RoadAnnotationPoint(x_max, y_max),
            RoadAnnotationPoint(x_min, y_max),
        )
    )


def polyline(*coordinates):
    return RoadAnnotationPolyline(
        points=tuple(RoadAnnotationPoint(x, y) for x, y in coordinates)
    )


def marking(
    marking_id,
    *polylines,
):
    return RoadMarkingAnnotation(
        marking_id=marking_id,
        polylines=polylines,
        color="white",
        pattern="solid",
        role="center",
    )


def vertical_marking(
    marking_id,
    x,
    y_min=0.2,
    y_max=0.8,
):
    return marking(
        marking_id,
        polyline(
            (x, y_min),
            (x, y_max),
        ),
    )


@pytest.fixture
def dimensions():
    return ImageDimensions(
        width=1000,
        height=1000,
    )


@pytest.fixture
def configuration():
    return RoadSpatialConfiguration(
        marking_tolerance_fraction=0.005,
        marking_match_threshold=0.5,
    )


@pytest.fixture
def road_polygon():
    return rectangle(
        0.1,
        0.5,
        0.9,
        1.0,
    )


@pytest.fixture
def road_marking():
    return vertical_marking(
        "marking_1",
        0.5,
        0.6,
        0.9,
    )


@pytest.fixture
def verified_record(
    road_polygon,
    road_marking,
):
    return ImageRoadAnnotation(
        image_id="image_1",
        image_path=Path("image_1.jpg"),
        annotation_status="verified",
        road_visibility="visible",
        marking_visibility="visible",
        road_regions=(
            RoadRegionAnnotation(
                region_id="road_1",
                polygon=road_polygon,
                material="asphalt",
            ),
        ),
        road_markings=(road_marking,),
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
    )


@pytest.fixture
def absent_record():
    return ImageRoadAnnotation(
        image_id="image_2",
        image_path=Path("image_2.jpg"),
        annotation_status="verified",
        road_visibility="absent",
        marking_visibility="absent",
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
        image_notes=("No road or road markings are present."),
    )


# Image dimensions and configuration


def test_image_diagonal():
    result = ImageDimensions(
        width=300,
        height=400,
    )

    assert result.diagonal == pytest.approx(500.0)


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        False,
        100.0,
        "100",
        None,
    ],
)
def test_invalid_dimensions(value):
    with pytest.raises(ValueError):
        ImageDimensions(
            width=value,
            height=100,
        )

    with pytest.raises(ValueError):
        ImageDimensions(
            width=100,
            height=value,
        )


def test_dimensions_immutable(dimensions):
    with pytest.raises(FrozenInstanceError):
        dimensions.width = 500


def test_default_configuration():
    result = RoadSpatialConfiguration()

    assert result.marking_tolerance_fraction == 0.005
    assert result.marking_match_threshold == 0.5


def test_pixel_tolerance(configuration):
    dimensions = ImageDimensions(
        width=300,
        height=400,
    )

    assert configuration.tolerance_pixels(dimensions) == pytest.approx(2.5)


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
        None,
    ],
)
def test_invalid_configuration(value):
    with pytest.raises(ValueError):
        RoadSpatialConfiguration(
            marking_tolerance_fraction=value,
        )

    with pytest.raises(ValueError):
        RoadSpatialConfiguration(
            marking_match_threshold=value,
        )


# Road surface geometry


def test_identical_surface(road_polygon):
    result = evaluate_road_surface(
        (road_polygon,),
        (road_polygon,),
    )

    assert result.intersection_area == pytest.approx(0.4)
    assert result.annotation_area == pytest.approx(0.4)
    assert result.prediction_area == pytest.approx(0.4)
    assert result.union_area == pytest.approx(0.4)
    assert result.true_negative_area == pytest.approx(0.6)

    assert result.false_positive_area == 0.0
    assert result.false_negative_area == 0.0

    assert result.iou == pytest.approx(1.0)
    assert result.dice == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)


def test_partial_surface_overlap():
    annotation = rectangle(
        0.0,
        0.0,
        0.5,
        1.0,
    )

    prediction = rectangle(
        0.25,
        0.0,
        0.75,
        1.0,
    )

    result = evaluate_road_surface(
        (annotation,),
        (prediction,),
    )

    assert result.intersection_area == pytest.approx(0.25)
    assert result.false_positive_area == pytest.approx(0.25)
    assert result.false_negative_area == pytest.approx(0.25)
    assert result.union_area == pytest.approx(0.75)

    assert result.iou == pytest.approx(1 / 3)
    assert result.dice == pytest.approx(0.5)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)


def test_disjoint_surface():
    annotation = rectangle(
        0.0,
        0.0,
        0.4,
        1.0,
    )

    prediction = rectangle(
        0.6,
        0.0,
        1.0,
        1.0,
    )

    result = evaluate_road_surface(
        (annotation,),
        (prediction,),
    )

    assert result.intersection_area == 0.0
    assert result.iou == 0.0
    assert result.dice == 0.0
    assert result.precision == 0.0
    assert result.recall == 0.0


def test_touching_polygon_boundaries():
    annotation = rectangle(
        0.0,
        0.0,
        0.5,
        1.0,
    )

    prediction = rectangle(
        0.5,
        0.0,
        1.0,
        1.0,
    )

    result = evaluate_road_surface(
        (annotation,),
        (prediction,),
    )

    assert result.intersection_area == 0.0
    assert result.union_area == pytest.approx(1.0)
    assert result.iou == 0.0


def test_surface_underprediction():
    annotation = rectangle(
        0.0,
        0.0,
        1.0,
        1.0,
    )

    prediction = rectangle(
        0.0,
        0.0,
        0.5,
        1.0,
    )

    result = evaluate_road_surface(
        (annotation,),
        (prediction,),
    )

    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(0.5)
    assert result.iou == pytest.approx(0.5)
    assert result.dice == pytest.approx(2 / 3)


def test_surface_overprediction():
    annotation = rectangle(
        0.0,
        0.0,
        0.5,
        1.0,
    )

    prediction = rectangle(
        0.0,
        0.0,
        1.0,
        1.0,
    )

    result = evaluate_road_surface(
        (annotation,),
        (prediction,),
    )

    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(1.0)
    assert result.iou == pytest.approx(0.5)


def test_empty_surface_predictions(road_polygon):
    result = evaluate_road_surface(
        (road_polygon,),
        (),
    )

    assert result.annotation_area == pytest.approx(0.4)
    assert result.prediction_area == 0.0
    assert result.false_negative_area == pytest.approx(0.4)
    assert result.iou == 0.0
    assert result.dice == 0.0
    assert result.precision is None
    assert result.recall == 0.0
    assert not result.is_correctly_empty


def test_surface_false_positive(road_polygon):
    result = evaluate_road_surface(
        (),
        (road_polygon,),
    )

    assert result.annotation_area == 0.0
    assert result.prediction_area == pytest.approx(0.4)
    assert result.false_positive_area == pytest.approx(0.4)
    assert result.iou == 0.0
    assert result.precision == 0.0
    assert result.recall is None


def test_correctly_empty_surface():
    result = evaluate_road_surface(
        (),
        (),
    )

    assert result.is_correctly_empty
    assert result.union_area == 0.0
    assert result.true_negative_area == 1.0
    assert result.iou is None
    assert result.dice is None
    assert result.precision is None
    assert result.recall is None


def test_duplicate_surface_geometry(road_polygon):
    result = evaluate_road_surface(
        (road_polygon,),
        (road_polygon, road_polygon),
    )

    assert result.prediction_area == pytest.approx(0.4)
    assert result.iou == pytest.approx(1.0)


def test_overlapping_regions_not_double_counted():
    first = rectangle(
        0.0,
        0.0,
        0.75,
        1.0,
    )

    second = rectangle(
        0.25,
        0.0,
        1.0,
        1.0,
    )

    result = evaluate_road_surface(
        (first, second),
        (first, second),
    )

    assert result.annotation_area == pytest.approx(1.0)
    assert result.prediction_area == pytest.approx(1.0)
    assert result.iou == pytest.approx(1.0)


def test_disconnected_road_regions():
    first = rectangle(
        0.0,
        0.0,
        0.2,
        1.0,
    )

    second = rectangle(
        0.8,
        0.0,
        1.0,
        1.0,
    )

    result = evaluate_road_surface(
        (first, second),
        (first,),
    )

    assert result.annotation_area == pytest.approx(0.4)
    assert result.recall == pytest.approx(0.5)
    assert result.precision == pytest.approx(1.0)


def test_concave_road_polygon():
    polygon = RoadAnnotationPolygon(
        points=(
            RoadAnnotationPoint(0.0, 0.0),
            RoadAnnotationPoint(1.0, 0.0),
            RoadAnnotationPoint(0.5, 0.5),
            RoadAnnotationPoint(1.0, 1.0),
            RoadAnnotationPoint(0.0, 1.0),
        )
    )

    result = evaluate_road_surface(
        (polygon,),
        (polygon,),
    )

    assert result.annotation_area == pytest.approx(0.75)
    assert result.iou == pytest.approx(1.0)


def test_invalid_surface_geometry():
    with pytest.raises(ValueError):
        evaluate_road_surface(
            (),
            ("invalid",),
        )


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        float("nan"),
        float("inf"),
        True,
        "0.1",
    ],
)
def test_invalid_surface_metric_values(value):
    with pytest.raises(ValueError):
        RoadSurfaceMetrics(
            intersection_area=value,
            false_positive_area=0.0,
            false_negative_area=0.0,
        )


def test_surface_area_cannot_exceed_image():
    with pytest.raises(ValueError):
        RoadSurfaceMetrics(
            intersection_area=0.5,
            false_positive_area=0.4,
            false_negative_area=0.4,
        )


# Marking localization


def test_identical_marking(
    road_marking,
    dimensions,
):
    result = evaluate_marking_localization(
        (road_marking,),
        (road_marking,),
        dimensions,
    )

    assert result.annotation_length_pixels == pytest.approx(300)
    assert result.prediction_length_pixels == pytest.approx(300)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)


def test_marking_inside_tolerance(dimensions):
    annotation = vertical_marking(
        "a",
        0.5,
    )

    prediction = vertical_marking(
        "p",
        0.503,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)


def test_marking_outside_tolerance(dimensions):
    annotation = vertical_marking(
        "a",
        0.5,
    )

    prediction = vertical_marking(
        "p",
        0.52,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_partial_marking_coverage(dimensions):
    annotation = vertical_marking(
        "a",
        0.5,
        0.2,
        0.8,
    )

    prediction = vertical_marking(
        "p",
        0.5,
        0.2,
        0.5,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    expected_recall = (300 + result.tolerance_pixels) / 600

    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(expected_recall)

    assert result.f1 == pytest.approx(2 * expected_recall / (1 + expected_recall))


def test_reversed_polyline_direction(dimensions):
    annotation = marking(
        "a",
        polyline(
            (0.5, 0.2),
            (0.5, 0.8),
        ),
    )

    prediction = marking(
        "p",
        polyline(
            (0.5, 0.8),
            (0.5, 0.2),
        ),
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    assert result.f1 == pytest.approx(1.0)


def test_dashed_marking_preserves_gaps(dimensions):
    annotation = marking(
        "a",
        polyline(
            (0.5, 0.2),
            (0.5, 0.3),
        ),
        polyline(
            (0.5, 0.7),
            (0.5, 0.8),
        ),
    )

    result = evaluate_marking_localization(
        (annotation,),
        (annotation,),
        dimensions,
    )

    assert result.annotation_length_pixels == pytest.approx(200)
    assert result.prediction_length_pixels == pytest.approx(200)
    assert result.f1 == pytest.approx(1.0)


def test_solid_prediction_over_dashed_marking(
    dimensions,
):
    annotation = marking(
        "a",
        polyline(
            (0.5, 0.2),
            (0.5, 0.3),
        ),
        polyline(
            (0.5, 0.7),
            (0.5, 0.8),
        ),
    )

    prediction = vertical_marking(
        "p",
        0.5,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    expected_precision = (200 + 2 * result.tolerance_pixels) / 600

    assert result.recall == pytest.approx(1.0)
    assert result.precision == pytest.approx(expected_precision)

    assert result.precision < 0.5


def test_duplicate_line_geometry_not_double_counted(
    road_marking,
    dimensions,
):
    duplicate = replace(
        road_marking,
        marking_id="duplicate",
    )

    result = evaluate_marking_localization(
        (road_marking,),
        (road_marking, duplicate),
        dimensions,
    )

    assert result.prediction_length_pixels == pytest.approx(300)
    assert result.f1 == pytest.approx(1.0)


def test_empty_marking_predictions(
    road_marking,
    dimensions,
):
    result = evaluate_marking_localization(
        (road_marking,),
        (),
        dimensions,
    )

    assert result.precision is None
    assert result.recall == 0.0
    assert result.f1 == 0.0

    assert result.unmatched_annotation_length_pixels == pytest.approx(300)


def test_marking_false_positive(
    road_marking,
    dimensions,
):
    result = evaluate_marking_localization(
        (),
        (road_marking,),
        dimensions,
    )

    assert result.precision == 0.0
    assert result.recall is None
    assert result.f1 == 0.0

    assert result.unmatched_prediction_length_pixels == pytest.approx(300)


def test_correctly_empty_marking_localization(
    dimensions,
):
    result = evaluate_marking_localization(
        (),
        (),
        dimensions,
    )

    assert result.is_correctly_empty
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None


def test_marking_aspect_ratio_correction():
    dimensions = ImageDimensions(
        width=2000,
        height=500,
    )

    annotation = vertical_marking(
        "a",
        0.5,
    )

    prediction = vertical_marking(
        "p",
        0.506,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
    )

    assert result.annotation_length_pixels == pytest.approx(300)

    assert result.tolerance_pixels < 12.0
    assert result.f1 == 0.0


def test_horizontal_marking_pixel_length():
    dimensions = ImageDimensions(
        width=2000,
        height=500,
    )

    annotation = marking(
        "a",
        polyline(
            (0.2, 0.5),
            (0.8, 0.5),
        ),
    )

    result = evaluate_marking_localization(
        (annotation,),
        (annotation,),
        dimensions,
    )

    assert result.annotation_length_pixels == pytest.approx(1200)


def test_resolution_invariance():
    annotation = vertical_marking(
        "a",
        0.5,
    )

    prediction = vertical_marking(
        "p",
        0.503,
        0.2,
        0.7,
    )

    first = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        ImageDimensions(1000, 500),
    )

    second = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        ImageDimensions(2000, 1000),
    )

    assert first.precision == pytest.approx(second.precision)

    assert first.recall == pytest.approx(second.recall)

    assert first.f1 == pytest.approx(second.f1)

    assert second.tolerance_pixels == pytest.approx(2 * first.tolerance_pixels)


def test_configurable_tolerance(dimensions):
    annotation = vertical_marking(
        "a",
        0.5,
    )

    prediction = vertical_marking(
        "p",
        0.52,
    )

    result = evaluate_marking_localization(
        (annotation,),
        (prediction,),
        dimensions,
        RoadSpatialConfiguration(
            marking_tolerance_fraction=0.02,
        ),
    )

    assert result.f1 == pytest.approx(1.0)


def test_invalid_covered_annotation_length():
    with pytest.raises(ValueError):
        MarkingLocalizationMetrics(
            annotation_length_pixels=100,
            prediction_length_pixels=100,
            covered_annotation_length_pixels=101,
            covered_prediction_length_pixels=100,
            tolerance_pixels=5,
        )


def test_invalid_covered_prediction_length():
    with pytest.raises(ValueError):
        MarkingLocalizationMetrics(
            annotation_length_pixels=100,
            prediction_length_pixels=100,
            covered_annotation_length_pixels=100,
            covered_prediction_length_pixels=101,
            tolerance_pixels=5,
        )


def test_zero_tolerance_rejected():
    with pytest.raises(ValueError):
        MarkingLocalizationMetrics(
            annotation_length_pixels=100,
            prediction_length_pixels=100,
            covered_annotation_length_pixels=100,
            covered_prediction_length_pixels=100,
            tolerance_pixels=0,
        )


# Marking instance matching


def test_perfect_marking_match(
    road_marking,
    dimensions,
):
    result = match_road_markings(
        (road_marking,),
        (road_marking,),
        dimensions,
    )

    assert result.true_positives == 1
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    assert result.mean_matched_score == pytest.approx(1.0)

    assert result.matches[0].annotation_index == 0
    assert result.matches[0].prediction_index == 0


def test_duplicate_marking_prediction(
    road_marking,
    dimensions,
):
    duplicate = replace(
        road_marking,
        marking_id="duplicate",
    )

    result = match_road_markings(
        (road_marking,),
        (road_marking, duplicate),
        dimensions,
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 0

    assert result.precision == 0.5
    assert result.recall == 1.0
    assert result.f1 == pytest.approx(2 / 3)


def test_unmatched_marking_indices(dimensions):
    annotations = (
        vertical_marking("a1", 0.2),
        vertical_marking("a2", 0.5),
    )

    predictions = (
        vertical_marking("p1", 0.5),
        vertical_marking("p2", 0.8),
    )

    result = match_road_markings(
        annotations,
        predictions,
        dimensions,
    )

    assert result.true_positives == 1

    assert result.matches[0].annotation_index == 1
    assert result.matches[0].prediction_index == 0

    assert result.unmatched_annotation_indices == (0,)
    assert result.unmatched_prediction_indices == (1,)


def test_matching_ignores_categorical_attributes(
    road_marking,
    dimensions,
):
    prediction = replace(
        road_marking,
        marking_id="prediction",
        color="yellow",
        pattern="dashed",
        role="edge",
    )

    result = match_road_markings(
        (road_marking,),
        (prediction,),
        dimensions,
    )

    assert result.true_positives == 1
    assert result.f1 == 1.0


def test_matching_ignores_marking_ids(dimensions):
    annotation = vertical_marking(
        "annotation",
        0.5,
    )

    prediction = vertical_marking(
        "prediction",
        0.5,
    )

    result = match_road_markings(
        (annotation,),
        (prediction,),
        dimensions,
    )

    assert result.true_positives == 1


def test_maximum_cardinality_matching(dimensions):
    annotations = (
        vertical_marking("a1", 0.500),
        vertical_marking("a2", 0.506),
    )

    predictions = (
        vertical_marking("p1", 0.503),
        vertical_marking("p2", 0.495),
    )

    result = match_road_markings(
        annotations,
        predictions,
        dimensions,
    )

    assert result.true_positives == 2
    assert result.false_positives == 0
    assert result.false_negatives == 0

    pairs = {
        (
            match.annotation_index,
            match.prediction_index,
        )
        for match in result.matches
    }

    assert pairs == {
        (0, 1),
        (1, 0),
    }


def test_matching_threshold_rejects_partial_line(
    dimensions,
):
    annotation = vertical_marking(
        "a",
        0.5,
        0.2,
        0.8,
    )

    prediction = vertical_marking(
        "p",
        0.5,
        0.2,
        0.5,
    )

    result = match_road_markings(
        (annotation,),
        (prediction,),
        dimensions,
        RoadSpatialConfiguration(
            marking_match_threshold=0.9,
        ),
    )

    assert result.true_positives == 0
    assert result.false_positives == 1
    assert result.false_negatives == 1


def test_matching_threshold_accepts_partial_line(
    dimensions,
):
    annotation = vertical_marking(
        "a",
        0.5,
        0.2,
        0.8,
    )

    prediction = vertical_marking(
        "p",
        0.5,
        0.2,
        0.5,
    )

    result = match_road_markings(
        (annotation,),
        (prediction,),
        dimensions,
        RoadSpatialConfiguration(
            marking_match_threshold=0.5,
        ),
    )

    assert result.true_positives == 1


def test_empty_matching(dimensions):
    result = match_road_markings(
        (),
        (),
        dimensions,
    )

    assert result.is_correctly_empty
    assert result.true_positives == 0
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None
    assert result.mean_matched_score is None


def test_matching_without_predictions(
    road_marking,
    dimensions,
):
    result = match_road_markings(
        (road_marking,),
        (),
        dimensions,
    )

    assert result.false_negatives == 1
    assert result.false_positives == 0
    assert result.precision is None
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_matching_without_annotations(
    road_marking,
    dimensions,
):
    result = match_road_markings(
        (),
        (road_marking,),
        dimensions,
    )

    assert result.false_positives == 1
    assert result.false_negatives == 0
    assert result.precision == 0.0
    assert result.recall is None
    assert result.f1 == 0.0


def test_duplicate_annotation_ids_rejected(
    road_marking,
    dimensions,
):
    with pytest.raises(
        ValueError,
        match="Duplicate annotation",
    ):
        match_road_markings(
            (road_marking, road_marking),
            (),
            dimensions,
        )


def test_duplicate_prediction_ids_rejected(
    road_marking,
    dimensions,
):
    with pytest.raises(
        ValueError,
        match="Duplicate prediction",
    ):
        match_road_markings(
            (),
            (road_marking, road_marking),
            dimensions,
        )


def test_matching_is_deterministic(dimensions):
    annotations = (
        vertical_marking("a1", 0.5),
        vertical_marking("a2", 0.6),
    )

    predictions = (
        vertical_marking("p1", 0.6),
        vertical_marking("p2", 0.5),
    )

    first = match_road_markings(
        annotations,
        predictions,
        dimensions,
    )

    second = match_road_markings(
        annotations,
        predictions,
        dimensions,
    )

    assert first == second


# Image-level spatial evaluation


def test_verified_image_evaluation(
    verified_record,
    road_polygon,
    road_marking,
    dimensions,
):
    result = evaluate_image_road_spatial(
        annotation=verified_record,
        dimensions=dimensions,
        predicted_road_polygons=(road_polygon,),
        predicted_markings=(road_marking,),
    )

    assert result.image_id == "image_1"
    assert result.dimensions == dimensions
    assert result.road_evaluated
    assert result.markings_evaluated
    assert result.road_status == "evaluated"
    assert result.marking_status == "evaluated"

    assert result.road_surface is not None
    assert result.marking_localization is not None
    assert result.marking_matching is not None

    assert result.road_surface.iou == pytest.approx(1.0)

    assert result.marking_localization.f1 == pytest.approx(1.0)

    assert result.marking_matching.true_positives == 1


def test_pending_image_rejected(dimensions):
    annotation = ImageRoadAnnotation(
        image_id="pending",
        image_path=Path("pending.jpg"),
        annotation_status="pending",
    )

    with pytest.raises(
        ValueError,
        match="verified",
    ):
        evaluate_image_road_spatial(
            annotation,
            dimensions,
            (),
            (),
        )


def test_review_required_image_rejected(
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        annotation_status="review_required",
    )

    with pytest.raises(
        ValueError,
        match="verified",
    ):
        evaluate_image_road_spatial(
            annotation,
            dimensions,
            (),
            (),
        )


def test_absent_features_correctly_empty(
    absent_record,
    dimensions,
):
    result = evaluate_image_road_spatial(
        absent_record,
        dimensions,
        (),
        (),
    )

    assert result.road_evaluated
    assert result.markings_evaluated

    assert result.road_surface is not None
    assert result.marking_localization is not None
    assert result.marking_matching is not None

    assert result.road_surface.is_correctly_empty
    assert result.marking_localization.is_correctly_empty
    assert result.marking_matching.is_correctly_empty


def test_absent_features_false_positives(
    absent_record,
    road_polygon,
    road_marking,
    dimensions,
):
    result = evaluate_image_road_spatial(
        absent_record,
        dimensions,
        (road_polygon,),
        (road_marking,),
    )

    assert result.road_surface is not None
    assert result.marking_matching is not None

    assert result.road_surface.iou == 0.0
    assert result.road_surface.false_positive_area > 0.0
    assert result.marking_matching.false_positives == 1


def test_missing_predictions(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_spatial(
        verified_record,
        dimensions,
        None,
        None,
    )

    assert not result.road_evaluated
    assert not result.markings_evaluated

    assert result.road_status == "missing_prediction"
    assert result.marking_status == "missing_prediction"

    assert result.road_surface is None
    assert result.marking_localization is None
    assert result.marking_matching is None


def test_empty_predictions_are_not_missing(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_spatial(
        verified_record,
        dimensions,
        (),
        (),
    )

    assert result.road_evaluated
    assert result.markings_evaluated

    assert result.road_surface is not None
    assert result.marking_matching is not None

    assert result.road_surface.iou == 0.0
    assert result.marking_matching.false_negatives == 1


def test_independent_prediction_availability(
    verified_record,
    road_polygon,
    dimensions,
):
    result = evaluate_image_road_spatial(
        verified_record,
        dimensions,
        (road_polygon,),
        None,
    )

    assert result.road_evaluated
    assert not result.markings_evaluated

    assert result.road_status == "evaluated"
    assert result.marking_status == "missing_prediction"


@pytest.mark.parametrize(
    "visibility",
    [
        "uncertain",
        "not_visible",
    ],
)
def test_non_evaluable_marking_visibility(
    verified_record,
    road_polygon,
    road_marking,
    dimensions,
    visibility,
):
    annotation = replace(
        verified_record,
        marking_visibility=visibility,
        road_markings=(),
        image_notes="Marking visibility is insufficient.",
    )

    result = evaluate_image_road_spatial(
        annotation,
        dimensions,
        (road_polygon,),
        (road_marking,),
    )

    assert result.road_evaluated
    assert not result.markings_evaluated

    assert result.marking_status == f"excluded_{visibility}"


@pytest.mark.parametrize(
    "visibility",
    [
        "uncertain",
        "not_visible",
    ],
)
def test_non_evaluable_road_visibility(
    absent_record,
    road_polygon,
    dimensions,
    visibility,
):
    annotation = replace(
        absent_record,
        road_visibility=visibility,
        marking_visibility="not_visible",
        image_notes="Road visibility is insufficient.",
    )

    result = evaluate_image_road_spatial(
        annotation,
        dimensions,
        (road_polygon,),
        (),
    )

    assert not result.road_evaluated
    assert not result.markings_evaluated

    assert result.road_status == f"excluded_{visibility}"
    assert result.marking_status == "excluded_not_visible"


def test_uncertain_geometry_excluded(
    verified_record,
    road_polygon,
    road_marking,
    dimensions,
):
    annotation = replace(
        verified_record,
        road_visibility="uncertain",
        marking_visibility="uncertain",
        image_notes="Geometry is only partially reliable.",
    )

    result = evaluate_image_road_spatial(
        annotation,
        dimensions,
        (road_polygon,),
        (road_marking,),
    )

    assert result.road_surface is None
    assert result.marking_localization is None
    assert result.marking_matching is None


def test_image_configuration_preserved(
    verified_record,
    dimensions,
    configuration,
):
    result = evaluate_image_road_spatial(
        verified_record,
        dimensions,
        (),
        (),
        configuration,
    )

    assert result.configuration == configuration
