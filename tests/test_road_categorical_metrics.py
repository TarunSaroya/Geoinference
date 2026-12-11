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
from src.evaluation.road_categorical_metrics import (
    ROAD_CATEGORICAL_ATTRIBUTES,
    CategoricalMetrics,
    CategoricalObservation,
    RoadCategoricalConfiguration,
    evaluate_dataset_road_categorical,
    evaluate_image_road_categorical,
    match_road_regions,
    summarize_categorical_observations,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    RoadSpatialConfiguration,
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


def region(
    region_id,
    x_min=0.1,
    x_max=0.9,
    material="asphalt",
):
    return RoadRegionAnnotation(
        region_id=region_id,
        polygon=rectangle(
            x_min,
            0.5,
            x_max,
            1.0,
        ),
        material=material,
        notes="Synthetic road region.",
    )


def marking(
    marking_id,
    x=0.5,
    color="yellow",
    pattern="dashed",
    role="center",
):
    return RoadMarkingAnnotation(
        marking_id=marking_id,
        polylines=(
            RoadAnnotationPolyline(
                points=(
                    RoadAnnotationPoint(x, 0.6),
                    RoadAnnotationPoint(x, 0.9),
                )
            ),
        ),
        color=color,
        pattern=pattern,
        role=role,
        notes="Synthetic marking.",
    )


@pytest.fixture
def dimensions():
    return ImageDimensions(
        width=1000,
        height=1000,
    )


@pytest.fixture
def verified_record():
    return ImageRoadAnnotation(
        image_id="image_1",
        image_path=Path("image_1.jpg"),
        annotation_status="verified",
        road_visibility="visible",
        marking_visibility="visible",
        road_regions=(region("road_1"),),
        road_markings=(marking("marking_1"),),
        driving_side=DrivingSideAnnotation(
            side="right",
            notes="Synthetic opposing traffic evidence.",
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
        image_notes="No visible road infrastructure.",
    )


@pytest.fixture
def perfect_evaluation(
    verified_record,
    dimensions,
):
    return evaluate_image_road_categorical(
        annotation=verified_record,
        dimensions=dimensions,
        predicted_road_visibility="visible",
        predicted_marking_visibility="visible",
        predicted_regions=verified_record.road_regions,
        predicted_markings=verified_record.road_markings,
        predicted_driving_side="right",
    )


# Configuration


def test_default_configuration():
    configuration = RoadCategoricalConfiguration()

    assert configuration.region_match_threshold == 0.5

    assert isinstance(
        configuration.spatial_configuration,
        RoadSpatialConfiguration,
    )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -0.1,
        1.1,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        "0.5",
        None,
    ],
)
def test_invalid_region_threshold(value):
    with pytest.raises(ValueError):
        RoadCategoricalConfiguration(
            region_match_threshold=value,
        )


def test_invalid_spatial_configuration():
    with pytest.raises(ValueError):
        RoadCategoricalConfiguration(
            spatial_configuration="invalid",
        )


def test_configuration_immutable():
    configuration = RoadCategoricalConfiguration()

    with pytest.raises(FrozenInstanceError):
        configuration.region_match_threshold = 0.7


# Individual categorical observations


@pytest.mark.parametrize(
    (
        "reference",
        "prediction",
        "matched",
        "available",
        "expected",
    ),
    [
        ("yellow", "yellow", True, True, "correct"),
        ("yellow", "white", True, True, "incorrect"),
        ("yellow", "unknown", True, True, "abstained"),
        ("yellow", None, True, True, "abstained"),
        ("yellow", None, False, True, "missed_detection"),
        ("yellow", None, False, False, "missing_prediction"),
        ("unknown", "yellow", True, True, "excluded_reference"),
        ("uncertain", None, False, True, "excluded_reference"),
        ("not_visible", None, False, False, "excluded_reference"),
        ("indeterminate", None, True, False, "excluded_reference"),
    ],
)
def test_observation_status(
    reference,
    prediction,
    matched,
    available,
    expected,
):
    observation = CategoricalObservation(
        attribute="marking_color",
        reference=reference,
        prediction=prediction,
        detection_matched=matched,
        prediction_available=available,
    )

    assert observation.status == expected


def test_invalid_attribute():
    with pytest.raises(ValueError):
        CategoricalObservation(
            attribute="invalid",
            reference="yellow",
            prediction="yellow",
        )


@pytest.mark.parametrize(
    "value",
    ["", " ", None, 1],
)
def test_invalid_reference(value):
    with pytest.raises(ValueError):
        CategoricalObservation(
            attribute="marking_color",
            reference=value,
            prediction="yellow",
        )


@pytest.mark.parametrize(
    "value",
    ["", " ", 1, True],
)
def test_invalid_prediction(value):
    with pytest.raises(ValueError):
        CategoricalObservation(
            attribute="marking_color",
            reference="yellow",
            prediction=value,
        )


def test_unmatched_classification_rejected():
    with pytest.raises(
        ValueError,
        match="Unmatched",
    ):
        CategoricalObservation(
            attribute="marking_color",
            reference="yellow",
            prediction="yellow",
            detection_matched=False,
        )


def test_unavailable_classification_rejected():
    with pytest.raises(
        ValueError,
        match="Unavailable",
    ):
        CategoricalObservation(
            attribute="marking_color",
            reference="yellow",
            prediction="yellow",
            prediction_available=False,
        )


@pytest.mark.parametrize(
    "field",
    [
        "detection_matched",
        "prediction_available",
    ],
)
def test_boolean_flags_required(field):
    values = {
        "attribute": "marking_color",
        "reference": "yellow",
        "prediction": None,
        field: 1,
    }

    with pytest.raises(ValueError):
        CategoricalObservation(**values)


# Metric summaries


def test_empty_summary():
    metrics = summarize_categorical_observations(
        "marking_color",
        (),
    )

    assert metrics.total_count == 0
    assert metrics.evaluable_count == 0
    assert metrics.classification_accuracy is None
    assert metrics.classification_coverage is None
    assert metrics.end_to_end_accuracy is None
    assert metrics.detection_coverage is None
    assert metrics.abstention_rate is None
    assert metrics.reference_coverage is None


def test_all_references_excluded():
    observations = (
        CategoricalObservation(
            "marking_color",
            "unknown",
            "yellow",
        ),
        CategoricalObservation(
            "marking_color",
            "uncertain",
            None,
        ),
    )

    metrics = summarize_categorical_observations(
        "marking_color",
        observations,
    )

    assert metrics.total_count == 2
    assert metrics.excluded_reference_count == 2
    assert metrics.evaluable_count == 0
    assert metrics.reference_coverage == 0.0
    assert metrics.classification_accuracy is None
    assert metrics.end_to_end_accuracy is None


def test_mixed_metric_summary():
    observations = (
        CategoricalObservation(
            "marking_color",
            "yellow",
            "yellow",
        ),
        CategoricalObservation(
            "marking_color",
            "white",
            "white",
        ),
        CategoricalObservation(
            "marking_color",
            "yellow",
            "white",
        ),
        CategoricalObservation(
            "marking_color",
            "white",
            "unknown",
        ),
        CategoricalObservation(
            "marking_color",
            "yellow",
            None,
            detection_matched=False,
        ),
        CategoricalObservation(
            "marking_color",
            "yellow",
            None,
            detection_matched=False,
            prediction_available=False,
        ),
        CategoricalObservation(
            "marking_color",
            "unknown",
            "yellow",
        ),
    )

    metrics = summarize_categorical_observations(
        "marking_color",
        observations,
    )

    assert metrics.correct_count == 2
    assert metrics.incorrect_count == 1
    assert metrics.abstained_count == 1
    assert metrics.missed_detection_count == 1
    assert metrics.missing_prediction_count == 1
    assert metrics.excluded_reference_count == 1

    assert metrics.classified_count == 3
    assert metrics.matched_count == 4
    assert metrics.evaluable_count == 6
    assert metrics.total_count == 7

    assert metrics.classification_accuracy == pytest.approx(2 / 3)

    assert metrics.classification_coverage == pytest.approx(3 / 6)

    assert metrics.conditional_classification_coverage == (pytest.approx(3 / 4))

    assert metrics.detection_coverage == pytest.approx(4 / 6)

    assert metrics.end_to_end_accuracy == pytest.approx(2 / 6)

    assert metrics.abstention_rate == pytest.approx(1 / 4)

    assert metrics.missing_prediction_rate == pytest.approx(1 / 6)

    assert metrics.reference_coverage == pytest.approx(6 / 7)


def test_accuracy_does_not_hide_missed_detections():
    observations = (
        CategoricalObservation(
            "marking_color",
            "yellow",
            "yellow",
        ),
        *(
            CategoricalObservation(
                "marking_color",
                "yellow",
                None,
                detection_matched=False,
            )
            for _ in range(4)
        ),
    )

    metrics = summarize_categorical_observations(
        "marking_color",
        observations,
    )

    assert metrics.classification_accuracy == 1.0
    assert metrics.classification_coverage == 0.2
    assert metrics.detection_coverage == 0.2
    assert metrics.end_to_end_accuracy == 0.2


def test_confusion_entries():
    observations = (
        CategoricalObservation(
            "marking_color",
            "yellow",
            "white",
        ),
        CategoricalObservation(
            "marking_color",
            "yellow",
            "white",
        ),
        CategoricalObservation(
            "marking_color",
            "white",
            "white",
        ),
        CategoricalObservation(
            "marking_color",
            "yellow",
            "unknown",
        ),
    )

    metrics = summarize_categorical_observations(
        "marking_color",
        observations,
    )

    confusion = {
        (
            entry.reference,
            entry.prediction,
        ): entry.count
        for entry in metrics.confusion_entries
    }

    assert confusion == {
        ("yellow", "white"): 2,
        ("white", "white"): 1,
    }


def test_mixed_attributes_rejected():
    observations = (
        CategoricalObservation(
            "marking_color",
            "yellow",
            "yellow",
        ),
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        summarize_categorical_observations(
            "marking_pattern",
            observations,
        )


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "1"],
)
def test_invalid_metric_counts(value):
    with pytest.raises(ValueError):
        CategoricalMetrics(
            attribute="marking_color",
            correct_count=value,
            incorrect_count=0,
            abstained_count=0,
            missed_detection_count=0,
            missing_prediction_count=0,
            excluded_reference_count=0,
        )


# Road region matching


def test_identical_region_matching():
    result = match_road_regions(
        (region("a"),),
        (region("p"),),
    )

    assert result.true_positives == 1
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.matches[0].iou == pytest.approx(1.0)


def test_region_matching_ignores_material():
    result = match_road_regions(
        (region("a", material="asphalt"),),
        (region("p", material="gravel"),),
    )

    assert result.true_positives == 1


def test_disjoint_regions():
    result = match_road_regions(
        (region("a", 0.0, 0.3),),
        (region("p", 0.7, 1.0),),
    )

    assert result.true_positives == 0
    assert result.false_positives == 1
    assert result.false_negatives == 1


def test_duplicate_region_prediction():
    result = match_road_regions(
        (region("a"),),
        (
            region("p1"),
            region("p2"),
        ),
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 0


def test_region_matching_threshold():
    annotations = (region("a", 0.0, 0.8),)

    predictions = (region("p", 0.0, 0.4),)

    accepted = match_road_regions(
        annotations,
        predictions,
        RoadCategoricalConfiguration(
            region_match_threshold=0.4,
        ),
    )

    rejected = match_road_regions(
        annotations,
        predictions,
        RoadCategoricalConfiguration(
            region_match_threshold=0.6,
        ),
    )

    assert accepted.true_positives == 1
    assert rejected.true_positives == 0


def test_maximum_cardinality_region_matching():
    annotations = (
        region("a1", 0.0, 0.6),
        region("a2", 0.4, 1.0),
    )

    predictions = (
        region("p1", 0.2, 0.8),
        region("p2", 0.0, 0.4),
    )

    result = match_road_regions(
        annotations,
        predictions,
        RoadCategoricalConfiguration(
            region_match_threshold=0.49,
        ),
    )

    assert result.true_positives == 2

    assert {
        (
            match.annotation_index,
            match.prediction_index,
        )
        for match in result.matches
    } == {
        (0, 1),
        (1, 0),
    }


def test_empty_region_matching():
    result = match_road_regions(
        (),
        (),
    )

    assert result.true_positives == 0
    assert result.false_positives == 0
    assert result.false_negatives == 0


def test_region_matching_without_predictions():
    result = match_road_regions(
        (region("a"),),
        (),
    )

    assert result.false_negatives == 1


def test_region_matching_without_annotations():
    result = match_road_regions(
        (),
        (region("p"),),
    )

    assert result.false_positives == 1


@pytest.mark.parametrize(
    "side",
    ["annotation", "prediction"],
)
def test_duplicate_region_ids_rejected(side):
    regions = (
        region("duplicate"),
        region("duplicate"),
    )

    annotations = regions if side == "annotation" else ()

    predictions = regions if side == "prediction" else ()

    with pytest.raises(
        ValueError,
        match=f"Duplicate {side}",
    ):
        match_road_regions(
            annotations,
            predictions,
        )


def test_invalid_region_type():
    with pytest.raises(ValueError):
        match_road_regions(
            (),
            ("invalid",),
        )


def test_region_matching_deterministic():
    annotations = (
        region("a1"),
        region("a2"),
    )

    predictions = (
        region("p1"),
        region("p2"),
    )

    assert match_road_regions(
        annotations,
        predictions,
    ) == match_road_regions(
        annotations,
        predictions,
    )


# Image-level categorical evaluation


def test_perfect_image_evaluation(perfect_evaluation):
    assert perfect_evaluation.image_id == "image_1"
    assert perfect_evaluation.region_status == "evaluated"
    assert perfect_evaluation.marking_status == "evaluated"

    assert len(perfect_evaluation.metrics) == 7

    for metrics in perfect_evaluation.metrics:
        assert metrics.correct_count == 1
        assert metrics.classification_accuracy == 1.0
        assert metrics.classification_coverage == 1.0
        assert metrics.end_to_end_accuracy == 1.0


def test_incorrect_attributes(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
        predicted_road_visibility="absent",
        predicted_marking_visibility="absent",
        predicted_regions=(region("p", material="gravel"),),
        predicted_markings=(
            marking(
                "p",
                color="white",
                pattern="solid",
                role="edge",
            ),
        ),
        predicted_driving_side="left",
    )

    for metrics in result.metrics:
        assert metrics.incorrect_count == 1
        assert metrics.classification_accuracy == 0.0
        assert metrics.classification_coverage == 1.0
        assert metrics.end_to_end_accuracy == 0.0


def test_missing_predictions(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
    )

    assert result.region_status == "missing_prediction"
    assert result.marking_status == "missing_prediction"

    for metrics in result.metrics:
        assert metrics.missing_prediction_count == 1
        assert metrics.classification_accuracy is None
        assert metrics.classification_coverage == 0.0
        assert metrics.end_to_end_accuracy == 0.0


def test_empty_geometry_predictions(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
        predicted_regions=(),
        predicted_markings=(),
    )

    for attribute in (
        "road_material",
        "marking_color",
        "marking_pattern",
        "marking_role",
    ):
        metrics = result.get_metrics(attribute)

        assert metrics.missed_detection_count == 1
        assert metrics.missing_prediction_count == 0
        assert metrics.end_to_end_accuracy == 0.0


def test_explicit_abstentions(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
        predicted_road_visibility="unknown",
        predicted_marking_visibility="uncertain",
        predicted_regions=(region("p", material="unknown"),),
        predicted_markings=(
            marking(
                "p",
                color="unknown",
                pattern="unknown",
                role="unknown",
            ),
        ),
        predicted_driving_side="indeterminate",
    )

    for metrics in result.metrics:
        assert metrics.abstained_count == 1
        assert metrics.missing_prediction_count == 0
        assert metrics.classification_accuracy is None
        assert metrics.end_to_end_accuracy == 0.0


def test_unknown_reference_material(
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        road_regions=(region("a", material="unknown"),),
    )

    result = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_regions=(region("p", material="asphalt"),),
    )

    metrics = result.get_metrics("road_material")

    assert metrics.excluded_reference_count == 1
    assert metrics.evaluable_count == 0
    assert metrics.end_to_end_accuracy is None


@pytest.mark.parametrize(
    ("field", "attribute"),
    [
        ("color", "marking_color"),
        ("pattern", "marking_pattern"),
        ("role", "marking_role"),
    ],
)
def test_unknown_reference_marking_attribute(
    verified_record,
    dimensions,
    field,
    attribute,
):
    annotation = replace(
        verified_record,
        road_markings=(
            replace(
                verified_record.road_markings[0],
                **{field: "unknown"},
            ),
        ),
    )

    result = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_markings=(marking("p"),),
    )

    metrics = result.get_metrics(attribute)

    assert metrics.excluded_reference_count == 1
    assert metrics.evaluable_count == 0


def test_indeterminate_driving_side(
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
    )

    result = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_driving_side="left",
    )

    metrics = result.get_metrics("driving_side")

    assert metrics.excluded_reference_count == 1
    assert metrics.end_to_end_accuracy is None


def test_absent_road_and_markings(
    absent_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        absent_record,
        dimensions,
        predicted_road_visibility="absent",
        predicted_marking_visibility="absent",
        predicted_regions=(),
        predicted_markings=(),
    )

    assert result.get_metrics("road_visibility").end_to_end_accuracy == 1.0

    assert result.get_metrics("marking_visibility").end_to_end_accuracy == 1.0

    assert result.get_metrics("road_material").evaluable_count == 0

    assert result.get_metrics("marking_color").evaluable_count == 0


def test_false_positive_geometry(
    absent_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        absent_record,
        dimensions,
        predicted_road_visibility="visible",
        predicted_marking_visibility="visible",
        predicted_regions=(region("p"),),
        predicted_markings=(marking("p"),),
    )

    assert result.unmatched_predicted_region_count == 1
    assert result.unmatched_predicted_marking_count == 1

    assert result.get_metrics("road_visibility").incorrect_count == 1

    assert result.get_metrics("marking_visibility").incorrect_count == 1


def test_duplicate_predictions_counted(
    verified_record,
    dimensions,
):
    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
        predicted_regions=(
            region("p1"),
            region("p2"),
        ),
        predicted_markings=(
            marking("p1"),
            marking("p2"),
        ),
    )

    assert result.unmatched_predicted_region_count == 1
    assert result.unmatched_predicted_marking_count == 1

    assert result.get_metrics("road_material").correct_count == 1

    assert result.get_metrics("marking_color").correct_count == 1


def test_uncertain_marking_geometry_excluded(
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        marking_visibility="uncertain",
        image_notes="Marking visibility is uncertain due to blur.",
    )

    result = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_markings=(marking("p"),),
    )

    assert result.marking_status == "excluded_uncertain"

    for attribute in (
        "marking_color",
        "marking_pattern",
        "marking_role",
    ):
        metrics = result.get_metrics(attribute)

        assert metrics.excluded_reference_count == 1
        assert metrics.evaluable_count == 0


def test_uncertain_road_geometry_excluded(
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        road_visibility="uncertain",
        image_notes="Road boundaries are uncertain due to occlusion.",
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
    )

    result = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_regions=(region("p"),),
    )

    assert result.region_status == "excluded_uncertain"

    metrics = result.get_metrics("road_material")

    assert metrics.excluded_reference_count == 1
    assert metrics.evaluable_count == 0


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "review_required",
    ],
)
def test_unverified_annotation_rejected(
    dimensions,
    status,
):
    annotation = ImageRoadAnnotation(
        image_id="unverified",
        image_path=Path("unverified.jpg"),
        annotation_status=status,
    )

    with pytest.raises(
        ValueError,
        match="verified",
    ):
        evaluate_image_road_categorical(
            annotation,
            dimensions,
        )


@pytest.mark.parametrize(
    "field",
    [
        "predicted_road_visibility",
        "predicted_marking_visibility",
        "predicted_driving_side",
    ],
)
def test_invalid_image_prediction_label(
    verified_record,
    dimensions,
    field,
):
    with pytest.raises(ValueError):
        evaluate_image_road_categorical(
            verified_record,
            dimensions,
            **{field: "invalid"},
        )


def test_geometry_matching_configuration_preserved(
    verified_record,
    dimensions,
):
    configuration = RoadCategoricalConfiguration(
        region_match_threshold=0.7,
        spatial_configuration=RoadSpatialConfiguration(
            marking_match_threshold=0.8,
        ),
    )

    result = evaluate_image_road_categorical(
        verified_record,
        dimensions,
        configuration=configuration,
    )

    assert result.configuration == configuration


def test_unsupported_image_metric(perfect_evaluation):
    with pytest.raises(ValueError):
        perfect_evaluation.get_metrics("invalid")


# Dataset-level aggregation


def test_single_image_aggregation(perfect_evaluation):
    result = evaluate_dataset_road_categorical(
        (perfect_evaluation,),
    )

    assert result.image_count == 1
    assert result.metrics == perfect_evaluation.metrics

    assert result.region_status_counts == (("evaluated", 1),)

    assert result.marking_status_counts == (("evaluated", 1),)


def test_dataset_aggregation_includes_missing_outputs(
    perfect_evaluation,
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        image_id="image_2",
        image_path=Path("image_2.jpg"),
    )

    missing = evaluate_image_road_categorical(
        annotation,
        dimensions,
    )

    result = evaluate_dataset_road_categorical(
        (
            perfect_evaluation,
            missing,
        ),
    )

    assert result.image_count == 2

    for attribute in ROAD_CATEGORICAL_ATTRIBUTES:
        metrics = result.get_metrics(attribute)

        assert metrics.correct_count == 1
        assert metrics.missing_prediction_count == 1
        assert metrics.classification_accuracy == 1.0
        assert metrics.classification_coverage == 0.5
        assert metrics.end_to_end_accuracy == 0.5

    assert dict(result.region_status_counts) == {
        "evaluated": 1,
        "missing_prediction": 1,
    }


def test_dataset_micro_aggregation(
    perfect_evaluation,
    verified_record,
    dimensions,
):
    annotation = replace(
        verified_record,
        image_id="image_2",
        image_path=Path("image_2.jpg"),
        road_markings=(
            marking("a1", x=0.2),
            marking("a2", x=0.4),
            marking("a3", x=0.6),
        ),
    )

    missed = evaluate_image_road_categorical(
        annotation,
        dimensions,
        predicted_markings=(),
    )

    result = evaluate_dataset_road_categorical(
        (
            perfect_evaluation,
            missed,
        ),
    )

    metrics = result.get_metrics("marking_color")

    assert metrics.correct_count == 1
    assert metrics.missed_detection_count == 3
    assert metrics.evaluable_count == 4
    assert metrics.end_to_end_accuracy == 0.25


def test_dataset_confusion_aggregation(
    perfect_evaluation,
):
    second = replace(
        perfect_evaluation,
        image_id="image_2",
    )

    result = evaluate_dataset_road_categorical(
        (
            perfect_evaluation,
            second,
        ),
    )

    entries = result.get_metrics("marking_color").confusion_entries

    assert len(entries) == 1
    assert entries[0].reference == "yellow"
    assert entries[0].prediction == "yellow"
    assert entries[0].count == 2


def test_dataset_duplicate_images_rejected(
    perfect_evaluation,
):
    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        evaluate_dataset_road_categorical(
            (
                perfect_evaluation,
                perfect_evaluation,
            ),
        )


def test_dataset_mixed_configurations_rejected(
    perfect_evaluation,
):
    second = replace(
        perfect_evaluation,
        image_id="image_2",
        configuration=RoadCategoricalConfiguration(
            region_match_threshold=0.8,
        ),
    )

    with pytest.raises(
        ValueError,
        match="different configurations",
    ):
        evaluate_dataset_road_categorical(
            (
                perfect_evaluation,
                second,
            ),
        )


def test_empty_dataset_rejected():
    with pytest.raises(
        ValueError,
        match="At least one",
    ):
        evaluate_dataset_road_categorical(())


def test_dataset_unmatched_prediction_aggregation(
    perfect_evaluation,
):
    first = replace(
        perfect_evaluation,
        unmatched_predicted_region_count=2,
        unmatched_predicted_marking_count=3,
    )

    second = replace(
        perfect_evaluation,
        image_id="image_2",
        unmatched_predicted_region_count=1,
        unmatched_predicted_marking_count=4,
    )

    result = evaluate_dataset_road_categorical(
        (
            first,
            second,
        ),
    )

    assert result.unmatched_predicted_region_count == 3
    assert result.unmatched_predicted_marking_count == 7


def test_unsupported_dataset_metric(perfect_evaluation):
    result = evaluate_dataset_road_categorical(
        (perfect_evaluation,),
    )

    with pytest.raises(ValueError):
        result.get_metrics("invalid")
