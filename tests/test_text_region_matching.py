import pytest

from src.evaluation.text_annotation import AnnotationBounds
from src.evaluation.text_region_matching import (
    intersection_over_union,
    match_text_regions,
)


def box(
    x_min=0.0,
    y_min=0.0,
    x_max=1.0,
    y_max=1.0,
):
    return AnnotationBounds(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def test_identical_boxes():
    assert intersection_over_union(box(), box()) == 1.0


def test_disjoint_boxes():
    first = box(0.0, 0.0, 0.2, 0.2)
    second = box(0.8, 0.8, 1.0, 1.0)

    assert intersection_over_union(first, second) == 0.0


def test_touching_boxes():
    first = box(0.0, 0.0, 0.5, 1.0)
    second = box(0.5, 0.0, 1.0, 1.0)

    assert intersection_over_union(first, second) == 0.0


def test_contained_box():
    inner = box(0.0, 0.0, 0.5, 0.5)

    assert intersection_over_union(
        box(),
        inner,
    ) == pytest.approx(0.25)


def test_partial_overlap():
    first = box(0.0, 0.0, 0.6, 1.0)
    second = box(0.4, 0.0, 1.0, 1.0)

    assert intersection_over_union(
        first,
        second,
    ) == pytest.approx(0.2)


def test_iou_is_symmetric():
    first = box(0.0, 0.0, 0.6, 1.0)
    second = box(0.4, 0.0, 1.0, 1.0)

    assert intersection_over_union(
        first,
        second,
    ) == intersection_over_union(second, first)


@pytest.mark.parametrize(
    "bounds",
    [
        box(-0.1, 0.0, 0.5, 0.5),
        box(0.0, 0.0, 1.1, 0.5),
        box(0.5, 0.0, 0.5, 0.5),
        box(0.8, 0.0, 0.5, 0.5),
        box(0.0, 0.5, 0.5, 0.2),
        box(float("nan"), 0.0, 0.5, 0.5),
        box(0.0, 0.0, float("inf"), 0.5),
    ],
)
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        intersection_over_union(bounds, box())


@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        match_text_regions([], [], threshold)


def test_perfect_matching():
    annotations = [
        box(0.0, 0.0, 0.4, 0.4),
        box(0.6, 0.6, 1.0, 1.0),
    ]

    result = match_text_regions(
        annotations,
        annotations,
    )

    assert result.true_positives == 2
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    assert result.mean_iou == 1.0


def test_empty_inputs():
    result = match_text_regions([], [])

    assert result.matches == ()
    assert result.true_positives == 0
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0
    assert result.mean_iou == 0.0


def test_missing_prediction():
    result = match_text_regions([box()], [])

    assert result.false_negatives == 1
    assert result.unmatched_annotation_indices == (0,)


def test_extra_prediction():
    result = match_text_regions([], [box()])

    assert result.false_positives == 1
    assert result.unmatched_prediction_indices == (0,)


def test_duplicate_prediction():
    result = match_text_regions(
        [box()],
        [box(), box()],
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.precision == 0.5
    assert result.recall == 1.0


def test_duplicate_annotation():
    result = match_text_regions(
        [box(), box()],
        [box()],
    )

    assert result.true_positives == 1
    assert result.false_negatives == 1
    assert result.recall == 0.5


def test_threshold_boundary():
    result = match_text_regions(
        [box()],
        [box(0.0, 0.0, 0.5, 1.0)],
        iou_threshold=0.5,
    )

    assert result.true_positives == 1
    assert result.mean_iou == 0.5


def test_below_threshold():
    result = match_text_regions(
        [box()],
        [box(0.0, 0.0, 0.4, 1.0)],
        iou_threshold=0.5,
    )

    assert result.true_positives == 0
    assert result.false_positives == 1
    assert result.false_negatives == 1


def test_maximum_cardinality_matching():
    annotations = [
        box(0.0, 0.0, 0.6, 1.0),
        box(0.0, 0.0, 0.4, 1.0),
    ]

    predictions = [
        box(0.0, 0.0, 0.6, 1.0),
        box(0.3, 0.0, 0.9, 1.0),
    ]

    result = match_text_regions(
        annotations,
        predictions,
        iou_threshold=0.3,
    )

    assert result.true_positives == 2
    assert result.false_positives == 0
    assert result.false_negatives == 0

    assert {
        (
            match.annotation_index,
            match.prediction_index,
        )
        for match in result.matches
    } == {(0, 1), (1, 0)}


def test_mixed_detection_metrics():
    annotations = [
        box(0.0, 0.0, 0.2, 0.2),
        box(0.4, 0.4, 0.6, 0.6),
    ]

    predictions = [
        annotations[0],
        box(0.8, 0.8, 1.0, 1.0),
    ]

    result = match_text_regions(
        annotations,
        predictions,
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5


def test_matching_is_deterministic():
    annotations = [box(), box()]
    predictions = [box(), box()]

    first = match_text_regions(annotations, predictions)
    second = match_text_regions(annotations, predictions)

    assert first == second


def test_invalid_unmatched_annotation_rejected():
    with pytest.raises(ValueError):
        match_text_regions(
            [box(0.5, 0.0, 0.2, 1.0)],
            [],
        )


def test_invalid_unmatched_prediction_rejected():
    with pytest.raises(ValueError):
        match_text_regions(
            [],
            [box(0.5, 0.0, 0.2, 1.0)],
        )
