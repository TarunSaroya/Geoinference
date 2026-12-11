from dataclasses import replace

import pytest

from src.evaluation.road_baseline_benchmark import (
    RoadBaselineBenchmark,
)
from src.evaluation.road_candidate_aggregation import (
    evaluate_dataset_road_candidates,
)
from src.evaluation.road_candidate_metrics import (
    RoadCandidateConfiguration,
    evaluate_road_candidates,
)
from src.evaluation.road_spatial_metrics import ImageDimensions
from tests.test_road_baseline_benchmark import (
    absent_annotation as absent_annotation,
)
from tests.test_road_baseline_benchmark import (
    benchmark as benchmark,
)
from tests.test_road_baseline_benchmark import (
    dataset as dataset,
)
from tests.test_road_baseline_benchmark import (
    extractor as extractor,
)
from tests.test_road_baseline_benchmark import (
    image as image,
)
from tests.test_road_baseline_benchmark import (
    image_loader as image_loader,
)
from tests.test_road_baseline_benchmark import (
    legacy_data as legacy_data,
)
from tests.test_road_baseline_benchmark import (
    legacy_result as legacy_result,
)
from tests.test_road_baseline_benchmark import (
    result as result,
)
from tests.test_road_baseline_benchmark import (
    visible_annotation as visible_annotation,
)
from tests.test_road_candidate_metrics import (
    annotation as annotation,
)
from tests.test_road_candidate_metrics import (
    candidate as candidate,
)
from tests.test_road_candidate_metrics import (
    dimensions as dimensions,
)


@pytest.fixture
def candidate_absent_annotation(annotation):
    return replace(
        annotation,
        marking_visibility="absent",
        road_markings=(),
        image_notes="No visible traffic markings.",
    )


@pytest.fixture
def positive_evaluation(
    annotation,
    dimensions,
    candidate,
):
    return evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )


@pytest.fixture
def negative_evaluation(
    candidate_absent_annotation,
    dimensions,
    candidate,
):
    annotation = replace(
        candidate_absent_annotation,
        image_id="negative",
    )

    return evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )


@pytest.fixture
def empty_negative_evaluation(
    candidate_absent_annotation,
    dimensions,
):
    annotation = replace(
        candidate_absent_annotation,
        image_id="empty_negative",
    )

    return evaluate_road_candidates(
        annotation,
        dimensions,
        (),
    )


@pytest.fixture
def empty_positive_evaluation(
    annotation,
    dimensions,
):
    annotation = replace(
        annotation,
        image_id="empty_positive",
    )

    return evaluate_road_candidates(
        annotation,
        dimensions,
        (),
    )


@pytest.fixture
def excluded_evaluation(
    candidate_absent_annotation,
    dimensions,
    candidate,
):
    annotation = replace(
        candidate_absent_annotation,
        image_id="excluded",
        marking_visibility="uncertain",
        image_notes="Markings cannot be reliably assessed.",
    )

    return evaluate_road_candidates(
        annotation,
        dimensions,
        (candidate,),
    )


@pytest.fixture
def aggregate(
    positive_evaluation,
    negative_evaluation,
    empty_negative_evaluation,
    empty_positive_evaluation,
    excluded_evaluation,
):
    return evaluate_dataset_road_candidates(
        (
            positive_evaluation,
            negative_evaluation,
            empty_negative_evaluation,
            empty_positive_evaluation,
            excluded_evaluation,
        )
    )


def test_image_accounting(aggregate):
    assert aggregate.image_count == 5
    assert aggregate.evaluated_image_count == 4
    assert aggregate.excluded_image_count == 1
    assert aggregate.evaluation_coverage == 0.8

    assert aggregate.status_counts == {
        "evaluated": 4,
        "excluded_uncertain": 1,
    }


def test_candidate_accounting(aggregate):
    assert aggregate.total_candidate_count == 3
    assert aggregate.evaluated_candidate_count == 2
    assert aggregate.excluded_candidate_count == 1
    assert aggregate.supported_candidate_count == 1
    assert aggregate.unsupported_candidate_count == 1
    assert aggregate.candidate_precision == 0.5


def test_marking_accounting(aggregate):
    assert aggregate.annotation_marking_count == 2
    assert aggregate.recalled_marking_count == 1
    assert aggregate.missed_marking_count == 1
    assert aggregate.marking_instance_recall == 0.5


def test_centerline_aggregation(aggregate):
    assert aggregate.annotation_length_pixels == pytest.approx(80.0)

    assert aggregate.covered_length_pixels == pytest.approx(40.0)

    assert aggregate.centerline_coverage == pytest.approx(0.5)

    assert aggregate.mean_image_centerline_coverage == pytest.approx(0.5)


def test_candidate_image_coverage(aggregate):
    assert aggregate.images_with_candidates == 3

    assert aggregate.mean_candidate_image_coverage == pytest.approx(0.024)

    assert aggregate.mean_evaluated_candidate_image_coverage == pytest.approx(0.02)


def test_empty_image_accounting(aggregate):
    assert aggregate.positive_reference_image_count == 2
    assert aggregate.negative_reference_image_count == 2

    assert aggregate.correctly_empty_image_count == 1
    assert aggregate.negative_images_with_candidates == 1
    assert aggregate.positive_images_without_candidates == 1

    assert aggregate.correctly_empty_rate == 0.5


def test_all_excluded(excluded_evaluation):
    aggregate = evaluate_dataset_road_candidates((excluded_evaluation,))

    assert aggregate.image_count == 1
    assert aggregate.evaluated_image_count == 0
    assert aggregate.excluded_image_count == 1
    assert aggregate.evaluation_coverage == 0.0

    assert aggregate.total_candidate_count == 1
    assert aggregate.evaluated_candidate_count == 0
    assert aggregate.excluded_candidate_count == 1

    assert aggregate.candidate_precision is None
    assert aggregate.marking_instance_recall is None
    assert aggregate.centerline_coverage is None
    assert aggregate.mean_image_centerline_coverage is None
    assert aggregate.correctly_empty_rate is None

    assert aggregate.mean_candidate_image_coverage == pytest.approx(0.04)

    assert aggregate.mean_evaluated_candidate_image_coverage is None


def test_all_empty_negative(empty_negative_evaluation):
    aggregate = evaluate_dataset_road_candidates((empty_negative_evaluation,))

    assert aggregate.evaluated_image_count == 1
    assert aggregate.total_candidate_count == 0

    assert aggregate.candidate_precision is None
    assert aggregate.marking_instance_recall is None
    assert aggregate.centerline_coverage is None

    assert aggregate.correctly_empty_rate == 1.0
    assert aggregate.correctly_empty_image_count == 1
    assert aggregate.mean_candidate_image_coverage == 0.0


def test_all_empty_positive(empty_positive_evaluation):
    aggregate = evaluate_dataset_road_candidates((empty_positive_evaluation,))

    assert aggregate.candidate_precision is None
    assert aggregate.marking_instance_recall == 0.0
    assert aggregate.centerline_coverage == 0.0
    assert aggregate.mean_image_centerline_coverage == 0.0

    assert aggregate.correctly_empty_rate is None
    assert aggregate.positive_images_without_candidates == 1


def test_no_negative_reference(positive_evaluation):
    aggregate = evaluate_dataset_road_candidates((positive_evaluation,))

    assert aggregate.negative_reference_image_count == 0
    assert aggregate.correctly_empty_rate is None


def test_empty_dataset_rejected():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_dataset_road_candidates(())


def test_duplicate_image_ids_rejected(positive_evaluation):
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_dataset_road_candidates(
            (
                positive_evaluation,
                positive_evaluation,
            )
        )


def test_mixed_configuration_rejected(
    positive_evaluation,
    negative_evaluation,
):
    updated = replace(
        negative_evaluation,
        configuration=RoadCandidateConfiguration(
            minimum_marking_coverage=0.8,
        ),
    )

    with pytest.raises(ValueError, match="configuration"):
        evaluate_dataset_road_candidates(
            (
                positive_evaluation,
                updated,
            )
        )


def test_candidate_precision_is_pooled(
    positive_evaluation,
    candidate_absent_annotation,
    dimensions,
    candidate,
):
    annotation = replace(
        candidate_absent_annotation,
        image_id="many_candidates",
    )

    candidates = tuple(
        replace(
            candidate,
            candidate_index=index,
        )
        for index in range(3)
    )

    negative = evaluate_road_candidates(
        annotation,
        dimensions,
        candidates,
    )

    aggregate = evaluate_dataset_road_candidates(
        (
            positive_evaluation,
            negative,
        )
    )

    assert aggregate.total_candidate_count == 4
    assert aggregate.supported_candidate_count == 1
    assert aggregate.candidate_precision == 0.25


def test_pixel_length_and_image_average_differ(
    positive_evaluation,
    annotation,
):
    large_annotation = replace(
        annotation,
        image_id="large_image",
    )

    large_empty = evaluate_road_candidates(
        large_annotation,
        ImageDimensions(
            width=200,
            height=200,
        ),
        (),
    )

    aggregate = evaluate_dataset_road_candidates(
        (
            positive_evaluation,
            large_empty,
        )
    )

    assert aggregate.annotation_length_pixels == pytest.approx(120.0)

    assert aggregate.covered_length_pixels == pytest.approx(40.0)

    assert aggregate.centerline_coverage == pytest.approx(1 / 3)

    assert aggregate.mean_image_centerline_coverage == pytest.approx(0.5)


def test_benchmark_candidate_image_accounting(result):
    assert result.successful_image_count == 2
    assert len(result.candidate_evaluations) == 2

    assert tuple(
        evaluation.image_id for evaluation in result.candidate_evaluations
    ) == tuple(evaluation.image_id for evaluation in result.evaluations)


def test_benchmark_candidate_aggregation(result):
    candidates = result.candidates

    assert candidates is not None
    assert candidates.image_count == 2
    assert candidates.evaluated_image_count == 2

    assert candidates.total_candidate_count == result.total_marking_candidate_count

    assert candidates.images_with_candidates == result.images_with_marking_candidates


def test_candidate_integration_uses_single_extraction(
    result,
    extractor,
    image_loader,
):
    assert result.candidates is not None
    assert extractor.extract.call_count == 2
    assert image_loader.call_count == 2


def test_candidate_configuration_preserved(
    dataset,
    extractor,
    image_loader,
):
    configuration = RoadCandidateConfiguration(
        tolerance_fraction=0.01,
        minimum_marking_coverage=0.8,
    )

    result = RoadBaselineBenchmark(
        extractor=extractor,
        candidate_configuration=configuration,
    ).run(dataset)

    assert result.is_complete
    assert result.candidate_configuration == configuration

    for evaluation in result.candidate_evaluations:
        assert evaluation.configuration == configuration

    assert result.candidates is not None
    assert result.candidates.configuration == configuration


def test_failed_images_excluded_from_candidates(
    benchmark,
    dataset,
    image_loader,
    image,
):
    image_loader.side_effect = [
        FileNotFoundError("Missing image"),
        image,
    ]

    result = benchmark.run(dataset)

    assert result.requested_image_count == 2
    assert result.successful_image_count == 1
    assert result.failed_image_count == 1

    assert result.candidates is not None
    assert result.candidates.image_count == 1

    assert len(result.candidate_evaluations) == 1

    assert result.candidate_evaluations[0].image_id == dataset.records[1].image_id


def test_all_failed_images_have_no_candidate_summary(
    benchmark,
    dataset,
    image_loader,
):
    image_loader.side_effect = FileNotFoundError("Missing image")

    result = benchmark.run(dataset)

    assert result.failed_image_count == 2
    assert result.candidate_evaluations == ()
    assert result.candidates is None


def test_candidate_adaptation_failure_is_atomic(
    monkeypatch,
    benchmark,
    dataset,
    image_loader,
):
    def fail(*args, **kwargs):
        raise ValueError("Malformed candidate geometry")

    monkeypatch.setattr(
        "src.evaluation.road_baseline_benchmark.extract_road_marking_candidates",
        fail,
    )

    result = benchmark.run(dataset)

    assert result.failed_image_count == 2
    assert result.successful_image_count == 0
    assert result.evaluations == ()
    assert result.candidate_evaluations == ()
    assert result.categorical is None
    assert result.candidates is None

    assert result.failure_stage_counts == {
        "candidate_adaptation": 2,
    }


def test_candidate_evaluation_failure_is_atomic(
    monkeypatch,
    benchmark,
    dataset,
    image_loader,
):
    def fail(*args, **kwargs):
        raise RuntimeError("Candidate evaluation failed")

    monkeypatch.setattr(
        "src.evaluation.road_baseline_benchmark.evaluate_road_candidates",
        fail,
    )

    result = benchmark.run(dataset)

    assert result.failed_image_count == 2
    assert result.successful_image_count == 0
    assert result.evaluations == ()
    assert result.candidate_evaluations == ()

    assert result.failure_stage_counts == {
        "candidate_evaluation": 2,
    }


def test_candidate_identity_mismatch_rejected(result):
    with pytest.raises(ValueError, match="identities"):
        replace(
            result,
            candidate_evaluations=tuple(reversed(result.candidate_evaluations)),
        )


def test_missing_candidate_evaluation_rejected(result):
    with pytest.raises(ValueError, match="identities"):
        replace(
            result,
            candidate_evaluations=(),
        )


def test_candidate_configuration_mismatch_rejected(result):
    with pytest.raises(ValueError, match="configuration"):
        replace(
            result,
            candidate_configuration=RoadCandidateConfiguration(
                minimum_marking_coverage=0.9,
            ),
        )


def test_candidate_dimension_mismatch_rejected(result):
    updated = replace(
        result.candidate_evaluations[0],
        dimensions=ImageDimensions(
            width=500,
            height=500,
        ),
    )

    with pytest.raises(ValueError, match="dimensions"):
        replace(
            result,
            candidate_evaluations=(
                updated,
                result.candidate_evaluations[1],
            ),
        )


def test_candidate_count_mismatch_rejected(result):
    updated = replace(
        result.candidate_evaluations[0],
        candidates=(),
    )

    with pytest.raises(ValueError, match="count"):
        replace(
            result,
            candidate_evaluations=(
                updated,
                result.candidate_evaluations[1],
            ),
        )


def test_repeated_runs_preserve_candidate_counts(
    benchmark,
    dataset,
    extractor,
    image_loader,
):
    first = benchmark.run(dataset)
    second = benchmark.run(dataset)

    assert first.candidates is not None
    assert second.candidates is not None

    assert first.candidates == second.candidates
    assert extractor.extract.call_count == 4
