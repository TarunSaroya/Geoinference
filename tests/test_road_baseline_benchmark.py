from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from src.core.image import ImageData
from src.evaluation.road_annotation import RoadAnnotationDataset
from src.evaluation.road_baseline_adapter import (
    BASELINE_NAME,
    UNSUPPORTED_FEATURES,
)
from src.evaluation.road_baseline_benchmark import (
    RoadBaselineBenchmark,
)
from src.evaluation.road_categorical_metrics import (
    RoadCategoricalConfiguration,
)
from src.evaluation.road_spatial_metrics import (
    RoadSpatialConfiguration,
)
from src.utils.image_loader import ImageLoader
from tests.test_road_baseline_adapter import (
    absent_annotation as absent_annotation,
)
from tests.test_road_baseline_adapter import (
    legacy_data as legacy_data,
)
from tests.test_road_baseline_adapter import (
    legacy_result as legacy_result,
)
from tests.test_road_baseline_adapter import (
    visible_annotation as visible_annotation,
)


@pytest.fixture
def dataset(
    visible_annotation,
    absent_annotation,
):
    return RoadAnnotationDataset(
        schema_version=1,
        dataset_type="road_annotation",
        source_manifest=Path("manifest.csv"),
        source_split="smoke",
        path_base="repository_root",
        records=(
            visible_annotation,
            absent_annotation,
        ),
    )


@pytest.fixture
def image():
    return ImageData(
        image=np.zeros(
            (100, 200, 3),
            dtype=np.uint8,
        ),
        width=200,
        height=100,
        channels=3,
    )


@pytest.fixture
def image_loader(monkeypatch, image):
    loader = Mock(return_value=image)

    monkeypatch.setattr(
        ImageLoader,
        "load",
        loader,
    )

    return loader


@pytest.fixture
def extractor(legacy_result):
    extractor = Mock()
    extractor.extract.return_value = legacy_result

    return extractor


@pytest.fixture
def benchmark(extractor):
    return RoadBaselineBenchmark(
        extractor=extractor,
    )


@pytest.fixture
def result(
    benchmark,
    dataset,
    image_loader,
):
    return benchmark.run(dataset)


def test_complete_benchmark(result):
    assert result.source == BASELINE_NAME
    assert result.source_split == "smoke"
    assert result.requested_image_count == 2
    assert result.successful_image_count == 2
    assert result.failed_image_count == 0
    assert result.completion_rate == 1.0
    assert result.is_complete
    assert result.failures == ()


def test_preserves_image_order(result, dataset):
    assert tuple(evaluation.image_id for evaluation in result.evaluations) == tuple(
        record.image_id for record in dataset.records
    )


def test_one_extraction_per_image(
    result,
    extractor,
    image_loader,
    image,
):
    assert extractor.extract.call_count == 2
    assert image_loader.call_count == 2

    for call in extractor.extract.call_args_list:
        assert call.args[0] is image


def test_loader_receives_correct_paths(
    result,
    dataset,
    image_loader,
):
    assert [call.args[0] for call in image_loader.call_args_list] == [
        str(record.image_path) for record in dataset.records
    ]


def test_unsupported_features_preserved(result):
    assert result.unsupported_features == UNSUPPORTED_FEATURES


def test_aggregated_diagnostics(result):
    assert result.total_line_count == 2
    assert result.total_marking_candidate_count == 2
    assert result.images_with_lines == 2
    assert result.images_with_marking_candidates == 2


def test_spatial_status_counts(result):
    assert result.road_status_counts == {
        "missing_prediction": 2,
    }

    assert result.marking_status_counts == {
        "missing_prediction": 2,
    }


def test_categorical_aggregation(result):
    categorical = result.categorical

    assert categorical is not None
    assert categorical.image_count == 2

    for attribute in (
        "road_visibility",
        "marking_visibility",
    ):
        metrics = categorical.get_metrics(attribute)

        assert metrics.evaluable_count == 2
        assert metrics.missing_prediction_count == 2
        assert metrics.correct_count == 0
        assert metrics.classification_accuracy is None
        assert metrics.classification_coverage == 0.0


def test_indeterminate_driving_side_excluded(result):
    categorical = result.categorical

    assert categorical is not None

    metrics = categorical.get_metrics("driving_side")

    assert metrics.evaluable_count == 1
    assert metrics.excluded_reference_count == 1
    assert metrics.missing_prediction_count == 1


def test_execution_times(result):
    assert len(result.extraction_times_ms) == 2

    assert all(value >= 0.0 for value in result.extraction_times_ms)

    assert result.total_extraction_time_ms >= 0.0
    assert result.mean_extraction_time_ms is not None
    assert result.median_extraction_time_ms is not None

    assert result.mean_extraction_time_ms == pytest.approx(
        result.total_extraction_time_ms / 2
    )

    assert result.execution_time_ms >= (result.total_extraction_time_ms)


def test_extraction_timing_does_not_modify_result(
    result,
    legacy_result,
):
    assert legacy_result.execution_time_ms == 12.5


def test_configuration_preserved(
    dataset,
    extractor,
    image_loader,
):
    configuration = RoadCategoricalConfiguration(
        region_match_threshold=0.7,
        spatial_configuration=RoadSpatialConfiguration(
            marking_tolerance_fraction=0.01,
            marking_match_threshold=0.6,
        ),
    )

    result = RoadBaselineBenchmark(
        configuration=configuration,
        extractor=extractor,
    ).run(dataset)

    assert result.configuration == configuration

    for evaluation in result.evaluations:
        assert evaluation.categorical.configuration == configuration

        assert evaluation.spatial.configuration == configuration.spatial_configuration


def test_unverified_dataset_rejected_before_loading(
    benchmark,
    dataset,
    extractor,
    image_loader,
):
    unverified = replace(
        dataset.records[0],
        annotation_status="review_required",
    )

    dataset = replace(
        dataset,
        records=(
            unverified,
            dataset.records[1],
        ),
    )

    with pytest.raises(ValueError, match="unverified"):
        benchmark.run(dataset)

    image_loader.assert_not_called()
    extractor.extract.assert_not_called()


def test_image_loading_failure(
    benchmark,
    dataset,
    extractor,
    image_loader,
    image,
):
    image_loader.side_effect = [
        FileNotFoundError("Missing image"),
        image,
    ]

    result = benchmark.run(dataset)

    assert result.successful_image_count == 1
    assert result.failed_image_count == 1
    assert result.completion_rate == 0.5
    assert not result.is_complete

    assert extractor.extract.call_count == 1

    failure = result.failures[0]

    assert failure.image_id == dataset.records[0].image_id
    assert failure.stage == "image_loading"
    assert failure.error_type == "FileNotFoundError"
    assert failure.message == "Missing image"


def test_extraction_exception(
    benchmark,
    dataset,
    extractor,
    image_loader,
    legacy_result,
):
    extractor.extract.side_effect = [
        RuntimeError("Extraction failed"),
        legacy_result,
    ]

    result = benchmark.run(dataset)

    assert result.successful_image_count == 1
    assert result.failed_image_count == 1
    assert extractor.extract.call_count == 2

    failure = result.failures[0]

    assert failure.stage == "extraction"
    assert failure.error_type == "RuntimeError"


def test_unsuccessful_extraction(
    benchmark,
    dataset,
    extractor,
    image_loader,
    legacy_result,
):
    failed_result = replace(
        legacy_result,
        success=False,
        warnings=["Road extraction failed"],
    )

    extractor.extract.side_effect = [
        failed_result,
        legacy_result,
    ]

    result = benchmark.run(dataset)

    assert result.successful_image_count == 1
    assert result.failed_image_count == 1

    failure = result.failures[0]

    assert failure.stage == "extraction"
    assert failure.error_type == "UnsuccessfulExtraction"
    assert failure.message == "Road extraction failed"


def test_unsuccessful_extraction_without_warning(
    benchmark,
    dataset,
    extractor,
    image_loader,
    legacy_result,
):
    extractor.extract.return_value = replace(
        legacy_result,
        success=False,
        warnings=[],
    )

    result = benchmark.run(dataset)

    assert result.failed_image_count == 2

    assert all(failure.message for failure in result.failures)


def test_malformed_output_recorded_as_adaptation_failure(
    benchmark,
    dataset,
    extractor,
    image_loader,
    legacy_result,
):
    malformed = replace(
        legacy_result,
        data={},
    )

    extractor.extract.side_effect = [
        malformed,
        legacy_result,
    ]

    result = benchmark.run(dataset)

    assert result.successful_image_count == 1
    assert result.failed_image_count == 1

    failure = result.failures[0]

    assert failure.stage == "adaptation"
    assert failure.error_type == "ValueError"


def test_all_images_fail(
    benchmark,
    dataset,
    extractor,
    image_loader,
):
    image_loader.side_effect = FileNotFoundError("Missing image")

    result = benchmark.run(dataset)

    assert result.requested_image_count == 2
    assert result.successful_image_count == 0
    assert result.failed_image_count == 2
    assert result.completion_rate == 0.0
    assert not result.is_complete

    assert result.categorical is None
    assert result.evaluations == ()
    assert result.road_status_counts == {}
    assert result.marking_status_counts == {}

    assert result.total_line_count == 0
    assert result.total_marking_candidate_count == 0

    assert result.extraction_times_ms == ()
    assert result.total_extraction_time_ms == 0.0
    assert result.mean_extraction_time_ms is None
    assert result.median_extraction_time_ms is None

    assert result.failure_stage_counts == {
        "image_loading": 2,
    }

    extractor.extract.assert_not_called()


def test_failed_images_not_in_categorical_denominator(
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

    categorical = result.categorical

    assert categorical is not None
    assert categorical.image_count == 1

    metrics = categorical.get_metrics("road_visibility")

    assert metrics.evaluable_count == 1
    assert metrics.missing_prediction_count == 1

    assert result.requested_image_count == 2
    assert result.completion_rate == 0.5


def test_inconsistent_image_accounting_rejected(result):
    with pytest.raises(ValueError, match="accounting"):
        replace(
            result,
            requested_image_count=3,
        )


def test_duplicate_evaluation_identity_rejected(result):
    with pytest.raises(ValueError, match="Duplicate"):
        replace(
            result,
            evaluations=(
                result.evaluations[0],
                result.evaluations[0],
            ),
        )


def test_inconsistent_configuration_rejected(result):
    with pytest.raises(ValueError, match="configuration"):
        replace(
            result,
            configuration=RoadCategoricalConfiguration(
                region_match_threshold=0.8,
            ),
        )


def test_zero_requested_images_rejected(result):
    with pytest.raises(ValueError, match="at least one"):
        replace(
            result,
            requested_image_count=0,
        )


def test_repeated_runs_do_not_accumulate_results(
    benchmark,
    dataset,
    extractor,
    image_loader,
):
    first = benchmark.run(dataset)
    second = benchmark.run(dataset)

    assert first.successful_image_count == 2
    assert second.successful_image_count == 2

    assert first.total_line_count == second.total_line_count
    assert extractor.extract.call_count == 4


def test_keyboard_interrupt_not_swallowed(
    benchmark,
    dataset,
    extractor,
    image_loader,
):
    extractor.extract.side_effect = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        benchmark.run(dataset)
