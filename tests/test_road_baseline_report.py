import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.evaluation.road_baseline_adapter import (
    RoadBaselineDiagnostics,
    RoadBaselineImageEvaluation,
    RoadBaselinePrediction,
)
from src.evaluation.road_baseline_benchmark import (
    RoadBaselineBenchmarkResult,
    RoadBenchmarkFailure,
)
from src.evaluation.road_baseline_report import (
    build_road_baseline_report,
    serialize_categorical_metrics,
    serialize_image_candidates,
    write_road_baseline_report,
)
from src.evaluation.road_candidate_metrics import (
    ImageRoadCandidateEvaluation,
    RoadCandidateAssessment,
    RoadCandidateConfiguration,
    RoadMarkingCandidate,
    RoadMarkingCoverage,
)
from src.evaluation.road_categorical_metrics import (
    CategoricalMetrics,
    CategoricalObservation,
    ImageRoadCategoricalEvaluation,
    RoadCategoricalConfiguration,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    ImageRoadSpatialEvaluation,
)


@pytest.fixture
def timestamp():
    return datetime(
        2026,
        12,
        11,
        10,
        30,
        0,
        tzinfo=timezone.utc,
    )


@pytest.fixture
def candidate_evaluation():
    return ImageRoadCandidateEvaluation(
        image_id="image_1",
        dimensions=ImageDimensions(
            width=200,
            height=100,
        ),
        configuration=RoadCandidateConfiguration(),
        status="evaluated",
        candidates=(
            RoadMarkingCandidate(
                candidate_index=0,
                x_min=90,
                y_min=50,
                x_max=110,
                y_max=90,
                pixel_area=400,
            ),
            RoadMarkingCandidate(
                candidate_index=1,
                x_min=10,
                y_min=50,
                x_max=20,
                y_max=70,
                pixel_area=100,
            ),
        ),
        assessments=(
            RoadCandidateAssessment(
                candidate_index=0,
                supported_marking_ids=("marking_1",),
                covered_length_pixels=30.0,
            ),
            RoadCandidateAssessment(
                candidate_index=1,
                supported_marking_ids=(),
                covered_length_pixels=0.0,
            ),
        ),
        marking_coverages=(
            RoadMarkingCoverage(
                marking_id="marking_1",
                annotation_length_pixels=40.0,
                covered_length_pixels=30.0,
                minimum_coverage=0.5,
            ),
        ),
        annotation_length_pixels=40.0,
        covered_length_pixels=30.0,
        candidate_union_area_pixels=1000.0,
    )


@pytest.fixture
def baseline_evaluation():
    configuration = RoadCategoricalConfiguration()

    diagnostics = RoadBaselineDiagnostics(
        line_count=3,
        mean_line_length=40.0,
        weighted_line_angle=-15.0,
        line_density=0.01,
        mean_brightness=100.0,
        brightness_std=20.0,
        mean_saturation=30.0,
        mean_value=110.0,
        marking_candidate_count=2,
        left_candidate_count=1,
        center_candidate_count=1,
        right_candidate_count=0,
        execution_time_ms=12.5,
    )

    spatial = ImageRoadSpatialEvaluation(
        image_id="image_1",
        dimensions=ImageDimensions(
            width=200,
            height=100,
        ),
        configuration=configuration.spatial_configuration,
        road_surface=None,
        marking_localization=None,
        marking_matching=None,
        road_status="missing_prediction",
        marking_status="missing_prediction",
    )

    categorical = ImageRoadCategoricalEvaluation(
        image_id="image_1",
        configuration=configuration,
        observations=(
            CategoricalObservation(
                attribute="road_visibility",
                reference="visible",
                prediction=None,
                prediction_available=False,
            ),
            CategoricalObservation(
                attribute="marking_visibility",
                reference="visible",
                prediction=None,
                prediction_available=False,
            ),
            CategoricalObservation(
                attribute="driving_side",
                reference="indeterminate",
                prediction=None,
                prediction_available=False,
            ),
        ),
        region_status="missing_prediction",
        marking_status="missing_prediction",
        unmatched_predicted_region_count=0,
        unmatched_predicted_marking_count=0,
    )

    return RoadBaselineImageEvaluation(
        prediction=RoadBaselinePrediction(
            diagnostics=diagnostics,
        ),
        spatial=spatial,
        categorical=categorical,
    )


@pytest.fixture
def result(
    baseline_evaluation,
    candidate_evaluation,
):
    return RoadBaselineBenchmarkResult(
        source_split="smoke",
        configuration=RoadCategoricalConfiguration(),
        requested_image_count=1,
        evaluations=(baseline_evaluation,),
        failures=(),
        execution_time_ms=20.0,
        candidate_configuration=RoadCandidateConfiguration(),
        candidate_evaluations=(candidate_evaluation,),
    )


@pytest.fixture
def report(result, timestamp):
    return build_road_baseline_report(
        result=result,
        annotations_path=Path("road_annotations.json"),
        annotations_sha256="a" * 64,
        timestamp=timestamp,
    )


def test_report_identity(report):
    assert report["schema_version"] == 1
    assert report["report_type"] == "road_baseline_benchmark"
    assert report["source"] == "legacy_road_extractor"


def test_report_annotation_metadata(report):
    assert report["annotations"]["path"] == "road_annotations.json"
    assert report["annotations"]["sha256"] == "a" * 64
    assert report["annotations"]["split"] == "smoke"


def test_report_timestamp(report):
    assert report["timestamp"] == "2026-12-11T10:30:00+00:00"


def test_report_rejects_naive_timestamp(result):
    with pytest.raises(ValueError, match="timezone-aware"):
        build_road_baseline_report(
            result=result,
            annotations_path=Path("annotations.json"),
            annotations_sha256="a" * 64,
            timestamp=datetime(2026, 12, 11),
        )


def test_report_configuration(report):
    configuration = report["configuration"]["marking_candidates"]

    assert configuration["tolerance_fraction"] == 0.005
    assert configuration["minimum_marking_coverage"] == 0.5


def test_report_completion(report):
    completion = report["completion"]

    assert completion["requested_image_count"] == 1
    assert completion["successful_image_count"] == 1
    assert completion["failed_image_count"] == 0
    assert completion["completion_rate"] == 1.0
    assert completion["is_complete"] is True


def test_report_diagnostics(report):
    diagnostics = report["diagnostics"]

    assert diagnostics["total_line_count"] == 3
    assert diagnostics["total_marking_candidate_count"] == 2
    assert diagnostics["images_with_lines"] == 1
    assert diagnostics["images_with_marking_candidates"] == 1


def test_report_preserves_unsupported_features(report):
    assert "road_surface" in report["unsupported_features"]
    assert "marking_detection" in report["unsupported_features"]
    assert "driving_side" in report["unsupported_features"]


def test_report_spatial_capability(report):
    spatial = report["spatial"]

    assert spatial["road_evaluated_image_count"] == 0
    assert spatial["marking_evaluated_image_count"] == 0
    assert spatial["road_status_counts"] == {
        "missing_prediction": 1,
    }


def test_report_missing_prediction_is_not_incorrect(report):
    metrics = report["categorical"]["metrics"]["road_visibility"]

    assert metrics["missing_prediction_count"] == 1
    assert metrics["incorrect_count"] == 0
    assert metrics["classification_accuracy"] is None
    assert metrics["classification_coverage"] == 0.0
    assert metrics["end_to_end_accuracy"] == 0.0


def test_report_excluded_reference(report):
    metrics = report["categorical"]["metrics"]["driving_side"]

    assert metrics["excluded_reference_count"] == 1
    assert metrics["missing_prediction_count"] == 0
    assert metrics["evaluable_count"] == 0
    assert metrics["classification_accuracy"] is None
    assert metrics["end_to_end_accuracy"] is None


def test_report_candidate_counts(report):
    candidates = report["marking_candidates"]

    assert candidates["total_candidate_count"] == 2
    assert candidates["evaluated_candidate_count"] == 2
    assert candidates["supported_candidate_count"] == 1
    assert candidates["unsupported_candidate_count"] == 1


def test_report_candidate_precision(report):
    assert report["marking_candidates"]["candidate_precision"] == 0.5


def test_report_marking_recall(report):
    candidates = report["marking_candidates"]

    assert candidates["annotation_marking_count"] == 1
    assert candidates["recalled_marking_count"] == 1
    assert candidates["missed_marking_count"] == 0
    assert candidates["marking_instance_recall"] == 1.0


def test_report_centerline_coverage(report):
    candidates = report["marking_candidates"]

    assert candidates["centerline_coverage"] == 0.75
    assert candidates["mean_image_centerline_coverage"] == 0.75


def test_report_candidate_image_coverage(report):
    candidates = report["marking_candidates"]

    assert candidates["mean_candidate_image_coverage"] == 0.05

    assert candidates["mean_evaluated_candidate_image_coverage"] == 0.05


def test_report_per_image_identity(report):
    assert len(report["images"]) == 1
    assert report["images"][0]["image_id"] == "image_1"


def test_report_per_image_candidate_details(report):
    candidates = report["images"][0]["marking_candidates"]

    assert candidates["candidate_count"] == 2
    assert candidates["candidates"][0]["bounding_box_area"] == 800
    assert candidates["assessments"][0]["is_supported"] is True
    assert candidates["assessments"][1]["is_supported"] is False
    assert candidates["marking_coverages"][0]["coverage"] == 0.75
    assert candidates["marking_coverages"][0]["is_recalled"] is True


def test_report_per_image_categorical_status(report):
    observations = report["images"][0]["categorical"]["observations"]

    assert observations[0]["status"] == "missing_prediction"
    assert observations[2]["status"] == "excluded_reference"


def test_report_runtime(report):
    runtime = report["runtime"]

    assert runtime["benchmark_execution_time_ms"] == 20.0
    assert runtime["extraction_sample_count"] == 1
    assert runtime["total_extraction_time_ms"] == 12.5
    assert runtime["mean_extraction_time_ms"] == 12.5
    assert runtime["median_extraction_time_ms"] == 12.5
    assert runtime["extraction_times_ms"] == [12.5]


def test_report_limitations(report):
    assert any(
        "not verified road marking detection precision" in limitation
        for limitation in report["limitations"]
    )


def test_excluded_candidate_metrics(candidate_evaluation):
    excluded = replace(
        candidate_evaluation,
        status="excluded_uncertain",
        assessments=(),
        marking_coverages=(),
        annotation_length_pixels=0.0,
        covered_length_pixels=0.0,
    )

    serialized = serialize_image_candidates(excluded)

    assert serialized["candidate_count"] == 2
    assert serialized["is_evaluated"] is False
    assert serialized["candidate_precision"] is None
    assert serialized["supported_candidate_count"] is None
    assert serialized["marking_instance_recall"] is None
    assert serialized["centerline_coverage"] is None


def test_empty_candidate_metrics(candidate_evaluation):
    empty = replace(
        candidate_evaluation,
        candidates=(),
        assessments=(),
        marking_coverages=(),
        annotation_length_pixels=0.0,
        covered_length_pixels=0.0,
        candidate_union_area_pixels=0.0,
    )

    serialized = serialize_image_candidates(empty)

    assert serialized["is_correctly_empty"] is True
    assert serialized["candidate_precision"] is None
    assert serialized["marking_instance_recall"] is None
    assert serialized["candidate_image_coverage"] == 0.0


def test_categorical_serialization_computed_properties():
    metrics = CategoricalMetrics(
        attribute="road_material",
        correct_count=2,
        incorrect_count=1,
        abstained_count=1,
        missed_detection_count=1,
        missing_prediction_count=1,
        excluded_reference_count=2,
    )

    serialized = serialize_categorical_metrics(metrics)

    assert serialized["classified_count"] == 3
    assert serialized["matched_count"] == 4
    assert serialized["evaluable_count"] == 6
    assert serialized["total_count"] == 8
    assert serialized["classification_accuracy"] == pytest.approx(2 / 3)
    assert serialized["classification_coverage"] == 0.5
    assert serialized["conditional_classification_coverage"] == 0.75
    assert serialized["end_to_end_accuracy"] == pytest.approx(2 / 6)
    assert serialized["reference_coverage"] == 0.75


def test_partial_failure_report(result, timestamp):
    partial = replace(
        result,
        requested_image_count=2,
        failures=(
            RoadBenchmarkFailure(
                image_id="image_2",
                stage="image_loading",
                error_type="FileNotFoundError",
                message="Image unavailable",
            ),
        ),
    )

    report = build_road_baseline_report(
        result=partial,
        annotations_path=Path("annotations.json"),
        annotations_sha256="a" * 64,
        timestamp=timestamp,
    )

    assert report["completion"]["completion_rate"] == 0.5
    assert report["completion"]["is_complete"] is False
    assert report["completion"]["failure_stage_counts"] == {
        "image_loading": 1,
    }

    assert report["marking_candidates"]["image_count"] == 1
    assert report["runtime"]["extraction_sample_count"] == 1
    assert report["failures"][0]["image_id"] == "image_2"


def test_all_failed_report(result, timestamp):
    failed = replace(
        result,
        evaluations=(),
        candidate_evaluations=(),
        failures=(
            RoadBenchmarkFailure(
                image_id="image_1",
                stage="extraction",
                error_type="RuntimeError",
                message="Extraction failed",
            ),
        ),
    )

    report = build_road_baseline_report(
        result=failed,
        annotations_path=Path("annotations.json"),
        annotations_sha256="a" * 64,
        timestamp=timestamp,
    )

    assert report["completion"]["successful_image_count"] == 0
    assert report["completion"]["completion_rate"] == 0.0
    assert report["categorical"] is None
    assert report["marking_candidates"] is None
    assert report["runtime"]["mean_extraction_time_ms"] is None
    assert report["runtime"]["median_extraction_time_ms"] is None
    assert report["images"] == []


def test_report_is_json_serializable(report):
    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored["schema_version"] == 1


def test_write_report(report, tmp_path):
    output_path = write_road_baseline_report(
        report,
        tmp_path,
    )

    assert output_path.is_file()

    assert output_path.name == ("road_baseline_smoke_20261211_103000_000000.json")


def test_write_report_creates_directory(report, tmp_path):
    directory = tmp_path / "nested" / "reports"

    output_path = write_road_baseline_report(
        report,
        directory,
    )

    assert output_path.parent == directory
    assert output_path.exists()


def test_write_report_preserves_null(report, tmp_path):
    output_path = write_road_baseline_report(
        report,
        tmp_path,
    )

    restored = json.loads(output_path.read_text(encoding="utf-8"))

    metrics = restored["categorical"]["metrics"]["road_visibility"]

    assert metrics["classification_accuracy"] is None
    assert metrics["classification_coverage"] == 0.0


def test_write_report_leaves_no_temporary_files(report, tmp_path):
    write_road_baseline_report(
        report,
        tmp_path,
    )

    assert not list(tmp_path.glob("*.tmp"))
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_write_report_rejects_nonfinite_values(report, tmp_path):
    report["invalid_value"] = float("nan")

    with pytest.raises(ValueError):
        write_road_baseline_report(
            report,
            tmp_path,
        )

    assert not list(tmp_path.glob("*.json"))
    assert not list(tmp_path.glob("*.tmp"))


def test_write_report_rejects_invalid_split(report, tmp_path):
    report["annotations"]["split"] = "../invalid"

    with pytest.raises(ValueError, match="Invalid report split"):
        write_road_baseline_report(
            report,
            tmp_path,
        )
