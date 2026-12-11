import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.evaluation.road_baseline_benchmark import (
    RoadBaselineBenchmarkResult,
)
from src.evaluation.road_candidate_aggregation import (
    DatasetRoadCandidateEvaluation,
)
from src.evaluation.road_candidate_metrics import (
    ImageRoadCandidateEvaluation,
)
from src.evaluation.road_categorical_metrics import (
    CategoricalMetrics,
)

REPORT_SCHEMA_VERSION = 1

REPORT_TYPE = "road_baseline_benchmark"

REPORT_LIMITATIONS = (
    "The legacy extractor does not produce verified road geometry "
    "or categorical road predictions.",
    "Candidate precision measures geometric proposal support, "
    "not verified road marking detection precision.",
    "A candidate is supported when its expanded bounding box "
    "intersects a positive length of an annotated marking.",
    "Large candidate bounding boxes can inflate marking coverage.",
    "Pooled centerline coverage weights images by annotated "
    "centerline length in pixels.",
    "Failed images are excluded from metric aggregation.",
    "Undefined metrics are represented by null.",
    "Results are diagnostic and do not establish geographic accuracy.",
)


def serialize_categorical_metrics(
    metrics: CategoricalMetrics,
) -> dict[str, Any]:
    return {
        **asdict(metrics),
        "classified_count": metrics.classified_count,
        "matched_count": metrics.matched_count,
        "evaluable_count": metrics.evaluable_count,
        "total_count": metrics.total_count,
        "classification_accuracy": metrics.classification_accuracy,
        "classification_coverage": metrics.classification_coverage,
        "conditional_classification_coverage": (
            metrics.conditional_classification_coverage
        ),
        "detection_coverage": metrics.detection_coverage,
        "end_to_end_accuracy": metrics.end_to_end_accuracy,
        "abstention_rate": metrics.abstention_rate,
        "missing_prediction_rate": metrics.missing_prediction_rate,
        "reference_coverage": metrics.reference_coverage,
    }


def serialize_image_candidates(
    evaluation: ImageRoadCandidateEvaluation,
) -> dict[str, Any]:
    return {
        "image_id": evaluation.image_id,
        "dimensions": asdict(evaluation.dimensions),
        "status": evaluation.status,
        "is_evaluated": evaluation.is_evaluated,
        "candidate_count": evaluation.candidate_count,
        "supported_candidate_count": (evaluation.supported_candidate_count),
        "unsupported_candidate_count": (evaluation.unsupported_candidate_count),
        "candidate_precision": evaluation.candidate_precision,
        "annotation_marking_count": (evaluation.annotation_marking_count),
        "recalled_marking_count": evaluation.recalled_marking_count,
        "marking_instance_recall": evaluation.marking_instance_recall,
        "annotation_length_pixels": (evaluation.annotation_length_pixels),
        "covered_length_pixels": evaluation.covered_length_pixels,
        "centerline_coverage": evaluation.centerline_coverage,
        "candidate_union_area_pixels": (evaluation.candidate_union_area_pixels),
        "candidate_image_coverage": evaluation.candidate_image_coverage,
        "tolerance_pixels": evaluation.tolerance_pixels,
        "is_correctly_empty": evaluation.is_correctly_empty,
        "candidates": [
            {
                **asdict(candidate),
                "bounding_box_area": candidate.bounding_box_area,
            }
            for candidate in evaluation.candidates
        ],
        "assessments": [
            {
                **asdict(assessment),
                "is_supported": assessment.is_supported,
            }
            for assessment in evaluation.assessments
        ],
        "marking_coverages": [
            {
                **asdict(coverage),
                "coverage": coverage.coverage,
                "is_recalled": coverage.is_recalled,
            }
            for coverage in evaluation.marking_coverages
        ],
    }


def serialize_dataset_candidates(
    evaluation: DatasetRoadCandidateEvaluation,
) -> dict[str, Any]:
    return {
        "image_count": evaluation.image_count,
        "evaluated_image_count": evaluation.evaluated_image_count,
        "excluded_image_count": evaluation.excluded_image_count,
        "evaluation_coverage": evaluation.evaluation_coverage,
        "status_counts": evaluation.status_counts,
        "total_candidate_count": evaluation.total_candidate_count,
        "evaluated_candidate_count": evaluation.evaluated_candidate_count,
        "excluded_candidate_count": evaluation.excluded_candidate_count,
        "supported_candidate_count": evaluation.supported_candidate_count,
        "unsupported_candidate_count": (evaluation.unsupported_candidate_count),
        "candidate_precision": evaluation.candidate_precision,
        "annotation_marking_count": evaluation.annotation_marking_count,
        "recalled_marking_count": evaluation.recalled_marking_count,
        "missed_marking_count": evaluation.missed_marking_count,
        "marking_instance_recall": evaluation.marking_instance_recall,
        "annotation_length_pixels": evaluation.annotation_length_pixels,
        "covered_length_pixels": evaluation.covered_length_pixels,
        "centerline_coverage": evaluation.centerline_coverage,
        "mean_image_centerline_coverage": (evaluation.mean_image_centerline_coverage),
        "mean_candidate_image_coverage": (evaluation.mean_candidate_image_coverage),
        "mean_evaluated_candidate_image_coverage": (
            evaluation.mean_evaluated_candidate_image_coverage
        ),
        "images_with_candidates": evaluation.images_with_candidates,
        "positive_reference_image_count": (evaluation.positive_reference_image_count),
        "negative_reference_image_count": (evaluation.negative_reference_image_count),
        "correctly_empty_image_count": (evaluation.correctly_empty_image_count),
        "negative_images_with_candidates": (evaluation.negative_images_with_candidates),
        "positive_images_without_candidates": (
            evaluation.positive_images_without_candidates
        ),
        "correctly_empty_rate": evaluation.correctly_empty_rate,
    }


def build_road_baseline_report(
    result: RoadBaselineBenchmarkResult,
    annotations_path: Path,
    annotations_sha256: str,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    timestamp = timestamp or datetime.now(timezone.utc)

    if timestamp.utcoffset() is None:
        raise ValueError("Report timestamp must be timezone-aware")

    timestamp = timestamp.astimezone(timezone.utc)

    categorical = result.categorical
    candidates = result.candidates

    categorical_summary = None

    if categorical is not None:
        categorical_summary = {
            "image_count": categorical.image_count,
            "region_status_counts": dict(categorical.region_status_counts),
            "marking_status_counts": dict(categorical.marking_status_counts),
            "unmatched_predicted_region_count": (
                categorical.unmatched_predicted_region_count
            ),
            "unmatched_predicted_marking_count": (
                categorical.unmatched_predicted_marking_count
            ),
            "metrics": {
                metrics.attribute: serialize_categorical_metrics(metrics)
                for metrics in categorical.metrics
            },
        }

    images = []

    for baseline, candidate in zip(
        result.evaluations,
        result.candidate_evaluations,
        strict=True,
    ):
        spatial = baseline.spatial

        images.append(
            {
                "image_id": baseline.image_id,
                "diagnostics": asdict(baseline.prediction.diagnostics),
                "spatial": {
                    **asdict(spatial),
                    "road_evaluated": spatial.road_evaluated,
                    "markings_evaluated": spatial.markings_evaluated,
                },
                "categorical": {
                    "region_status": (baseline.categorical.region_status),
                    "marking_status": (baseline.categorical.marking_status),
                    "unmatched_predicted_region_count": (
                        baseline.categorical.unmatched_predicted_region_count
                    ),
                    "unmatched_predicted_marking_count": (
                        baseline.categorical.unmatched_predicted_marking_count
                    ),
                    "observations": [
                        {
                            **asdict(observation),
                            "status": observation.status,
                        }
                        for observation in (baseline.categorical.observations)
                    ],
                    "metrics": {
                        metrics.attribute: (serialize_categorical_metrics(metrics))
                        for metrics in baseline.categorical.metrics
                    },
                },
                "marking_candidates": serialize_image_candidates(candidate),
            }
        )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": REPORT_TYPE,
        "source": result.source,
        "timestamp": timestamp.isoformat(),
        "annotations": {
            "path": str(annotations_path),
            "sha256": annotations_sha256,
            "split": result.source_split,
        },
        "configuration": {
            "categorical": asdict(result.configuration),
            "marking_candidates": asdict(result.candidate_configuration),
            "evaluation_scope": "road_extractor_diagnostic",
        },
        "unsupported_features": list(result.unsupported_features),
        "limitations": list(REPORT_LIMITATIONS),
        "completion": {
            "requested_image_count": result.requested_image_count,
            "successful_image_count": result.successful_image_count,
            "failed_image_count": result.failed_image_count,
            "completion_rate": result.completion_rate,
            "is_complete": result.is_complete,
            "failure_stage_counts": result.failure_stage_counts,
        },
        "diagnostics": {
            "total_line_count": result.total_line_count,
            "total_marking_candidate_count": (result.total_marking_candidate_count),
            "images_with_lines": result.images_with_lines,
            "images_with_marking_candidates": (result.images_with_marking_candidates),
        },
        "spatial": {
            "road_status_counts": result.road_status_counts,
            "marking_status_counts": result.marking_status_counts,
            "road_evaluated_image_count": sum(
                evaluation.spatial.road_evaluated for evaluation in result.evaluations
            ),
            "marking_evaluated_image_count": sum(
                evaluation.spatial.markings_evaluated
                for evaluation in result.evaluations
            ),
        },
        "categorical": categorical_summary,
        "marking_candidates": (
            serialize_dataset_candidates(candidates) if candidates is not None else None
        ),
        "runtime": {
            "benchmark_execution_time_ms": result.execution_time_ms,
            "extraction_sample_count": result.successful_image_count,
            "total_extraction_time_ms": (result.total_extraction_time_ms),
            "mean_extraction_time_ms": result.mean_extraction_time_ms,
            "median_extraction_time_ms": (result.median_extraction_time_ms),
            "extraction_times_ms": list(result.extraction_times_ms),
        },
        "images": images,
        "failures": [asdict(failure) for failure in result.failures],
    }


def write_road_baseline_report(
    report: dict[str, Any],
    output_directory: Path,
) -> Path:
    output_directory = Path(output_directory)

    timestamp = datetime.fromisoformat(report["timestamp"])

    split = report["annotations"]["split"]

    if split not in ("smoke", "development", "test"):
        raise ValueError("Invalid report split")

    filename = f"road_baseline_{split}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_directory / filename

    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_directory,
            prefix=".road_baseline_",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

        temporary_path.replace(output_path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return output_path
