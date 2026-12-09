import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.evaluation.text_annotation import (
    AnnotationBounds,
    GeographicReferentAnnotation,
    ImageTextAnnotation,
    TextAnnotationDataset,
    TextRegionAnnotation,
)
from src.evaluation.text_benchmark import (
    TextBenchmarkRunner,
    aggregate_text_evaluations,
    ratio,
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


def record(
    image_id="image_a",
    status="verified",
):
    return ImageTextAnnotation(
        image_id=image_id,
        image_path=Path(f"{image_id}.jpg"),
        annotation_status=status,
        text_regions=(
            TextRegionAnnotation(
                transcription="INDIA",
                bbox=BOUNDS,
                legibility="clear",
                role="government_vehicle",
                script="Latin",
                geographic_use="direct",
                referents=(
                    GeographicReferentAnnotation(
                        text="INDIA",
                        entity_type="country",
                        name="India",
                        country_code="IN",
                        relationship="institutional_affiliation",
                    ),
                ),
            ),
        ),
    )


def dataset(records):
    return TextAnnotationDataset(
        schema_version=1,
        dataset_type="geographic_text_annotation",
        source_manifest=Path("manifest.csv"),
        source_split="development",
        path_base="repository_root",
        records=tuple(records),
    )


def perfect_prediction(annotation):
    return TextPredictionBundle(
        detections=(
            OCRPrediction(
                evidence_index=0,
                text="INDIA",
                confidence=0.9,
                bbox=BOUNDS,
            ),
        ),
        retained_indices=(0,),
        excluded_indices=(),
        interpretations=(
            EntityInterpretation(
                entity=GeographicEntityKey(
                    entity_type="country",
                    country_code="IN",
                    name="India",
                ),
                evidence_indices=(0,),
                matched_text="INDIA",
                status="accepted",
                reliability=0.45,
                reason="Test",
            ),
        ),
        reconstructed_observation_count=0,
    )


def empty_prediction(annotation):
    return TextPredictionBundle(
        detections=(),
        retained_indices=(),
        excluded_indices=(),
        interpretations=(),
        reconstructed_observation_count=0,
    )


def test_ratio():
    assert ratio(1, 2) == 0.5
    assert ratio(0, 2) == 0.0
    assert ratio(0, 0) is None


def test_formal_benchmark():
    runner = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
    )

    report = runner.run(dataset([record()]))

    assert report["evaluation_mode"] == "formal"
    assert report["successful_samples"] == 1
    assert report["failed_samples"] == 0

    metrics = report["metrics"]

    assert metrics["detection"]["precision"] == 1.0
    assert metrics["detection"]["recall"] == 1.0

    assert metrics["retrieved_entities"]["precision"] == 1.0
    assert metrics["accepted_entities"]["recall"] == 1.0


def test_unverified_dataset_rejected_before_inference():
    calls = []

    def provider(annotation):
        calls.append(annotation.image_id)
        return perfect_prediction(annotation)

    runner = TextBenchmarkRunner(
        prediction_provider=provider,
    )

    with pytest.raises(ValueError):
        runner.run(dataset([record(status="review_required")]))

    assert calls == []


def test_diagnostic_allows_unverified():
    runner = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
        diagnostic=True,
    )

    report = runner.run(dataset([record(status="review_required")]))

    assert report["evaluation_mode"] == "diagnostic"
    assert report["successful_samples"] == 1

    metrics = report["metrics"]

    assert metrics["detection"]["precision"] is None
    assert metrics["detection"]["recall"] is None

    assert metrics["detection"]["annotated_region_recall"] == 1.0

    assert metrics["retrieved_entities"]["precision"] is None
    assert metrics["retrieved_entities"]["recall"] is None


def test_diagnostic_does_not_enable_formal_metrics():
    report = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
        diagnostic=True,
    ).run(dataset([record()]))

    assert not report["metrics"]["formal_metrics_enabled"]


def test_pending_annotations_skipped():
    pending = replace(
        record(status="pending"),
        text_regions=(),
    )

    report = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
        diagnostic=True,
    ).run(dataset([pending]))

    assert report["skipped_samples"] == 1
    assert report["successful_samples"] == 0


def test_inference_failure_recorded():
    def provider(annotation):
        raise RuntimeError("Synthetic failure")

    report = TextBenchmarkRunner(
        prediction_provider=provider,
    ).run(dataset([record()]))

    assert report["failed_samples"] == 1
    assert report["successful_samples"] == 0

    failure = report["failures"][0]

    assert failure["error_type"] == "RuntimeError"
    assert failure["message"] == "Synthetic failure"


def test_benchmark_continues_after_failure():
    def provider(annotation):
        if annotation.image_id == "bad":
            raise RuntimeError("Failure")

        return perfect_prediction(annotation)

    report = TextBenchmarkRunner(
        prediction_provider=provider,
    ).run(
        dataset(
            [
                record("bad"),
                record("good"),
            ]
        )
    )

    assert report["total_samples"] == 2
    assert report["failed_samples"] == 1
    assert report["successful_samples"] == 1


def test_provider_called_once_per_image():
    calls = []

    def provider(annotation):
        calls.append(annotation.image_id)
        return perfect_prediction(annotation)

    TextBenchmarkRunner(
        prediction_provider=provider,
    ).run(
        dataset(
            [
                record("a"),
                record("b"),
            ]
        )
    )

    assert calls == ["a", "b"]


def test_micro_aggregation():
    evaluator = ImageTextEvaluator()

    first = evaluator.evaluate(
        record("a"),
        perfect_prediction(record("a")),
    )

    second = evaluator.evaluate(
        record("b"),
        empty_prediction(record("b")),
    )

    metrics = aggregate_text_evaluations(
        [first, second],
        formal=True,
    )

    assert metrics["sample_count"] == 2
    assert metrics["detection"]["precision"] == 1.0
    assert metrics["detection"]["recall"] == 0.5

    assert metrics["annotation_conditioned_recognition"]["character_error_rate"] == 0.5

    assert metrics["conditional_recognition"]["character_error_rate"] == 0.0


def test_empty_aggregation():
    metrics = aggregate_text_evaluations([])

    assert metrics["sample_count"] == 0
    assert metrics["detection"]["annotated_region_recall"] is None

    assert metrics["conditional_recognition"]["character_error_rate"] is None


def test_formal_aggregation_rejects_unverified():
    annotation = record(status="review_required")

    evaluation = ImageTextEvaluator().evaluate(
        annotation,
        perfect_prediction(annotation),
    )

    with pytest.raises(ValueError):
        aggregate_text_evaluations(
            [evaluation],
            formal=True,
        )


def test_entity_counts_aggregated_per_image():
    report = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
    ).run(
        dataset(
            [
                record("a"),
                record("b"),
            ]
        )
    )

    entities = report["metrics"]["retrieved_entities"]

    assert entities["matched_entities"] == 2


def test_failure_categories_aggregated():
    report = TextBenchmarkRunner(
        prediction_provider=empty_prediction,
    ).run(dataset([record()]))

    failures = report["metrics"]["region_failure_counts"]

    assert failures["unmatched_annotation"] == 1


def test_script_summary():
    report = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
    ).run(dataset([record()]))

    summary = report["metrics"]["recognition_by_script"]

    assert summary["Latin"]["sample_count"] == 1
    assert summary["Latin"]["character_error_rate"] == 0.0


def test_invalid_geometry_in_formal_precision():
    def provider(annotation):
        prediction = perfect_prediction(annotation)

        invalid = OCRPrediction(
            evidence_index=1,
            text="EXTRA",
            confidence=0.8,
            bbox=None,
            geometry_error="Invalid geometry",
        )

        return replace(
            prediction,
            detections=(
                *prediction.detections,
                invalid,
            ),
            retained_indices=(0, 1),
        )

    report = TextBenchmarkRunner(
        prediction_provider=provider,
    ).run(dataset([record()]))

    detection = report["metrics"]["detection"]

    assert detection["invalid_geometry_predictions"] == 1
    assert detection["precision"] == 0.5


def test_report_json_serializable():
    report = TextBenchmarkRunner(
        prediction_provider=perfect_prediction,
    ).run(dataset([record()]))

    serialized = json.dumps(
        report,
        allow_nan=False,
        ensure_ascii=False,
    )

    restored = json.loads(serialized)

    assert restored["successful_samples"] == 1
    assert restored["report_schema_version"] == 1
