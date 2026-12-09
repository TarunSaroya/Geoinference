from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from time import perf_counter
from typing import Any

from src.evaluation.text_annotation import (
    ImageTextAnnotation,
    TextAnnotationDataset,
)
from src.evaluation.text_evaluation_metrics import (
    BinaryClassificationMetrics,
)
from src.evaluation.text_evaluator import (
    ImageTextEvaluation,
    ImageTextEvaluator,
)
from src.evaluation.text_prediction_adapter import (
    TextPredictionBundle,
)
from src.evaluation.text_recognition_metrics import (
    TextRecognitionResult,
    summarize_recognition,
)

PredictionProvider = Callable[
    [ImageTextAnnotation],
    TextPredictionBundle,
]


def ratio(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    return numerator / denominator if denominator else None


def recognition_summary(
    results: Sequence[TextRecognitionResult],
) -> dict[str, Any]:
    summary = summarize_recognition(results)

    return {
        **asdict(summary),
        "character_error_rate": summary.character_error_rate,
        "word_error_rate": summary.word_error_rate,
        "exact_match_accuracy": summary.exact_match_accuracy,
    }


def classification_summary(
    metrics: BinaryClassificationMetrics,
) -> dict[str, Any]:
    return {
        **asdict(metrics),
        "sample_count": metrics.sample_count,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "accuracy": metrics.accuracy,
        "specificity": metrics.specificity,
        "false_positive_rate": metrics.false_positive_rate,
        "false_negative_rate": metrics.false_negative_rate,
    }


def entity_summary(
    results: Sequence[ImageTextEvaluation],
    accepted_only: bool,
    formal: bool,
) -> dict[str, Any]:
    evaluations = [
        result.accepted_entities if accepted_only else result.retrieved_entities
        for result in results
    ]

    matched = sum(evaluation.true_positives for evaluation in evaluations)

    unmatched_predictions = sum(
        evaluation.false_positives for evaluation in evaluations
    )

    unmatched_references = sum(evaluation.false_negatives for evaluation in evaluations)

    return {
        "matched_entities": matched,
        "unmatched_predicted_entities": unmatched_predictions,
        "unmatched_reference_entities": unmatched_references,
        "annotated_entity_recall": ratio(
            matched,
            matched + unmatched_references,
        ),
        "precision": (
            ratio(
                matched,
                matched + unmatched_predictions,
            )
            if formal
            else None
        ),
        "recall": (
            ratio(
                matched,
                matched + unmatched_references,
            )
            if formal
            else None
        ),
        "f1": (
            ratio(
                2 * matched,
                2 * matched + unmatched_predictions + unmatched_references,
            )
            if formal
            else None
        ),
    }


def aggregate_text_evaluations(
    results: Sequence[ImageTextEvaluation],
    formal: bool = False,
) -> dict[str, Any]:
    if formal and any(result.annotation_status != "verified" for result in results):
        raise ValueError("Formal aggregation requires verified annotations")

    matched = sum(result.matching.true_positives for result in results)

    unmatched_annotations = sum(result.matching.false_negatives for result in results)

    unmatched_predictions = sum(
        len(result.unmatched_evidence_indices) for result in results
    )

    invalid_geometry = sum(len(result.invalid_geometry_indices) for result in results)

    total_predictions = sum(len(result.prediction.detections) for result in results)

    total_iou = sum(
        match.iou for result in results for match in result.matching.matches
    )

    recognition = [item for result in results for item in result.recognition_results]

    end_to_end = [
        item for result in results for item in result.end_to_end_recognition_results
    ]

    context = BinaryClassificationMetrics(
        true_positives=sum(result.context_metrics.true_positives for result in results),
        false_positives=sum(
            result.context_metrics.false_positives for result in results
        ),
        false_negatives=sum(
            result.context_metrics.false_negatives for result in results
        ),
        true_negatives=sum(result.context_metrics.true_negatives for result in results),
    )

    script_results: dict[
        str,
        list[TextRecognitionResult],
    ] = {}

    failures: Counter[str] = Counter()
    interpretation_statuses: Counter[str] = Counter()

    for result in results:
        for region in result.regions:
            failures.update(region.failure_categories)

            if region.recognition is not None:
                script_results.setdefault(
                    region.script,
                    [],
                ).append(region.recognition)

        interpretation_statuses.update(
            interpretation.status
            for interpretation in result.prediction.interpretations
        )

    indirect_matched = sum(result.indirect_matched_count for result in results)

    indirect_retained = sum(result.indirect_retained_count for result in results)

    return {
        "sample_count": len(results),
        "formal_metrics_enabled": formal,
        "detection": {
            "matched_regions": matched,
            "unmatched_annotations": unmatched_annotations,
            "unmatched_predictions": unmatched_predictions,
            "invalid_geometry_predictions": invalid_geometry,
            "total_predictions": total_predictions,
            "annotated_region_recall": ratio(
                matched,
                matched + unmatched_annotations,
            ),
            "mean_matched_iou": ratio(
                total_iou,
                matched,
            ),
            "precision": (ratio(matched, total_predictions) if formal else None),
            "recall": (
                ratio(
                    matched,
                    matched + unmatched_annotations,
                )
                if formal
                else None
            ),
            "f1": (
                ratio(
                    2 * matched,
                    total_predictions + matched + unmatched_annotations,
                )
                if formal
                else None
            ),
        },
        "conditional_recognition": recognition_summary(recognition),
        "annotation_conditioned_recognition": (recognition_summary(end_to_end)),
        "recognition_by_script": {
            script: recognition_summary(items)
            for script, items in sorted(script_results.items())
        },
        "context_retention": classification_summary(context),
        "indirect_text": {
            "matched_regions": indirect_matched,
            "retained_regions": indirect_retained,
            "retention_rate": ratio(
                indirect_retained,
                indirect_matched,
            ),
        },
        "uncertain_matched_regions": sum(
            result.uncertain_matched_count for result in results
        ),
        "retrieved_entities": entity_summary(
            results,
            accepted_only=False,
            formal=formal,
        ),
        "accepted_entities": entity_summary(
            results,
            accepted_only=True,
            formal=formal,
        ),
        "interpretation_status_counts": dict(interpretation_statuses),
        "region_failure_counts": dict(failures),
        "reconstructed_observations": sum(
            result.prediction.reconstructed_observation_count for result in results
        ),
    }


class TextBenchmarkRunner:
    def __init__(
        self,
        prediction_provider: PredictionProvider,
        iou_threshold: float = 0.5,
        case_sensitive: bool = True,
        diagnostic: bool = False,
    ) -> None:
        self.prediction_provider = prediction_provider

        self.evaluator = ImageTextEvaluator(
            iou_threshold=iou_threshold,
            case_sensitive=case_sensitive,
        )

        self.diagnostic = diagnostic

    def run(
        self,
        dataset: TextAnnotationDataset,
    ) -> dict[str, Any]:
        if not self.diagnostic:
            dataset.require_verified_records()

        start = perf_counter()

        results = []
        records = []
        failures = []
        skipped = []

        for annotation in dataset.records:
            if annotation.annotation_status == "pending":
                skipped.append(
                    {
                        "image_id": annotation.image_id,
                        "reason": "Annotation pending",
                    }
                )

                continue

            sample_start = perf_counter()

            try:
                prediction = self.prediction_provider(annotation)

                evaluation = self.evaluator.evaluate(
                    annotation,
                    prediction,
                )

                record = asdict(evaluation)

                record["execution_time_ms"] = (perf_counter() - sample_start) * 1000

                records.append(record)
                results.append(evaluation)

            except Exception as error:
                failures.append(
                    {
                        "image_id": annotation.image_id,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )

        return {
            "report_schema_version": 1,
            "evaluation_mode": ("diagnostic" if self.diagnostic else "formal"),
            "source_split": dataset.source_split,
            "total_samples": dataset.sample_count,
            "verified_samples": dataset.verified_count,
            "successful_samples": len(results),
            "failed_samples": len(failures),
            "skipped_samples": len(skipped),
            "execution_time_ms": (perf_counter() - start) * 1000,
            "iou_threshold": self.evaluator.iou_threshold,
            "case_sensitive": self.evaluator.case_sensitive,
            "metrics": aggregate_text_evaluations(
                results,
                formal=not self.diagnostic,
            ),
            "records": records,
            "failures": failures,
            "skipped": skipped,
        }
