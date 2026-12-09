import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from src.evaluation.text_annotation import ImageTextAnnotation
from src.evaluation.text_annotation_dataset import (
    AnnotationValidationError,
    load_text_annotations,
)
from src.evaluation.text_benchmark import TextBenchmarkRunner
from src.evaluation.text_prediction_adapter import (
    TextPredictionAdapter,
    TextPredictionBundle,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.services.ocr_configuration import (
    OCR_PROFILES,
    get_ocr_configuration,
)


def format_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def print_summary(report: dict[str, Any]) -> None:
    print("\n=== GEOGRAPHIC TEXT BENCHMARK ===")

    configuration = report["configuration"]

    print(f"OCR profile: {configuration['ocr_profile']}")
    print(f"OCR languages: {configuration['ocr_languages']}")
    print(f"Preprocessing: {configuration['ocr_preprocessing']}")

    print(f"Mode: {report['evaluation_mode']}")
    print(f"Total samples: {report['total_samples']}")
    print(f"Successful: {report['successful_samples']}")
    print(f"Failed: {report['failed_samples']}")
    print(f"Skipped: {report['skipped_samples']}")
    print(f"Verified: {report['verified_samples']}")

    if report["evaluation_mode"] == "diagnostic":
        print("\nWARNING: Diagnostic results are not formal accuracy measurements.")

    metrics = report["metrics"]
    detection = metrics["detection"]

    print("\n=== TEXT DETECTION ===")

    for key in (
        "matched_regions",
        "unmatched_annotations",
        "unmatched_predictions",
        "invalid_geometry_predictions",
        "total_predictions",
    ):
        print(f"{key}: {detection[key]}")

    print(
        f"Annotated region recall: {format_rate(detection['annotated_region_recall'])}"
    )

    print(f"Mean matched IoU: {format_rate(detection['mean_matched_iou'])}")

    print(f"Formal detection precision: {format_rate(detection['precision'])}")

    for heading, key in (
        (
            "CONDITIONAL RECOGNITION",
            "conditional_recognition",
        ),
        (
            "ANNOTATION-CONDITIONED RECOGNITION",
            "annotation_conditioned_recognition",
        ),
    ):
        summary = metrics[key]

        print(f"\n=== {heading} ===")
        print(f"Regions: {summary['sample_count']}")

        print(f"CER: {format_rate(summary['character_error_rate'])}")

        print(f"WER: {format_rate(summary['word_error_rate'])}")

        print(f"Exact match: {format_rate(summary['exact_match_accuracy'])}")

    print("\n=== RECOGNITION BY SCRIPT ===")

    for script, summary in metrics["recognition_by_script"].items():
        print(
            f"{script} | "
            f"regions={summary['sample_count']} | "
            f"CER={format_rate(summary['character_error_rate'])}"
        )

    print("\n=== CONTEXT RETENTION ===")

    context = metrics["context_retention"]

    print(f"Direct retained: {context['true_positives']}")
    print(f"Direct excluded: {context['false_negatives']}")
    print(f"Non-geographic retained: {context['false_positives']}")
    print(f"Non-geographic excluded: {context['true_negatives']}")

    print(f"Direct evidence retention: {format_rate(context['recall'])}")

    print(f"Non-geographic retention: {format_rate(context['false_positive_rate'])}")

    print("\n=== GEOGRAPHIC ENTITIES ===")

    for key in (
        "retrieved_entities",
        "accepted_entities",
    ):
        summary = metrics[key]

        print(f"\n{key}")
        print(f"Matched: {summary['matched_entities']}")

        print(f"Unmatched predictions: {summary['unmatched_predicted_entities']}")

        print(f"Unmatched references: {summary['unmatched_reference_entities']}")

        print(
            "Annotated entity recall: "
            f"{format_rate(summary['annotated_entity_recall'])}"
        )

        print(f"Formal precision: {format_rate(summary['precision'])}")

    print("\n=== INTERPRETATION STATUS ===")

    for status, count in metrics["interpretation_status_counts"].items():
        print(f"{status}: {count}")

    print("\n=== REGION FAILURE CATEGORIES ===")

    for category, count in sorted(
        metrics["region_failure_counts"].items(),
        key=lambda item: (-item[1], item[0]),
    ):
        print(f"{category}: {count}")

    print("\n=== FAILED SAMPLES ===")

    for failure in report["failures"]:
        print(f"{failure['image_id']} | {failure['error_type']} | {failure['message']}")

    print(f"\nBenchmark execution: {report['execution_time_ms'] / 1000:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate geographic text evidence")

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/benchmarks"),
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        choices=range(1, 101),
        default=100,
        metavar="1-100",
    )

    parser.add_argument(
        "--ocr-profile",
        choices=tuple(OCR_PROFILES),
        default="baseline",
    )

    parser.add_argument(
        "--diagnostic",
        action="store_true",
    )

    parser.add_argument(
        "--confirm-complete-annotations",
        action="store_true",
        help=(
            "Assert that verified annotations exhaustively "
            "cover evaluated text and geographic entities."
        ),
    )

    parser.add_argument(
        "--ignore-case",
        action="store_true",
    )

    args = parser.parse_args()

    if not 0 < args.iou_threshold <= 1:
        parser.error("IoU threshold must be in (0, 1]")

    if not args.diagnostic and not args.confirm_complete_annotations:
        parser.error("Formal evaluation requires --confirm-complete-annotations")

    try:
        dataset = load_text_annotations(
            annotation_path=args.annotations,
            root=Path.cwd(),
            require_verified=not args.diagnostic,
        )
    except AnnotationValidationError as error:
        parser.exit(
            1,
            f"Annotation validation failed: {error}\n",
        )

    annotation_hash = hashlib.sha256(args.annotations.read_bytes()).hexdigest()

    manifest_hash = hashlib.sha256(dataset.source_manifest.read_bytes()).hexdigest()

    ocr_configuration = get_ocr_configuration(args.ocr_profile)

    os.environ["GEOINFERENCE_OCR_PROFILE"] = ocr_configuration.profile

    import cv2

    from src.core.application import Application
    from src.core.image import ImageData

    configuration = ReasoningConfiguration()

    start = perf_counter()

    application = Application(
        enable_knowledge=True,
        enable_reasoning=False,
        reasoning_configuration=configuration,
    )

    initialization_time = (perf_counter() - start) * 1000

    adapter = TextPredictionAdapter(configuration)

    def predict(
        annotation: ImageTextAnnotation,
    ) -> TextPredictionBundle:
        print(f"\nEvaluating {annotation.image_id}")

        pixels = cv2.imread(str(annotation.image_path))

        if pixels is None:
            raise ValueError(f"Cannot load image: {annotation.image_path}")

        height, width, channels = pixels.shape

        image = ImageData(
            image=pixels,
            width=width,
            height=height,
            channels=channels,
            path=str(annotation.image_path),
        )

        result = application.run(
            image,
            top_k=args.top_k,
        )

        return adapter.adapt(result)

    try:
        runner = TextBenchmarkRunner(
            prediction_provider=predict,
            iou_threshold=args.iou_threshold,
            case_sensitive=not args.ignore_case,
            diagnostic=args.diagnostic,
        )

        report = runner.run(dataset)

    finally:
        application.close()

    timestamp = datetime.now(timezone.utc)

    report["configuration"] = {
        "annotations": str(args.annotations),
        "annotations_sha256": annotation_hash,
        "manifest": str(dataset.source_manifest),
        "manifest_sha256": manifest_hash,
        "timestamp": timestamp.isoformat(),
        "top_k": args.top_k,
        "ocr_profile": ocr_configuration.profile,
        "ocr_languages": list(ocr_configuration.languages),
        "ocr_preprocessing": (ocr_configuration.preprocessing),
        "ocr_gpu": ocr_configuration.gpu,
        "ocr_configuration": asdict(ocr_configuration),
        "reasoning_configuration": asdict(configuration),
        "application_initialization_ms": (initialization_time),
        "complete_annotations_asserted": (args.confirm_complete_annotations),
        "matching_policy": "one_to_one_axis_aligned_iou",
        "recognition_normalization": "NFC_whitespace",
        "word_tokenization": "whitespace",
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"text_{dataset.source_split}_"
        f"{report['evaluation_mode']}_"
        f"{ocr_configuration.profile}_"
        f"{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    )

    output_path = args.output_dir / filename
    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    temporary_path.replace(output_path)

    print_summary(report)

    print(f"\nReport saved: {output_path}")

    if report["failed_samples"] or not report["successful_samples"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
