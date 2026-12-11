import argparse
import hashlib
from pathlib import Path

from src.evaluation.road_annotation_dataset import (
    load_road_annotations,
)
from src.evaluation.road_baseline_benchmark import (
    RoadBaselineBenchmark,
)
from src.evaluation.road_baseline_report import (
    build_road_baseline_report,
    write_road_baseline_report,
)
from src.evaluation.road_candidate_metrics import (
    RoadCandidateConfiguration,
)


def format_percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.2%}"


def format_milliseconds(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.2f} ms"


def print_summary(report: dict) -> None:
    completion = report["completion"]
    diagnostics = report["diagnostics"]
    spatial = report["spatial"]
    runtime = report["runtime"]

    print("\n=== ROAD BASELINE BENCHMARK ===")

    print(f"Source: {report['source']}")
    print(f"Split: {report['annotations']['split']}")
    print(f"Requested images: {completion['requested_image_count']}")
    print(f"Successful images: {completion['successful_image_count']}")
    print(f"Failed images: {completion['failed_image_count']}")

    print(f"Completion rate: {format_percentage(completion['completion_rate'])}")

    print("\n=== LEGACY EXTRACTOR DIAGNOSTICS ===")

    print(f"Total detected lines: {diagnostics['total_line_count']}")

    print(f"Total marking proposals: {diagnostics['total_marking_candidate_count']}")

    print(f"Images with lines: {diagnostics['images_with_lines']}")

    print(
        "Images with marking proposals: "
        f"{diagnostics['images_with_marking_candidates']}"
    )

    print("\n=== SPATIAL CAPABILITY ===")

    print(f"Road surface evaluated images: {spatial['road_evaluated_image_count']}")

    print(
        "Verified marking geometry evaluated images: "
        f"{spatial['marking_evaluated_image_count']}"
    )

    print("\nRoad surface status:")

    for status, count in spatial["road_status_counts"].items():
        print(f"    {status}: {count}")

    print("\nMarking geometry status:")

    for status, count in spatial["marking_status_counts"].items():
        print(f"    {status}: {count}")

    print("\n=== MARKING PROPOSAL EVALUATION ===")

    candidates = report["marking_candidates"]

    if candidates is None:
        print("No successful candidate evaluations.")

    else:
        for label, key in (
            ("Evaluated images", "evaluated_image_count"),
            ("Excluded images", "excluded_image_count"),
            ("Total proposals", "total_candidate_count"),
            ("Evaluated proposals", "evaluated_candidate_count"),
            ("Excluded proposals", "excluded_candidate_count"),
            ("Supported proposals", "supported_candidate_count"),
            ("Unsupported proposals", "unsupported_candidate_count"),
            ("Annotated markings", "annotation_marking_count"),
            ("Recalled markings", "recalled_marking_count"),
            ("Missed markings", "missed_marking_count"),
            ("Positive reference images", "positive_reference_image_count"),
            ("Negative reference images", "negative_reference_image_count"),
            ("Correctly empty images", "correctly_empty_image_count"),
            (
                "Negative images with proposals",
                "negative_images_with_candidates",
            ),
            (
                "Positive images without proposals",
                "positive_images_without_candidates",
            ),
        ):
            print(f"{label}: {candidates[key]}")

        print()

        for label, key in (
            ("Evaluation coverage", "evaluation_coverage"),
            ("Proposal support precision", "candidate_precision"),
            ("Marking instance proposal recall", "marking_instance_recall"),
            ("Pooled centerline coverage", "centerline_coverage"),
            (
                "Mean image centerline coverage",
                "mean_image_centerline_coverage",
            ),
            (
                "Mean proposal bounding-box image coverage",
                "mean_candidate_image_coverage",
            ),
            (
                "Mean evaluated proposal image coverage",
                "mean_evaluated_candidate_image_coverage",
            ),
            ("Correctly empty rate", "correctly_empty_rate"),
        ):
            print(f"{label}: {format_percentage(candidates[key])}")

        print("\nCandidate evaluation status:")

        for status, count in candidates["status_counts"].items():
            print(f"    {status}: {count}")

    print("\n=== CATEGORICAL CAPABILITY ===")

    categorical = report["categorical"]

    if categorical is None:
        print("No successful categorical evaluations.")

    else:
        print(
            f"{'Attribute':22} | "
            f"{'Evaluable':>9} | "
            f"{'Missing':>7} | "
            f"{'Excluded':>8} | "
            f"{'Accuracy':>9} | "
            f"{'Coverage':>9}"
        )

        print("-" * 84)

        for attribute, metrics in categorical["metrics"].items():
            accuracy = format_percentage(metrics["classification_accuracy"])

            coverage = format_percentage(metrics["classification_coverage"])

            print(
                f"{attribute:22} | "
                f"{metrics['evaluable_count']:9} | "
                f"{metrics['missing_prediction_count']:7} | "
                f"{metrics['excluded_reference_count']:8} | "
                f"{accuracy:>9} | "
                f"{coverage:>9}"
            )

    print("\n=== PER-IMAGE PROPOSAL RESULTS ===")

    for image in report["images"]:
        candidate = image["marking_candidates"]

        precision = format_percentage(candidate["candidate_precision"])

        recall = format_percentage(candidate["marking_instance_recall"])

        coverage = format_percentage(candidate["centerline_coverage"])

        print(
            f"{image['image_id']} | "
            f"{candidate['status']} | "
            f"Proposals: {candidate['candidate_count']} | "
            f"Support: {precision} | "
            f"Recall: {recall} | "
            f"Centerline: {coverage}"
        )

    print("\n=== RUNTIME ===")

    print(f"Benchmark execution: {runtime['benchmark_execution_time_ms'] / 1000:.2f} s")

    print(f"Extraction timing samples: {runtime['extraction_sample_count']}")

    print(
        "Mean extraction time: "
        f"{format_milliseconds(runtime['mean_extraction_time_ms'])}"
    )

    print(
        "Median extraction time: "
        f"{format_milliseconds(runtime['median_extraction_time_ms'])}"
    )

    if report["failures"]:
        print("\n=== FAILURES ===")

        for failure in report["failures"]:
            print(
                f"{failure['image_id']} | "
                f"{failure['stage']} | "
                f"{failure['error_type']}: "
                f"{failure['message']}"
            )

    print("\n=== LIMITATIONS ===")

    for limitation in report["limitations"]:
        print(f"- {limitation}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the isolated legacy road extractor "
            "against verified road annotations."
        ),
    )

    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/benchmarks/road_baseline"),
    )

    parser.add_argument(
        "--require-complete-split",
        action="store_true",
    )

    parser.add_argument(
        "--tolerance-fraction",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--minimum-marking-coverage",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    try:
        candidate_configuration = RoadCandidateConfiguration(
            tolerance_fraction=args.tolerance_fraction,
            minimum_marking_coverage=args.minimum_marking_coverage,
        )

        annotations_path = args.annotations.resolve()

        annotations_sha256 = hashlib.sha256(annotations_path.read_bytes()).hexdigest()

        dataset = load_road_annotations(
            annotation_path=annotations_path,
            root=args.root,
            require_verified=True,
            require_complete_split=args.require_complete_split,
        )

        current_sha256 = hashlib.sha256(annotations_path.read_bytes()).hexdigest()

        if current_sha256 != annotations_sha256:
            raise ValueError("Annotation file changed during loading")

    except (ValueError, OSError) as error:
        parser.error(str(error))

    print("=== ROAD BASELINE CONFIGURATION ===")

    print(f"Annotations: {annotations_path}")
    print(f"Split: {dataset.source_split}")
    print(f"Images: {dataset.sample_count}")
    print(f"Verified images: {dataset.verified_count}")

    print(f"Candidate tolerance fraction: {candidate_configuration.tolerance_fraction}")

    print(
        f"Minimum marking coverage: {candidate_configuration.minimum_marking_coverage}"
    )

    print("Extractor: legacy road extractor only")

    benchmark = RoadBaselineBenchmark(
        candidate_configuration=candidate_configuration,
    )

    result = benchmark.run(dataset)

    report = build_road_baseline_report(
        result=result,
        annotations_path=annotations_path,
        annotations_sha256=annotations_sha256,
    )

    output_path = write_road_baseline_report(
        report=report,
        output_directory=args.output_dir,
    )

    print_summary(report)

    print(f"\nReport saved: {output_path}")

    if not result.is_complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
