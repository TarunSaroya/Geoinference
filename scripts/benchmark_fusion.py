import argparse
import hashlib
import json
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter

from src.core.application import Application
from src.evaluation.dataset import EvaluationDataset
from src.evaluation.fusion_benchmark import (
    FUSION_STRENGTHS,
    FusionBenchmarkRunner,
)
from src.reasoning.configuration import ReasoningConfiguration


def print_summary(report: dict) -> None:
    print("\n=== FUSION BENCHMARK SUMMARY ===")

    print(f"Total samples: {report['total_samples']}")
    print(f"Successful: {report['successful_samples']}")
    print(f"Failed: {report['failed_samples']}")

    baseline = report["baseline_metrics"]

    if baseline is None:
        print("No successful evaluations.")
        return

    print("\n=== GEOCLIP BASELINE ===")

    print(f"Mean error: {baseline['mean_error_km']:.2f} km")

    print(f"Median error: {baseline['median_error_km']:.2f} km")

    for threshold, accuracy in baseline["accuracy_at_distance"].items():
        print(f"Within {threshold} km: {accuracy:.2%}")

    print("\n=== CONFIGURATION COMPARISON ===")

    print(
        f"{'Strength':>8} | "
        f"{'Mean km':>10} | "
        f"{'Median km':>10} | "
        f"{'1 km':>7} | "
        f"{'25 km':>7} | "
        f"{'200 km':>7} | "
        f"{'750 km':>7} | "
        f"{'2500 km':>7}"
    )

    print("-" * 96)

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        metrics = summary["metrics"]
        accuracy = metrics["accuracy_at_distance"]

        print(
            f"{strength:>8} | "
            f"{metrics['mean_error_km']:10.2f} | "
            f"{metrics['median_error_km']:10.2f} | "
            f"{accuracy[1]:7.2%} | "
            f"{accuracy[25]:7.2%} | "
            f"{accuracy[200]:7.2%} | "
            f"{accuracy[750]:7.2%} | "
            f"{accuracy[2500]:7.2%}"
        )

    print("\n=== PREDICTION CHANGES ===")

    print(
        f"{'Strength':>8} | "
        f"{'Improved':>8} | "
        f"{'Degraded':>8} | "
        f"{'Unchanged':>9} | "
        f"{'Top change':>10} | "
        f"{'Mean gain km':>12}"
    )

    print("-" * 82)

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        print(
            f"{strength:>8} | "
            f"{summary['improved_predictions']:8} | "
            f"{summary['degraded_predictions']:8} | "
            f"{summary['unchanged_predictions']:9} | "
            f"{summary['top_candidate_changes']:10} | "
            f"{summary['mean_error_reduction_km']:12.2f}"
        )

    print("\n=== RECOVERED AND INTRODUCED FAILURES ===")

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        print(f"\nStrength {strength}")

        for threshold, changes in summary["threshold_changes"].items():
            print(
                f"    Within {threshold:4} km | "
                f"Recovered: "
                f"{changes['recovered_failures']:2} | "
                f"Introduced: "
                f"{changes['introduced_failures']:2} | "
                f"Net: {changes['net_recovered']:+3}"
            )

    print("\n=== COUNTRY ACCURACY ===")

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        accuracy = summary["country_accuracy"]

        if accuracy is None:
            continue

        print(
            f"Strength {strength:>4} | "
            f"{accuracy:.2%} | "
            f"Samples: {summary['country_sample_count']}"
        )

    coverage = report["evidence_coverage"]

    print("\n=== EVIDENCE COVERAGE ===")

    print(f"Images with geographic matches: {coverage['matched_images']}")

    print(f"Images with usable support: {coverage['usable_support_images']}")

    if coverage["matched_fraction"] is not None:
        print(f"Geographic match coverage: {coverage['matched_fraction']:.2%}")

    if coverage["usable_support_fraction"] is not None:
        print(f"Usable support coverage: {coverage['usable_support_fraction']:.2%}")

    print("\n=== CONDITIONAL ACCURACY ===")

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        conditional = summary["conditional_metrics"]

        if conditional is None:
            continue

        print(
            f"Strength {strength:>4} | "
            f"Samples: {conditional['sample_count']} | "
            f"Baseline mean: "
            f"{conditional['baseline']['mean_error_km']:.2f} km | "
            f"Fused mean: "
            f"{conditional['fused']['mean_error_km']:.2f} km"
        )

    print("\n=== RUNTIME ===")

    print(f"Benchmark execution: {report['execution_time_ms'] / 1000:.2f} s")

    runtime = report["runtime"]

    if runtime["mean_pipeline_ms"] is not None:
        print(f"Mean pipeline time: {runtime['mean_pipeline_ms']:.2f} ms")

    print(f"Warm samples: {runtime['warm_sample_count']}")

    if runtime["mean_warm_pipeline_ms"] is not None:
        print(f"Mean warm pipeline time: {runtime['mean_warm_pipeline_ms']:.2f} ms")

    if runtime["median_warm_pipeline_ms"] is not None:
        print(f"Median warm pipeline time: {runtime['median_warm_pipeline_ms']:.2f} ms")

    for strength, summary in report["metrics"].items():
        if summary is None:
            continue

        print(
            f"Strength {strength:>4} | "
            f"Mean reasoning: "
            f"{summary['mean_reasoning_time_ms']:.2f} ms"
        )

    valid = [summary for summary in report["metrics"].values() if summary is not None]

    best_mean = min(
        valid,
        key=lambda summary: (
            summary["metrics"]["mean_error_km"],
            summary["fusion_strength"],
        ),
    )

    best_median = min(
        valid,
        key=lambda summary: (
            summary["metrics"]["median_error_km"],
            summary["fusion_strength"],
        ),
    )

    best_25km = max(
        valid,
        key=lambda summary: (
            summary["metrics"]["accuracy_at_distance"][25],
            -summary["fusion_strength"],
        ),
    )

    print("\n=== DEVELOPMENT CONFIGURATION LEADERS ===")

    print(f"Lowest mean error: strength {best_mean['fusion_strength']}")

    print(f"Lowest median error: strength {best_median['fusion_strength']}")

    print(f"Highest 25 km accuracy: strength {best_25km['fusion_strength']}")

    print(
        "These are experimental leaders, "
        "not an automatically selected production configuration."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark geographic evidence fusion")

    parser.add_argument(
        "--manifest",
        default="data/evaluation/manifest.csv",
    )

    parser.add_argument(
        "--split",
        choices=["smoke", "development"],
        default="development",
    )

    parser.add_argument(
        "--output-dir",
        default="reports/benchmarks",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        choices=range(1, 101),
        default=100,
        metavar="1-100",
    )

    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=list(FUSION_STRENGTHS),
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    if any(not isfinite(strength) or strength < 0 for strength in args.strengths):
        parser.error("Fusion strengths must be finite and nonnegative")

    dataset = EvaluationDataset(args.manifest)

    samples = dataset.get_split(args.split)

    if args.limit is not None:
        samples = samples[: args.limit]

    if not samples:
        parser.error("No samples available for selected split")

    print(f"Dataset: {args.manifest}")
    print(f"Split: {args.split}")
    print(f"Samples: {len(samples)}")
    print(f"Candidate pool: {args.top_k}")
    print(f"Fusion strengths: {args.strengths}")

    configuration = ReasoningConfiguration()

    start = perf_counter()

    application = Application(
        enable_knowledge=True,
        enable_reasoning=False,
    )

    initialization_time = (perf_counter() - start) * 1000

    print(f"Application initialization: {initialization_time:.2f} ms")

    try:
        runner = FusionBenchmarkRunner(
            application=application,
            configuration=configuration,
            strengths=tuple(args.strengths),
            top_k=args.top_k,
        )

        report = runner.run(samples)

    finally:
        application.close()

    timestamp = datetime.now(timezone.utc)

    report["configuration"] = {
        "model": "geoclip_with_geographic_text_fusion",
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "split": args.split,
        "limit": args.limit,
        "timestamp": timestamp.isoformat(),
        "application_initialization_ms": initialization_time,
        "fusion_scope": "geographic_ocr_text",
        "score_type": "heuristic_log_score",
    }

    output_directory = Path(args.output_dir)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = f"fusion_{args.split}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"

    output_path = output_directory / filename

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

    if report["failed_samples"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
