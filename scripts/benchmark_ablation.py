import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.core.application import Application
from src.evaluation.ablation_benchmark import (
    AblationBenchmarkRunner,
)
from src.evaluation.dataset import EvaluationDataset
from src.reasoning.configuration import ReasoningConfiguration


def print_summary(report: dict) -> None:
    print("\n=== ABLATION BENCHMARK SUMMARY ===")

    print(f"Total samples: {report['total_samples']}")
    print(f"Successful: {report['successful_samples']}")
    print(f"Failed: {report['failed_samples']}")
    print(f"Candidate pool: {report['candidate_count']}")
    print(f"Fusion strength: {report['fusion_strength']}")

    if not report["successful_samples"]:
        print("No successful evaluations.")
        return

    print("\n=== GEOGRAPHIC ACCURACY ===")

    print(
        f"{'Experiment':16} | "
        f"{'Mean km':>10} | "
        f"{'Median km':>10} | "
        f"{'1 km':>7} | "
        f"{'25 km':>7} | "
        f"{'200 km':>7} | "
        f"{'750 km':>7} | "
        f"{'2500 km':>7}"
    )

    print("-" * 105)

    for experiment_id, summary in report["metrics"].items():
        if summary is None:
            continue

        metrics = summary["metrics"]

        accuracy = metrics["accuracy_at_distance"]

        print(
            f"{experiment_id:16} | "
            f"{metrics['mean_error_km']:10.2f} | "
            f"{metrics['median_error_km']:10.2f} | "
            f"{accuracy[1]:7.2%} | "
            f"{accuracy[25]:7.2%} | "
            f"{accuracy[200]:7.2%} | "
            f"{accuracy[750]:7.2%} | "
            f"{accuracy[2500]:7.2%}"
        )

    print("\n=== TOP-K RECALL ===")

    for experiment_id, summary in report["metrics"].items():
        if summary is None:
            continue

        print(f"\n{experiment_id}")

        for count, thresholds in summary["top_k_recall"].items():
            print(
                f"    Top {count:3} | "
                f"1 km: {thresholds[1]:7.2%} | "
                f"25 km: {thresholds[25]:7.2%} | "
                f"200 km: {thresholds[200]:7.2%} | "
                f"750 km: {thresholds[750]:7.2%} | "
                f"2500 km: {thresholds[2500]:7.2%}"
            )

    print("\n=== COUNTRY ACCURACY ===")

    for experiment_id, summary in report["metrics"].items():
        if summary is None:
            continue

        accuracy = summary["country_accuracy"]

        if accuracy is None:
            print(f"{experiment_id:16} | unavailable")
            continue

        print(
            f"{experiment_id:16} | "
            f"{accuracy:.2%} | "
            f"Samples: {summary['country_sample_count']}"
        )

    print("\n=== COMPARATIVE EFFECTIVENESS ===")

    for comparison in report["comparisons"].values():
        if comparison is None:
            continue

        metrics = comparison["comparison"]

        print(f"\n{comparison['reference_id']} -> {comparison['experiment_id']}")

        print(f"    Improved: {metrics['improved_predictions']}")

        print(f"    Degraded: {metrics['degraded_predictions']}")

        print(f"    Unchanged: {metrics['unchanged_predictions']}")

        print(f"    Top candidate changes: {comparison['top_candidate_changes']}")

        print(f"    Mean error reduction: {metrics['mean_error_reduction_km']:.2f} km")

        for threshold, recovered in metrics["recovered_failures"].items():
            introduced = metrics["introduced_failures"][threshold]

            net = metrics["net_recovered_failures"][threshold]

            print(
                f"    Within {threshold:4} km | "
                f"Recovered: {recovered:2} | "
                f"Introduced: {introduced:2} | "
                f"Net: {net:+3}"
            )

    print("\n=== EVIDENCE COVERAGE ===")

    for experiment_id, summary in report["metrics"].items():
        if summary is None:
            continue

        coverage = summary["evidence_coverage"]

        print(f"\n{experiment_id}")

        print(f"    Eligible attribute images: {coverage['eligible_attribute_images']}")

        print(
            "    Compatible attribute images: "
            f"{coverage['compatible_attribute_images']}"
        )

        print(f"    Applied attribute images: {coverage['applied_attribute_images']}")

        print(f"    Usable attribute images: {coverage['usable_attribute_images']}")

        print(f"    Usable text images: {coverage['usable_text_images']}")

        print(f"    Attribute coverage: {coverage['usable_attribute_fraction']:.2%}")

        print(
            "    Total usable evidence coverage: "
            f"{coverage['usable_support_fraction']:.2%}"
        )

        for attribute, count in coverage[
            "applied_attribute_candidate_contribution_counts"
        ].items():
            print(f"    Applied {attribute}: {count} candidate contributions")

    print("\n=== CONDITIONAL ATTRIBUTE EFFECTIVENESS ===")

    for comparison in report["comparisons"].values():
        if comparison is None:
            continue

        conditional = comparison["conditional_attribute_comparison"]

        if conditional is None:
            continue

        print(
            f"{comparison['reference_id']} -> "
            f"{comparison['experiment_id']} | "
            f"Samples: {conditional['sample_count']} | "
            f"Mean reduction: "
            f"{conditional['mean_error_reduction_km']:.2f} km"
        )

    print("\n=== RUNTIME ===")

    runtime = report["runtime"]

    print(f"Benchmark execution: {report['execution_time_ms'] / 1000:.2f} s")

    print(f"Mean shared pipeline: {runtime['mean_shared_pipeline_ms']:.2f} ms")

    print(f"Warm samples: {runtime['warm_sample_count']}")

    if runtime["mean_warm_pipeline_ms"] is not None:
        print(f"Mean warm pipeline: {runtime['mean_warm_pipeline_ms']:.2f} ms")

    if runtime["median_warm_pipeline_ms"] is not None:
        print(f"Median warm pipeline: {runtime['median_warm_pipeline_ms']:.2f} ms")

    for experiment_id, summary in report["metrics"].items():
        if summary is None:
            continue

        print(
            f"{experiment_id:16} | "
            f"Mean reasoning: "
            f"{summary['mean_reasoning_time_ms']:.2f} ms"
        )

    print(
        "\nDevelopment results are exploratory and do not "
        "establish held-out geographic accuracy."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Compare geographic evidence pathways using shared inference"),
    )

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
        default="reports/benchmarks/ablation",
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

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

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

    print("Experiments: baseline, text_only, text_scripts, full_supported")

    configuration = ReasoningConfiguration()

    start = perf_counter()

    application = Application(
        enable_knowledge=True,
        enable_reasoning=False,
    )

    initialization_time = (perf_counter() - start) * 1000

    print(f"Application initialization: {initialization_time:.2f} ms")

    try:
        runner = AblationBenchmarkRunner(
            application=application,
            configuration=configuration,
            top_k=args.top_k,
        )

        report = runner.run(samples)

    finally:
        application.close()

    timestamp = datetime.now(timezone.utc)

    report["configuration"] = {
        "model": "geoclip_with_geographic_evidence_fusion",
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "split": args.split,
        "limit": args.limit,
        "timestamp": timestamp.isoformat(),
        "application_initialization_ms": initialization_time,
        "ocr_profile_environment": os.environ.get("GEOINFERENCE_OCR_PROFILE"),
        "fusion_scope": [
            "geographic_place_text",
            "writing_scripts",
            "internet_domains",
            "calling_codes",
        ],
        "score_type": "heuristic_log_score",
        "shared_inference": True,
        "evaluation_scope": "development_diagnostic",
    }

    output_directory = Path(args.output_dir)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = f"ablation_{args.split}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"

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
