import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    if report.get("report_schema_version") != 1:
        raise ValueError(f"Unsupported report schema: {path}")

    if report["failed_samples"]:
        raise ValueError(f"Report contains failed samples: {path}")

    if report["skipped_samples"]:
        raise ValueError(f"Report contains skipped samples: {path}")

    if not report["successful_samples"]:
        raise ValueError(f"Report contains no successful samples: {path}")

    return report


def comparison_signature(
    report: dict[str, Any],
) -> tuple:
    configuration = report["configuration"]

    return (
        configuration["annotations_sha256"],
        configuration["manifest_sha256"],
        configuration["top_k"],
        configuration["reasoning_configuration"],
        report["source_split"],
        report["evaluation_mode"],
        report["iou_threshold"],
        report["case_sensitive"],
        tuple(record["image_id"] for record in report["records"]),
    )


def validate_comparability(
    reports: list[dict[str, Any]],
) -> None:
    if not reports:
        raise ValueError("No reports supplied")

    reference = comparison_signature(reports[0])

    profiles = set()

    for report in reports:
        if comparison_signature(report) != reference:
            raise ValueError("Reports use different evaluation settings")

        profile = report["configuration"].get(
            "ocr_profile",
            "baseline",
        )

        if profile in profiles:
            raise ValueError(f"Duplicate OCR profile: {profile}")

        profiles.add(profile)


def extract_metrics(
    report: dict[str, Any],
) -> dict[str, Any]:
    metrics = report["metrics"]

    return {
        "profile": report["configuration"].get(
            "ocr_profile",
            "baseline",
        ),
        "detections": metrics["detection"]["total_predictions"],
        "matched": metrics["detection"]["matched_regions"],
        "detection_recall": metrics["detection"]["annotated_region_recall"],
        "conditional_cer": metrics["conditional_recognition"]["character_error_rate"],
        "end_to_end_cer": metrics["annotation_conditioned_recognition"][
            "character_error_rate"
        ],
        "exact_match": metrics["annotation_conditioned_recognition"][
            "exact_match_accuracy"
        ],
        "direct_retention": metrics["context_retention"]["recall"],
        "retrieved": metrics["retrieved_entities"]["matched_entities"],
        "accepted": metrics["accepted_entities"]["matched_entities"],
        "unmatched_accepted": metrics["accepted_entities"][
            "unmatched_predicted_entities"
        ],
        "runtime_seconds": (report["execution_time_ms"] / 1000),
    }


def percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def print_comparison(
    rows: list[dict[str, Any]],
) -> None:
    print("\n=== OCR PROFILE COMPARISON ===")

    print(
        f"{'Profile':<12}"
        f"{'OCR':>6}"
        f"{'Match':>7}"
        f"{'Recall':>10}"
        f"{'CER':>10}"
        f"{'E2E CER':>10}"
        f"{'Exact':>10}"
        f"{'Time(s)':>10}"
    )

    print("-" * 75)

    for row in rows:
        print(
            f"{row['profile']:<12}"
            f"{row['detections']:>6}"
            f"{row['matched']:>7}"
            f"{percentage(row['detection_recall']):>10}"
            f"{percentage(row['conditional_cer']):>10}"
            f"{percentage(row['end_to_end_cer']):>10}"
            f"{percentage(row['exact_match']):>10}"
            f"{row['runtime_seconds']:>10.2f}"
        )

    print("\n=== GEOGRAPHIC EVIDENCE COMPARISON ===")

    print(
        f"{'Profile':<12}"
        f"{'Retention':>12}"
        f"{'Retrieved':>12}"
        f"{'Accepted':>12}"
        f"{'Unmatched':>12}"
    )

    print("-" * 60)

    for row in rows:
        print(
            f"{row['profile']:<12}"
            f"{percentage(row['direct_retention']):>12}"
            f"{row['retrieved']:>12}"
            f"{row['accepted']:>12}"
            f"{row['unmatched_accepted']:>12}"
        )

    print(
        "\nUnmatched accepted entities are not necessarily "
        "false positives on incomplete annotations."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OCR benchmark profiles")

    parser.add_argument(
        "--reports",
        type=Path,
        nargs="+",
        required=True,
    )

    args = parser.parse_args()

    try:
        reports = [load_report(path) for path in args.reports]

        validate_comparability(reports)

        rows = [extract_metrics(report) for report in reports]

    except (ValueError, KeyError, OSError) as error:
        parser.exit(
            1,
            f"Comparison failed: {error}\n",
        )

    print_comparison(rows)


if __name__ == "__main__":
    main()
