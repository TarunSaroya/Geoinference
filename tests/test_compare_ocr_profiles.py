import json
from copy import deepcopy

import pytest

from scripts.compare_ocr_profiles import (
    comparison_signature,
    extract_metrics,
    load_report,
    percentage,
    validate_comparability,
)


@pytest.fixture
def baseline_report():
    return {
        "report_schema_version": 1,
        "source_split": "development",
        "evaluation_mode": "diagnostic",
        "iou_threshold": 0.5,
        "case_sensitive": True,
        "successful_samples": 1,
        "failed_samples": 0,
        "skipped_samples": 0,
        "execution_time_ms": 2000,
        "configuration": {
            "ocr_profile": "baseline",
            "annotations_sha256": "annotation_hash",
            "manifest_sha256": "manifest_hash",
            "top_k": 100,
            "reasoning_configuration": {
                "minimum_reliability": 0.05,
            },
        },
        "records": [
            {
                "image_id": "example_image",
            },
        ],
        "metrics": {
            "detection": {
                "total_predictions": 10,
                "matched_regions": 5,
                "annotated_region_recall": 0.5,
            },
            "conditional_recognition": {
                "character_error_rate": 0.2,
            },
            "annotation_conditioned_recognition": {
                "character_error_rate": 0.4,
                "exact_match_accuracy": 0.3,
            },
            "context_retention": {
                "recall": 0.5,
            },
            "retrieved_entities": {
                "matched_entities": 2,
            },
            "accepted_entities": {
                "matched_entities": 1,
                "unmatched_predicted_entities": 3,
            },
        },
    }


def test_comparable_profiles(baseline_report):
    enhanced = deepcopy(baseline_report)
    enhanced["configuration"]["ocr_profile"] = "enhanced"

    validate_comparability([baseline_report, enhanced])


def test_duplicate_profile_rejected(baseline_report):
    with pytest.raises(ValueError, match="Duplicate"):
        validate_comparability([baseline_report, deepcopy(baseline_report)])


def test_empty_reports_rejected():
    with pytest.raises(ValueError):
        validate_comparability([])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("annotations_sha256", "different"),
        ("manifest_sha256", "different"),
        ("top_k", 20),
        (
            "reasoning_configuration",
            {"minimum_reliability": 0.1},
        ),
    ],
)
def test_configuration_mismatch(
    baseline_report,
    key,
    value,
):
    enhanced = deepcopy(baseline_report)

    enhanced["configuration"]["ocr_profile"] = "enhanced"
    enhanced["configuration"][key] = value

    with pytest.raises(ValueError, match="different"):
        validate_comparability([baseline_report, enhanced])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("source_split", "test"),
        ("evaluation_mode", "formal"),
        ("iou_threshold", 0.75),
        ("case_sensitive", False),
        ("records", [{"image_id": "different_image"}]),
    ],
)
def test_evaluation_mismatch(
    baseline_report,
    key,
    value,
):
    enhanced = deepcopy(baseline_report)

    enhanced["configuration"]["ocr_profile"] = "enhanced"
    enhanced[key] = value

    with pytest.raises(ValueError, match="different"):
        validate_comparability([baseline_report, enhanced])


def test_profile_not_part_of_comparison_signature(
    baseline_report,
):
    enhanced = deepcopy(baseline_report)
    enhanced["configuration"]["ocr_profile"] = "enhanced"

    assert comparison_signature(baseline_report) == comparison_signature(enhanced)


def test_extract_metrics(baseline_report):
    metrics = extract_metrics(baseline_report)

    assert metrics["profile"] == "baseline"
    assert metrics["detections"] == 10
    assert metrics["matched"] == 5
    assert metrics["detection_recall"] == 0.5
    assert metrics["conditional_cer"] == 0.2
    assert metrics["end_to_end_cer"] == 0.4
    assert metrics["exact_match"] == 0.3
    assert metrics["retrieved"] == 2
    assert metrics["accepted"] == 1
    assert metrics["unmatched_accepted"] == 3
    assert metrics["runtime_seconds"] == 2.0


def test_legacy_report_profile(baseline_report):
    del baseline_report["configuration"]["ocr_profile"]

    assert extract_metrics(baseline_report)["profile"] == "baseline"


def test_load_valid_report(tmp_path, baseline_report):
    path = tmp_path / "report.json"

    path.write_text(
        json.dumps(baseline_report),
        encoding="utf-8",
    )

    assert load_report(path) == baseline_report


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("report_schema_version", 999),
        ("failed_samples", 1),
        ("skipped_samples", 1),
        ("successful_samples", 0),
    ],
)
def test_invalid_report_rejected(
    tmp_path,
    baseline_report,
    key,
    value,
):
    baseline_report[key] = value

    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps(baseline_report),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_report(path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "N/A"),
        (0.0, "0.00%"),
        (0.5, "50.00%"),
        (1.0, "100.00%"),
        (1.5, "150.00%"),
    ],
)
def test_percentage(value, expected):
    assert percentage(value) == expected
