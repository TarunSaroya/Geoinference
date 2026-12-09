import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.evaluation.ablation_benchmark import (
    COMPARISON_PAIRS,
    EXPERIMENT_IDS,
    AblationBenchmarkRunner,
    summarize_comparison,
    summarize_contributions,
    summarize_experiment,
    validate_records,
)
from src.evaluation.ablation_runner import AblationRunner
from tests.test_ablation_runner import make_application_result
from tests.test_attribute_integration import (
    make_script,
    make_text,
)

pytest_plugins = ("tests.test_fusion_benchmark",)


@pytest.fixture
def application(
    monkeypatch,
    application_result,
):
    monkeypatch.setattr(
        "src.evaluation.ablation_benchmark.ImageLoader.load",
        lambda path: Mock(),
    )

    app = Mock()

    app.run.return_value = application_result

    return app


@pytest.fixture
def runner(application):
    return AblationBenchmarkRunner(
        application=application,
        top_k=2,
    )


@pytest.fixture
def report(runner, sample):
    return runner.run((sample,))


def test_experiment_ids():
    assert EXPERIMENT_IDS == (
        "baseline",
        "text_only",
        "text_scripts",
        "full_supported",
    )


def test_comparison_pairs():
    assert len(COMPARISON_PAIRS) == 5

    assert (
        "text_only",
        "text_scripts",
    ) in COMPARISON_PAIRS

    assert (
        "text_scripts",
        "full_supported",
    ) in COMPARISON_PAIRS


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        101,
        1.5,
        True,
    ],
)
def test_invalid_top_k(
    application,
    top_k,
):
    with pytest.raises(ValueError):
        AblationBenchmarkRunner(
            application=application,
            top_k=top_k,
        )


def test_single_shared_inference(
    runner,
    application,
    sample,
):
    runner.run((sample,))

    assert application.run.call_count == 1

    assert application.run.call_args.kwargs["top_k"] == 2


def test_all_experiments_present(report):
    assert report["successful_samples"] == 1

    assert tuple(report["records"][0]["experiments"]) == EXPERIMENT_IDS


def test_report_sample_accounting(report):
    assert report["total_samples"] == 1
    assert report["successful_samples"] == 1
    assert report["failed_samples"] == 0
    assert report["failures"] == []


def test_report_configuration(report):
    assert report["schema_version"] == 1
    assert report["candidate_count"] == 2
    assert report["fusion_strength"] == 1.0

    assert len(report["experiment_configurations"]) == 4


def test_baseline_preserves_original_rank(report):
    baseline = report["records"][0]["experiments"]["baseline"]

    assert baseline["original_rank"] == 1
    assert baseline["reranked_rank"] == 1
    assert baseline["evidence_support"] == 0.0
    assert not baseline["top_candidate_changed"]


def test_text_fusion_improves_synthetic_prediction(
    report,
):
    experiments = report["records"][0]["experiments"]

    assert experiments["baseline"]["original_rank"] == 1
    assert experiments["text_only"]["original_rank"] == 2

    assert experiments["text_only"]["evaluation"]["top_1_error_km"] == pytest.approx(
        0.0
    )


def test_no_attribute_clues_preserve_text_result(
    report,
):
    experiments = report["records"][0]["experiments"]

    reference = experiments["text_only"]

    for experiment_id in (
        "text_scripts",
        "full_supported",
    ):
        experiment = experiments[experiment_id]

        assert experiment["evaluation"] == reference["evaluation"]

        assert experiment["attribute_support"] == 0.0


def test_oracle_preserved(report):
    experiments = report["records"][0]["experiments"]

    oracle_errors = {
        experiment["evaluation"]["best_candidate_error_km"]
        for experiment in experiments.values()
    }

    assert len(oracle_errors) == 1


def test_score_accounting(report):
    experiments = report["records"][0]["experiments"]

    for experiment in experiments.values():
        assert experiment["evidence_support"] == pytest.approx(
            experiment["text_support"] + experiment["attribute_support"]
        )

        assert experiment["fused_score"] == pytest.approx(
            experiment["baseline_log_score"] + experiment["evidence_support"]
        )


def test_country_accuracy(report):
    metrics = report["metrics"]

    assert metrics["baseline"]["country_accuracy"] == 0.0

    assert metrics["text_only"]["country_accuracy"] == 1.0


def test_top_k_recall(report):
    for summary in report["metrics"].values():
        assert tuple(summary["top_k_recall"]) == (1,)


def test_baseline_comparison(report):
    comparison = report["comparisons"]["baseline_vs_text_only"]

    assert comparison["comparison"]["improved_predictions"] == 1

    assert comparison["top_candidate_changes"] == 1

    assert len(comparison["changed_images"]) == 1


def test_incremental_comparison(report):
    comparison = report["comparisons"]["text_only_vs_text_scripts"]

    assert comparison["comparison"]["unchanged_predictions"] == 1

    assert comparison["top_candidate_changes"] == 0


def test_no_conditional_attribute_comparison(report):
    comparison = report["comparisons"]["baseline_vs_full_supported"]

    assert comparison["conditional_attribute_comparison"] is None


def test_text_coverage(report):
    coverage = report["metrics"]["text_only"]["evidence_coverage"]

    assert coverage["usable_text_images"] == 1
    assert coverage["usable_text_fraction"] == 1.0
    assert coverage["usable_attribute_images"] == 0


def test_baseline_coverage(report):
    coverage = report["metrics"]["baseline"]["evidence_coverage"]

    assert coverage["usable_support_images"] == 0
    assert coverage["usable_support_fraction"] == 0.0


def test_script_contribution_diagnostics():
    result = AblationRunner().run(
        make_application_result(
            observations=(make_script(),),
        )
    )

    reasoning = result.get_run("text_scripts").reasoning_result

    diagnostic = summarize_contributions(reasoning)

    assert diagnostic["eligible_attribute_clue_count"] == 1
    assert diagnostic["compatible_attribute_clue_count"] == 1
    assert diagnostic["applied_attribute_clue_count"] == 1

    assert diagnostic["has_usable_attribute_support"]

    assert diagnostic["maximum_attribute_support"] == pytest.approx(0.225)


def test_identifier_contribution_diagnostics():
    result = AblationRunner().run(
        make_application_result(
            observations=(make_text("www.example.in"),),
        )
    )

    reasoning = result.get_run("full_supported").reasoning_result

    diagnostic = summarize_contributions(reasoning)

    assert diagnostic["eligible_attribute_clue_count"] == 1

    assert diagnostic["has_usable_attribute_support"]

    assert diagnostic["maximum_attribute_support"] == pytest.approx(0.45)


def test_clue_counts_not_multiplied_by_candidates():
    result = AblationRunner().run(
        make_application_result(
            observations=(make_script(),),
        )
    )

    reasoning = result.get_run("full_supported").reasoning_result

    diagnostic = summarize_contributions(reasoning)

    assert diagnostic["eligible_attribute_clue_count"] == 1

    assert diagnostic["attribute_candidate_contribution_counts"]["writing_scripts"] == 2


def test_runtime_statistics(report):
    runtime = report["runtime"]

    assert runtime["mean_shared_pipeline_ms"] == 20.0

    assert runtime["warm_sample_count"] == 1

    assert runtime["mean_warm_pipeline_ms"] == 20.0

    assert runtime["mean_total_ablation_reasoning_ms"] >= 0.0


def test_duplicate_dataset_ids_rejected(
    runner,
    sample,
):
    with pytest.raises(
        ValueError,
        match="Duplicate dataset",
    ):
        runner.run((sample, sample))


def test_empty_dataset_rejected(runner):
    with pytest.raises(ValueError):
        runner.run(())


def test_unexpected_candidate_count(
    application,
    sample,
):
    runner = AblationBenchmarkRunner(
        application=application,
        top_k=3,
    )

    report = runner.run((sample,))

    assert report["successful_samples"] == 0
    assert report["failed_samples"] == 1

    assert report["records"] == []


def test_application_failure_recorded(
    runner,
    application,
    sample,
):
    application.run.side_effect = RuntimeError("Synthetic inference failure")

    report = runner.run((sample,))

    assert report["successful_samples"] == 0
    assert report["failed_samples"] == 1

    assert report["failures"][0]["error_type"] == "RuntimeError"

    assert all(summary is None for summary in report["metrics"].values())


def test_partial_dataset_failure(
    runner,
    application,
    application_result,
    sample,
):
    second_sample = replace(
        sample,
        image_id="sample_2",
    )

    application.run.side_effect = [
        application_result,
        RuntimeError("Synthetic failure"),
    ]

    report = runner.run((sample, second_sample))

    assert report["total_samples"] == 2
    assert report["successful_samples"] == 1
    assert report["failed_samples"] == 1

    for summary in report["metrics"].values():
        assert summary["sample_count"] == 1


def test_failed_ablation_excludes_entire_image(
    runner,
    sample,
    monkeypatch,
):
    def fail(result):
        raise RuntimeError("Synthetic ablation failure")

    monkeypatch.setattr(
        runner.ablation_runner,
        "run",
        fail,
    )

    report = runner.run((sample,))

    assert report["successful_samples"] == 0
    assert report["failed_samples"] == 1

    assert report["records"] == []


def test_incomplete_experiment_record_rejected(
    report,
):
    record = report["records"][0]

    del record["experiments"]["full_supported"]

    with pytest.raises(
        ValueError,
        match="Incomplete experiments",
    ):
        validate_records([record])


def test_duplicate_record_ids_rejected(report):
    record = report["records"][0]

    with pytest.raises(
        ValueError,
        match="Duplicate benchmark",
    ):
        validate_records([record, record])


def test_empty_experiment_summary():
    assert (
        summarize_experiment(
            [],
            "baseline",
        )
        is None
    )


def test_empty_comparison_summary():
    assert (
        summarize_comparison(
            [],
            "baseline",
            "text_only",
        )
        is None
    )


def test_unknown_experiment_summary():
    with pytest.raises(ValueError):
        summarize_experiment(
            [],
            "unknown",
        )


def test_unknown_comparison_reference():
    with pytest.raises(ValueError):
        summarize_comparison(
            [],
            "unknown",
            "text_only",
        )


def test_unknown_comparison_experiment():
    with pytest.raises(ValueError):
        summarize_comparison(
            [],
            "baseline",
            "unknown",
        )


def test_report_json_serializable(report):
    restored = json.loads(
        json.dumps(
            report,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    assert restored["successful_samples"] == 1

    assert len(restored["metrics"]) == 4

    assert len(restored["comparisons"]) == 5
