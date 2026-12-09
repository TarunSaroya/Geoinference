import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.core.application_result import ApplicationResult
from src.core.geographic_candidate import GeographicCandidate
from src.core.prediction import GeographicPrediction
from src.evaluation.dataset import EvaluationSample
from src.evaluation.fusion_benchmark import (
    FUSION_STRENGTHS,
    FusionBenchmarkRunner,
    compare_errors,
    country_matches,
    summarize_configuration,
)
from src.knowledge.candidate_enricher import (
    CandidateEnrichmentResult,
    EnrichedCandidate,
)
from src.knowledge.geographic_profile import (
    GeographicLocation,
    GeographicProfile,
)
from src.knowledge.geographic_text_evidence import (
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "sample.jpg"
    path.touch()

    return EvaluationSample(
        image_id="sample_1",
        image_path=path,
        latitude=10.0,
        longitude=20.0,
        country="India",
        source="synthetic",
        source_id="1",
        split="development",
    )


@pytest.fixture
def application_result():
    candidates = (
        GeographicCandidate(
            latitude=30.0,
            longitude=20.0,
            score=0.8,
            rank=1,
            source="geoclip",
        ),
        GeographicCandidate(
            latitude=10.0,
            longitude=20.0,
            score=0.2,
            rank=2,
            source="geoclip",
        ),
    )

    prediction = GeographicPrediction(
        source="geoclip",
        candidates=candidates,
        execution_time_ms=10.0,
        model_loading_time_ms=0.0,
        device="cpu",
        model_version="test",
        score_type="gallery_softmax_uncalibrated",
    )

    enrichment = CandidateEnrichmentResult(
        candidates=(
            EnrichedCandidate(
                candidate=candidates[0],
                profile=GeographicProfile(
                    location=GeographicLocation(
                        latitude=30.0,
                        longitude=20.0,
                        country_code="EG",
                        country_name="Egypt",
                    )
                ),
            ),
            EnrichedCandidate(
                candidate=candidates[1],
                profile=GeographicProfile(
                    location=GeographicLocation(
                        latitude=10.0,
                        longitude=20.0,
                        country_code="IN",
                        country_name="India",
                    )
                ),
            ),
        ),
        execution_time_ms=1.0,
    )

    place = GeographicPlace(
        geonames_id=1,
        name="Example City",
        ascii_name="Example City",
        latitude=10.0,
        longitude=20.0,
        country_code="IN",
        feature_class="P",
        feature_code="PPL",
    )

    analysis = GeographicTextAnalysis(
        observations=(
            GeographicTextEvidence(
                evidence_index=0,
                original_text="Example City",
                ocr_confidence=0.99,
                matches=(
                    GeographicTextMatch(
                        matched_text="example city",
                        entity_type="populated_place",
                        places=(place,),
                    ),
                ),
                classification="possible_location_text",
            ),
        ),
        execution_time_ms=1.0,
    )

    return ApplicationResult(
        extractor_results=(),
        evidence=(),
        geographic_metas=(),
        geographic_prediction=prediction,
        execution_time_ms=20.0,
        candidate_enrichment=enrichment,
        geographic_text_analysis=analysis,
    )


@pytest.fixture
def application(monkeypatch, application_result):
    monkeypatch.setattr(
        "src.evaluation.fusion_benchmark.ImageLoader.load",
        lambda path: Mock(),
    )

    app = Mock()

    app.run.return_value = application_result

    return app


@pytest.fixture
def runner(application):
    return FusionBenchmarkRunner(
        application=application,
        top_k=2,
    )


@pytest.fixture
def report(runner, sample):
    return runner.run((sample,))


def test_default_strengths():
    assert FUSION_STRENGTHS == (
        0.0,
        0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
    )


def test_control_added_automatically(application):
    runner = FusionBenchmarkRunner(
        application=application,
        strengths=(1.0, 2.0),
    )

    assert runner.strengths == (0.0, 1.0, 2.0)


def test_strengths_sorted_and_deduplicated(application):
    runner = FusionBenchmarkRunner(
        application=application,
        strengths=(2.0, 1.0, 2.0, 0.0),
    )

    assert runner.strengths == (0.0, 1.0, 2.0)


@pytest.mark.parametrize(
    "strength",
    [-1.0, float("inf"), float("nan")],
)
def test_invalid_strength(application, strength):
    with pytest.raises(ValueError):
        FusionBenchmarkRunner(
            application=application,
            strengths=(strength,),
        )


def test_empty_strengths(application):
    with pytest.raises(ValueError):
        FusionBenchmarkRunner(
            application=application,
            strengths=(),
        )


@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_invalid_candidate_count(application, top_k):
    with pytest.raises(ValueError):
        FusionBenchmarkRunner(
            application=application,
            top_k=top_k,
        )


def test_empty_dataset(runner):
    with pytest.raises(ValueError):
        runner.run(())


def test_application_runs_once(
    runner,
    application,
    sample,
):
    runner.run((sample,))

    application.run.assert_called_once()


def test_all_configurations_evaluated(report):
    assert report["successful_samples"] == 1
    assert report["failed_samples"] == 0
    assert len(report["metrics"]) == 7

    assert len(report["records"][0]["configurations"]) == 7


def test_zero_strength_preserves_baseline(report):
    record = report["records"][0]

    baseline = record["baseline"]
    control = record["configurations"]["0.0"]

    assert baseline["candidate"] == control["candidate"]
    assert baseline["evaluation"] == control["evaluation"]
    assert not control["top_candidate_changed"]


def test_fusion_recovers_correct_candidate(report):
    configuration = report["records"][0]["configurations"]["1.0"]

    assert configuration["original_rank"] == 2
    assert configuration["reranked_rank"] == 1

    assert configuration["evaluation"]["top_1_error_km"] == 0.0


def test_original_prediction_unchanged(
    runner,
    sample,
    application_result,
):
    runner.run((sample,))

    candidates = application_result.geographic_prediction.candidates

    assert [candidate.rank for candidate in candidates] == [
        1,
        2,
    ]

    assert [candidate.score for candidate in candidates] == [
        0.8,
        0.2,
    ]


def test_oracle_preserved(report):
    record = report["records"][0]

    baseline_oracle = record["baseline"]["evaluation"]["best_candidate_error_km"]

    for configuration in record["configurations"].values():
        assert configuration["evaluation"]["best_candidate_error_km"] == baseline_oracle


def test_evaluation_uses_new_rank(report):
    evaluation = report["records"][0]["configurations"]["1.0"]["evaluation"]

    assert evaluation["best_candidate_rank"] == 1


def test_improved_prediction_count(report):
    metrics = report["metrics"]["1.0"]

    assert metrics["improved_predictions"] == 1
    assert metrics["degraded_predictions"] == 0
    assert metrics["unchanged_predictions"] == 0


def test_control_prediction_counts(report):
    metrics = report["metrics"]["0.0"]

    assert metrics["improved_predictions"] == 0
    assert metrics["degraded_predictions"] == 0
    assert metrics["unchanged_predictions"] == 1


def test_recovered_failure_count(report):
    changes = report["metrics"]["1.0"]["threshold_changes"][25]

    assert changes["recovered_failures"] == 1
    assert changes["introduced_failures"] == 0
    assert changes["net_recovered"] == 1


def test_introduced_failure_count(runner, sample):
    modified_sample = replace(
        sample,
        latitude=30.0,
        longitude=20.0,
        country="Egypt",
    )

    report = runner.run((modified_sample,))

    metrics = report["metrics"]["1.0"]

    assert metrics["degraded_predictions"] == 1

    changes = metrics["threshold_changes"][25]

    assert changes["introduced_failures"] == 1
    assert changes["recovered_failures"] == 0
    assert changes["net_recovered"] == -1


def test_country_accuracy(report):
    metrics = report["metrics"]["1.0"]

    assert metrics["baseline_country_accuracy"] == 0.0
    assert metrics["country_accuracy"] == 1.0


def test_evidence_coverage(report):
    coverage = report["evidence_coverage"]

    assert coverage["matched_images"] == 1
    assert coverage["usable_support_images"] == 1
    assert coverage["matched_fraction"] == 1.0
    assert coverage["usable_support_fraction"] == 1.0


def test_conditional_metrics(report):
    conditional = report["metrics"]["1.0"]["conditional_metrics"]

    assert conditional["sample_count"] == 1

    assert conditional["fused"]["mean_error_km"] == 0.0

    assert conditional["baseline"]["mean_error_km"] > 0.0


def test_no_text_evidence(
    runner,
    application,
    application_result,
    sample,
):
    application.run.return_value = replace(
        application_result,
        geographic_text_analysis=GeographicTextAnalysis(
            observations=(),
            execution_time_ms=1.0,
        ),
    )

    report = runner.run((sample,))

    assert report["successful_samples"] == 1

    assert report["evidence_coverage"]["usable_support_images"] == 0

    for metrics in report["metrics"].values():
        assert metrics["top_candidate_changes"] == 0
        assert metrics["conditional_metrics"] is None


def test_missing_knowledge(
    runner,
    application,
    application_result,
    sample,
):
    application.run.return_value = replace(
        application_result,
        candidate_enrichment=None,
    )

    report = runner.run((sample,))

    assert report["successful_samples"] == 0
    assert report["failed_samples"] == 1
    assert report["baseline_metrics"] is None


def test_failed_image_recorded(
    runner,
    application,
    sample,
):
    application.run.side_effect = RuntimeError("Synthetic failure")

    report = runner.run((sample,))

    assert report["failed_samples"] == 1
    assert report["successful_samples"] == 0

    assert report["failures"][0]["error_type"] == "RuntimeError"

    assert all(metrics is None for metrics in report["metrics"].values())


def test_partial_dataset_failure(
    runner,
    application,
    application_result,
    sample,
):
    second = replace(
        sample,
        image_id="sample_2",
        source_id="2",
    )

    application.run.side_effect = [
        RuntimeError("Synthetic failure"),
        application_result,
    ]

    report = runner.run((sample, second))

    assert report["total_samples"] == 2
    assert report["successful_samples"] == 1
    assert report["failed_samples"] == 1

    for summary in report["metrics"].values():
        assert summary["metrics"]["sample_count"] == 1


def test_warm_runtime(report):
    runtime = report["runtime"]

    assert runtime["warm_sample_count"] == 1
    assert runtime["mean_warm_pipeline_ms"] == 20.0


def test_cold_runtime_excluded(
    runner,
    application,
    application_result,
    sample,
):
    application.run.return_value = replace(
        application_result,
        knowledge_loading_time_ms=5.0,
    )

    report = runner.run((sample,))

    assert report["runtime"]["warm_sample_count"] == 0

    assert report["runtime"]["mean_warm_pipeline_ms"] is None


def test_report_json_serializable(report):
    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored["successful_samples"] == 1


def test_empty_summary():
    assert summarize_configuration([], 1.0) is None


@pytest.mark.parametrize(
    "actual,code,name,expected",
    [
        ("India", "IN", "India", True),
        ("india", "IN", "India", True),
        ("IN", "IN", "India", True),
        (" in ", "IN", "India", True),
        ("Brazil", "IN", "India", False),
        ("India", None, None, False),
        ("", None, None, False),
    ],
)
def test_country_matching(
    actual,
    code,
    name,
    expected,
):
    assert (
        country_matches(
            actual,
            code,
            name,
        )
        is expected
    )


@pytest.mark.parametrize(
    "baseline,fused,expected",
    [
        (100.0, 50.0, "improved"),
        (50.0, 100.0, "degraded"),
        (100.0, 100.0, "unchanged"),
        (100.0, 100.00000001, "unchanged"),
    ],
)
def test_error_comparison(
    baseline,
    fused,
    expected,
):
    assert (
        compare_errors(
            baseline,
            fused,
        )
        == expected
    )
