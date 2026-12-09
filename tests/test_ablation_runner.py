from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.evaluation.ablation import ABLATION_CONFIGURATIONS
from src.evaluation.ablation_runner import (
    AblationRunner,
    AblationRunResult,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.observation import GeographicObservationSet
from tests.test_attribute_integration import (
    make_analysis,
    make_enrichment,
    make_script,
    make_text,
)


def make_application_result(
    observations=(),
):
    enrichment = make_enrichment()

    prediction = SimpleNamespace(
        candidates=tuple(item.candidate for item in enrichment.candidates),
    )

    return SimpleNamespace(
        geographic_prediction=prediction,
        candidate_enrichment=enrichment,
        geographic_text_analysis=make_analysis(),
        geographic_observations=GeographicObservationSet(
            observations=tuple(observations),
        ),
    )


def test_default_runner():
    runner = AblationRunner()

    assert runner.experiments == ABLATION_CONFIGURATIONS


def test_all_experiments_executed():
    result = AblationRunner().run(make_application_result())

    assert result.experiment_count == 4
    assert result.candidate_count == 2

    assert tuple(run.experiment_id for run in result.runs) == (
        "baseline",
        "text_only",
        "text_scripts",
        "full_supported",
    )


def test_no_evidence_preserves_all_rankings():
    result = AblationRunner().run(make_application_result())

    for run in result.runs:
        assert tuple(
            hypothesis.original_rank for hypothesis in run.reasoning_result.hypotheses
        ) == (1, 2)

        assert all(
            hypothesis.evidence_support == 0.0
            for hypothesis in run.reasoning_result.hypotheses
        )


def test_script_ablation():
    result = AblationRunner().run(
        make_application_result(
            observations=(make_script(),),
        )
    )

    expected_top_ranks = {
        "baseline": 1,
        "text_only": 1,
        "text_scripts": 2,
        "full_supported": 2,
    }

    for run in result.runs:
        assert (
            run.reasoning_result.best_hypothesis.original_rank
            == expected_top_ranks[run.experiment_id]
        )


def test_identifier_ablation():
    result = AblationRunner().run(
        make_application_result(
            observations=(make_text("www.example.in"),),
        )
    )

    expected_top_ranks = {
        "baseline": 1,
        "text_only": 1,
        "text_scripts": 1,
        "full_supported": 2,
    }

    for run in result.runs:
        assert (
            run.reasoning_result.best_hypothesis.original_rank
            == expected_top_ranks[run.experiment_id]
        )


def test_combined_ablation_support():
    result = AblationRunner().run(
        make_application_result(
            observations=(
                make_script(),
                make_text("www.example.in"),
                make_text(
                    "Tel: +91 9876543210",
                    index=2,
                ),
            ),
        )
    )

    expected_support = {
        "baseline": 0.0,
        "text_only": 0.0,
        "text_scripts": 0.225,
        "full_supported": 1.035,
    }

    for run in result.runs:
        assert run.reasoning_result.best_hypothesis.attribute_support == pytest.approx(
            expected_support[run.experiment_id]
        )


def test_candidate_identity_preserved():
    application_result = make_application_result(
        observations=(make_script(),),
    )

    result = AblationRunner().run(application_result)

    original_candidates = {
        candidate.rank: candidate
        for candidate in (application_result.geographic_prediction.candidates)
    }

    for run in result.runs:
        assert {
            hypothesis.original_rank: hypothesis.candidate
            for hypothesis in run.reasoning_result.hypotheses
        } == original_candidates


def test_observations_remain_unchanged():
    application_result = make_application_result(
        observations=(make_script(),),
    )

    original_observations = application_result.geographic_observations

    AblationRunner().run(application_result)

    assert application_result.geographic_observations is original_observations

    assert original_observations.eligible_count == 0


def test_fixed_fusion_strength():
    result = AblationRunner().run(make_application_result())

    for run in result.runs:
        assert run.reasoning_result.fusion_strength == 1.0


def test_base_configuration_preserved():
    runner = AblationRunner(
        base_configuration=ReasoningConfiguration(
            locality_decay_km=150.0,
            locality_weight=3.0,
        ),
    )

    result = runner.run(make_application_result())

    for run in result.runs:
        configuration = run.reasoning_result.configuration

        assert configuration.locality_decay_km == 150.0
        assert configuration.locality_weight == 3.0


def test_configuration_switches():
    result = AblationRunner().run(make_application_result())

    for run in result.runs:
        configuration = run.reasoning_result.configuration
        experiment = run.experiment

        assert configuration.enable_geographic_text == experiment.enable_geographic_text

        assert configuration.enable_scripts == experiment.enable_scripts

        assert configuration.enable_identifiers == experiment.enable_identifiers


def test_get_run():
    result = AblationRunner().run(make_application_result())

    assert result.get_run("baseline") == result.runs[0]


def test_unknown_experiment():
    result = AblationRunner().run(make_application_result())

    with pytest.raises(KeyError):
        result.get_run("unknown")


def test_reasoning_runtime():
    result = AblationRunner().run(make_application_result())

    assert result.total_reasoning_time_ms >= 0.0

    assert result.total_reasoning_time_ms == pytest.approx(
        sum(run.reasoning_result.execution_time_ms for run in result.runs)
    )


def test_empty_experiments_rejected():
    with pytest.raises(ValueError):
        AblationRunner(experiments=())


def test_duplicate_experiments_rejected():
    with pytest.raises(ValueError):
        AblationRunner(
            experiments=(
                ABLATION_CONFIGURATIONS[0],
                ABLATION_CONFIGURATIONS[0],
            ),
        )


def test_custom_experiment_subset():
    runner = AblationRunner(
        experiments=(
            ABLATION_CONFIGURATIONS[0],
            ABLATION_CONFIGURATIONS[3],
        ),
    )

    result = runner.run(make_application_result())

    assert result.experiment_count == 2

    assert tuple(run.experiment_id for run in result.runs) == (
        "baseline",
        "full_supported",
    )


def test_missing_enrichment_rejected():
    application_result = make_application_result()
    application_result.candidate_enrichment = None

    with pytest.raises(
        ValueError,
        match="Candidate enrichment",
    ):
        AblationRunner().run(application_result)


def test_missing_text_analysis_rejected():
    application_result = make_application_result()
    application_result.geographic_text_analysis = None

    with pytest.raises(
        ValueError,
        match="Geographic text analysis",
    ):
        AblationRunner().run(application_result)


def test_empty_candidate_pool_rejected():
    application_result = make_application_result()
    application_result.geographic_prediction.candidates = ()

    with pytest.raises(
        ValueError,
        match="Original candidate pool",
    ):
        AblationRunner().run(application_result)


def test_invalid_original_ranking_rejected():
    application_result = make_application_result()

    candidates = application_result.geographic_prediction.candidates

    application_result.geographic_prediction.candidates = (
        candidates[1],
        candidates[0],
    )

    with pytest.raises(
        ValueError,
        match="sequential ranks",
    ):
        AblationRunner().run(application_result)


def test_changed_enriched_candidate_rejected():
    application_result = make_application_result()

    enrichment = application_result.candidate_enrichment

    first = enrichment.candidates[0]

    modified = replace(
        first,
        candidate=replace(
            first.candidate,
            latitude=21.0,
        ),
    )

    application_result.candidate_enrichment = replace(
        enrichment,
        candidates=(
            modified,
            enrichment.candidates[1],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Enrichment changed",
    ):
        AblationRunner().run(application_result)


def test_missing_enriched_candidate_rejected():
    application_result = make_application_result()

    enrichment = application_result.candidate_enrichment

    application_result.candidate_enrichment = replace(
        enrichment,
        candidates=enrichment.candidates[:1],
    )

    with pytest.raises(
        ValueError,
        match="Enrichment changed",
    ):
        AblationRunner().run(application_result)


def test_invalid_result_candidate_count():
    result = AblationRunner().run(make_application_result())

    with pytest.raises(ValueError):
        replace(result, candidate_count=0)


def test_inconsistent_result_candidate_count():
    result = AblationRunner().run(make_application_result())

    with pytest.raises(ValueError):
        replace(result, candidate_count=3)


def test_empty_result_rejected():
    with pytest.raises(ValueError):
        AblationRunResult(
            runs=(),
            candidate_count=2,
        )


def test_duplicate_result_runs_rejected():
    result = AblationRunner().run(make_application_result())

    with pytest.raises(ValueError):
        replace(
            result,
            runs=(
                result.runs[0],
                result.runs[0],
            ),
        )


def test_repeated_execution_consistent():
    runner = AblationRunner()

    application_result = make_application_result(
        observations=(make_script(),),
    )

    first = runner.run(application_result)
    second = runner.run(application_result)

    for first_run, second_run in zip(
        first.runs,
        second.runs,
        strict=True,
    ):
        assert first_run.experiment == second_run.experiment

        assert (
            first_run.reasoning_result.hypotheses
            == second_run.reasoning_result.hypotheses
        )
