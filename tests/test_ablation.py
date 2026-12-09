import json
from dataclasses import asdict, replace

import pytest

from src.evaluation.ablation import (
    ABLATION_CONFIGURATIONS,
    ABLATION_FUSION_STRENGTH,
    AblationConfiguration,
    calculate_top_k_recall,
    compare_evaluations,
    validate_image_evaluation,
)
from src.evaluation.metrics import (
    DISTANCE_THRESHOLDS_KM,
    ImageEvaluation,
)
from src.reasoning.configuration import ReasoningConfiguration


def make_evaluation(
    errors: tuple[float, ...],
) -> ImageEvaluation:
    best_error = min(errors)

    return ImageEvaluation(
        top_1_error_km=errors[0],
        best_candidate_error_km=best_error,
        best_candidate_rank=errors.index(best_error) + 1,
        candidate_errors_km=errors,
    )


def test_default_experiment_count():
    assert len(ABLATION_CONFIGURATIONS) == 4


def test_experiment_ids():
    assert tuple(item.experiment_id for item in ABLATION_CONFIGURATIONS) == (
        "baseline",
        "text_only",
        "text_scripts",
        "full_supported",
    )


def test_unique_experiment_ids():
    identifiers = [item.experiment_id for item in ABLATION_CONFIGURATIONS]

    assert len(identifiers) == len(set(identifiers))


def test_fixed_fusion_strength():
    assert ABLATION_FUSION_STRENGTH == 1.0


@pytest.mark.parametrize(
    "index,expected",
    [
        (0, (False, False, False)),
        (1, (True, False, False)),
        (2, (True, True, False)),
        (3, (True, True, True)),
    ],
)
def test_experiment_switches(index, expected):
    experiment = ABLATION_CONFIGURATIONS[index]

    configuration = experiment.build_reasoning_configuration()

    assert (
        configuration.enable_geographic_text,
        configuration.enable_scripts,
        configuration.enable_identifiers,
    ) == expected


def test_base_configuration_preserved():
    base = ReasoningConfiguration(
        locality_decay_km=150.0,
        locality_weight=3.0,
    )

    configuration = ABLATION_CONFIGURATIONS[0].build_reasoning_configuration(base)

    assert configuration.locality_decay_km == 150.0
    assert configuration.locality_weight == 3.0

    assert not configuration.enable_geographic_text
    assert not configuration.enable_scripts
    assert not configuration.enable_identifiers

    assert base.enable_geographic_text
    assert base.enable_scripts
    assert base.enable_identifiers


@pytest.mark.parametrize(
    "field",
    [
        "experiment_id",
        "description",
    ],
)
def test_empty_experiment_metadata(field):
    with pytest.raises(ValueError):
        replace(
            ABLATION_CONFIGURATIONS[0],
            **{field: " "},
        )


@pytest.mark.parametrize(
    "field",
    [
        "enable_geographic_text",
        "enable_scripts",
        "enable_identifiers",
    ],
)
def test_invalid_experiment_switch(field):
    with pytest.raises(ValueError):
        replace(
            ABLATION_CONFIGURATIONS[0],
            **{field: 1},
        )


def test_custom_experiment():
    experiment = AblationConfiguration(
        experiment_id="scripts_only",
        description="Isolated writing script evaluation",
        enable_geographic_text=False,
        enable_scripts=True,
        enable_identifiers=False,
    )

    configuration = experiment.build_reasoning_configuration()

    assert not configuration.enable_geographic_text
    assert configuration.enable_scripts
    assert not configuration.enable_identifiers


def test_valid_image_evaluation():
    evaluation = make_evaluation((100.0, 25.0, 50.0))

    validate_image_evaluation(evaluation)


def test_empty_candidate_errors():
    evaluation = ImageEvaluation(
        top_1_error_km=0.0,
        best_candidate_error_km=0.0,
        best_candidate_rank=1,
        candidate_errors_km=(),
    )

    with pytest.raises(ValueError):
        validate_image_evaluation(evaluation)


@pytest.mark.parametrize(
    "error",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_candidate_error(error):
    evaluation = ImageEvaluation(
        top_1_error_km=error,
        best_candidate_error_km=error,
        best_candidate_rank=1,
        candidate_errors_km=(error,),
    )

    with pytest.raises(ValueError):
        validate_image_evaluation(evaluation)


def test_inconsistent_top_1_error():
    evaluation = replace(
        make_evaluation((100.0, 20.0)),
        top_1_error_km=50.0,
    )

    with pytest.raises(ValueError):
        validate_image_evaluation(evaluation)


def test_inconsistent_oracle_error():
    evaluation = replace(
        make_evaluation((100.0, 20.0)),
        best_candidate_error_km=10.0,
    )

    with pytest.raises(ValueError):
        validate_image_evaluation(evaluation)


def test_inconsistent_best_candidate_rank():
    evaluation = replace(
        make_evaluation((100.0, 20.0)),
        best_candidate_rank=1,
    )

    with pytest.raises(ValueError):
        validate_image_evaluation(evaluation)


def test_equal_candidate_errors():
    evaluation = make_evaluation((10.0, 10.0, 100.0))

    assert evaluation.best_candidate_rank == 1

    validate_image_evaluation(evaluation)


def test_top_k_recall():
    evaluations = [
        make_evaluation((500.0, 100.0, 50.0, 30.0, 10.0)),
        make_evaluation((10.0, 100.0, 200.0, 300.0, 400.0)),
    ]

    recall = calculate_top_k_recall(evaluations)

    assert recall[1][25] == 0.5
    assert recall[5][25] == 1.0


def test_top_k_thresholds():
    recall = calculate_top_k_recall([make_evaluation((10.0, 100.0))])

    assert tuple(recall[1]) == DISTANCE_THRESHOLDS_KM


def test_exact_threshold_included():
    recall = calculate_top_k_recall([make_evaluation((25.0, 100.0))])

    assert recall[1][25] == 1.0
    assert recall[1][1] == 0.0


def test_unavailable_candidate_counts_omitted():
    recall = calculate_top_k_recall([make_evaluation((10.0, 20.0))])

    assert tuple(recall) == (1,)


def test_custom_candidate_counts():
    recall = calculate_top_k_recall(
        [make_evaluation((100.0, 20.0, 5.0))],
        candidate_counts=(1, 2, 3),
    )

    assert recall[1][25] == 0.0
    assert recall[2][25] == 1.0
    assert recall[3][25] == 1.0


def test_candidate_counts_sorted_and_deduplicated():
    recall = calculate_top_k_recall(
        [make_evaluation((100.0, 20.0, 5.0))],
        candidate_counts=(3, 1, 3, 2),
    )

    assert tuple(recall) == (1, 2, 3)


@pytest.mark.parametrize(
    "counts",
    [
        (),
        (0,),
        (-1,),
        (1.5,),
        (True,),
    ],
)
def test_invalid_candidate_counts(counts):
    with pytest.raises(ValueError):
        calculate_top_k_recall(
            [make_evaluation((10.0, 20.0))],
            candidate_counts=counts,
        )


def test_no_available_requested_counts():
    with pytest.raises(ValueError):
        calculate_top_k_recall(
            [make_evaluation((10.0, 20.0))],
            candidate_counts=(5, 20),
        )


def test_empty_recall_dataset():
    with pytest.raises(ValueError):
        calculate_top_k_recall([])


def test_inconsistent_candidate_pool_sizes():
    with pytest.raises(ValueError):
        calculate_top_k_recall(
            [
                make_evaluation((10.0, 20.0)),
                make_evaluation((10.0,)),
            ]
        )


def test_recall_monotonicity():
    evaluations = [make_evaluation(tuple(float(100 - index) for index in range(100)))]

    recall = calculate_top_k_recall(evaluations)

    for threshold in DISTANCE_THRESHOLDS_KM:
        values = [recall[count][threshold] for count in (1, 5, 20, 100)]

        assert values == sorted(values)


def test_improved_prediction():
    comparison = compare_evaluations(
        [make_evaluation((100.0, 10.0))],
        [make_evaluation((10.0, 100.0))],
    )

    assert comparison.sample_count == 1
    assert comparison.improved_predictions == 1
    assert comparison.degraded_predictions == 0
    assert comparison.unchanged_predictions == 0

    assert comparison.mean_error_reduction_km == 90.0

    assert comparison.mean_error_reduction_fraction == pytest.approx(0.9)


def test_degraded_prediction():
    comparison = compare_evaluations(
        [make_evaluation((10.0, 100.0))],
        [make_evaluation((100.0, 10.0))],
    )

    assert comparison.degraded_predictions == 1
    assert comparison.mean_error_reduction_km == -90.0


def test_unchanged_prediction():
    evaluation = make_evaluation((100.0, 10.0))

    comparison = compare_evaluations(
        [evaluation],
        [evaluation],
    )

    assert comparison.unchanged_predictions == 1
    assert comparison.mean_error_reduction_km == 0.0


def test_mixed_prediction_changes():
    reference = [
        make_evaluation((100.0, 10.0)),
        make_evaluation((10.0, 100.0)),
        make_evaluation((50.0, 20.0)),
    ]

    experiment = [
        make_evaluation((10.0, 100.0)),
        make_evaluation((100.0, 10.0)),
        make_evaluation((50.0, 20.0)),
    ]

    comparison = compare_evaluations(
        reference,
        experiment,
    )

    assert comparison.sample_count == 3
    assert comparison.improved_predictions == 1
    assert comparison.degraded_predictions == 1
    assert comparison.unchanged_predictions == 1

    assert comparison.mean_error_reduction_km == 0.0


def test_threshold_recovery():
    comparison = compare_evaluations(
        [make_evaluation((100.0, 10.0))],
        [make_evaluation((10.0, 100.0))],
    )

    assert comparison.recovered_failures[25] == 1
    assert comparison.introduced_failures[25] == 0
    assert comparison.net_recovered_failures[25] == 1


def test_threshold_failure_introduction():
    comparison = compare_evaluations(
        [make_evaluation((10.0, 100.0))],
        [make_evaluation((100.0, 10.0))],
    )

    assert comparison.recovered_failures[25] == 0
    assert comparison.introduced_failures[25] == 1
    assert comparison.net_recovered_failures[25] == -1


def test_zero_reference_mean():
    comparison = compare_evaluations(
        [make_evaluation((0.0, 100.0))],
        [make_evaluation((100.0, 0.0))],
    )

    assert comparison.mean_reference_error_km == 0.0
    assert comparison.mean_error_reduction_fraction is None


def test_empty_comparison():
    with pytest.raises(ValueError):
        compare_evaluations([], [])


def test_mismatched_comparison_size():
    evaluation = make_evaluation((100.0, 10.0))

    with pytest.raises(ValueError):
        compare_evaluations(
            [evaluation],
            [evaluation, evaluation],
        )


def test_changed_candidate_oracle_rejected():
    with pytest.raises(ValueError):
        compare_evaluations(
            [make_evaluation((100.0, 10.0))],
            [make_evaluation((100.0, 5.0))],
        )


def test_changed_pool_with_same_oracle_rejected():
    with pytest.raises(ValueError):
        compare_evaluations(
            [make_evaluation((100.0, 10.0))],
            [make_evaluation((200.0, 10.0))],
        )


def test_changed_candidate_count_rejected():
    with pytest.raises(ValueError):
        compare_evaluations(
            [make_evaluation((100.0, 10.0))],
            [make_evaluation((100.0, 10.0, 50.0))],
        )


def test_reordered_candidate_pool_accepted():
    comparison = compare_evaluations(
        [make_evaluation((100.0, 50.0, 10.0))],
        [make_evaluation((10.0, 100.0, 50.0))],
    )

    assert comparison.improved_predictions == 1


def test_comparison_json_serializable():
    comparison = compare_evaluations(
        [make_evaluation((100.0, 10.0))],
        [make_evaluation((10.0, 100.0))],
    )

    restored = json.loads(
        json.dumps(
            asdict(comparison),
            allow_nan=False,
        )
    )

    assert restored["sample_count"] == 1
    assert restored["improved_predictions"] == 1
    assert restored["net_recovered_failures"]["25"] == 1


def test_experiment_json_serializable():
    restored = json.loads(
        json.dumps(
            [asdict(configuration) for configuration in ABLATION_CONFIGURATIONS],
            allow_nan=False,
        )
    )

    assert len(restored) == 4
    assert restored[0]["experiment_id"] == "baseline"
