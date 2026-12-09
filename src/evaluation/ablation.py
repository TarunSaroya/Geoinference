from dataclasses import dataclass, replace
from math import isfinite
from statistics import mean

from src.evaluation.fusion_benchmark import compare_errors
from src.evaluation.metrics import (
    DISTANCE_THRESHOLDS_KM,
    ImageEvaluation,
)
from src.reasoning.configuration import ReasoningConfiguration

ABLATION_FUSION_STRENGTH = 1.0

RECALL_CANDIDATE_COUNTS = (1, 5, 20, 100)


@dataclass(frozen=True, slots=True)
class AblationConfiguration:
    experiment_id: str
    description: str
    enable_geographic_text: bool
    enable_scripts: bool
    enable_identifiers: bool

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("Experiment ID cannot be empty")

        if not self.description.strip():
            raise ValueError("Experiment description cannot be empty")

        for value in (
            self.enable_geographic_text,
            self.enable_scripts,
            self.enable_identifiers,
        ):
            if not isinstance(value, bool):
                raise ValueError("Evidence switches must be boolean")

    def build_reasoning_configuration(
        self,
        base: ReasoningConfiguration | None = None,
    ) -> ReasoningConfiguration:
        configuration = base or ReasoningConfiguration()

        return replace(
            configuration,
            enable_geographic_text=self.enable_geographic_text,
            enable_scripts=self.enable_scripts,
            enable_identifiers=self.enable_identifiers,
        )


ABLATION_CONFIGURATIONS = (
    AblationConfiguration(
        experiment_id="baseline",
        description="GeoCLIP without geographic evidence fusion",
        enable_geographic_text=False,
        enable_scripts=False,
        enable_identifiers=False,
    ),
    AblationConfiguration(
        experiment_id="text_only",
        description="GeoCLIP with geographic place text",
        enable_geographic_text=True,
        enable_scripts=False,
        enable_identifiers=False,
    ),
    AblationConfiguration(
        experiment_id="text_scripts",
        description="Geographic place text and writing scripts",
        enable_geographic_text=True,
        enable_scripts=True,
        enable_identifiers=False,
    ),
    AblationConfiguration(
        experiment_id="full_supported",
        description="Place text, writing scripts and geographic identifiers",
        enable_geographic_text=True,
        enable_scripts=True,
        enable_identifiers=True,
    ),
)


@dataclass(frozen=True, slots=True)
class AblationComparison:
    sample_count: int
    improved_predictions: int
    degraded_predictions: int
    unchanged_predictions: int

    mean_reference_error_km: float
    mean_experiment_error_km: float
    mean_error_reduction_km: float
    mean_error_reduction_fraction: float | None

    recovered_failures: dict[int, int]
    introduced_failures: dict[int, int]
    net_recovered_failures: dict[int, int]


def validate_image_evaluation(
    evaluation: ImageEvaluation,
) -> None:
    errors = evaluation.candidate_errors_km

    if not errors:
        raise ValueError("Candidate errors cannot be empty")

    if any(not isfinite(error) or error < 0 for error in errors):
        raise ValueError("Candidate errors must be finite and nonnegative")

    if evaluation.top_1_error_km != errors[0]:
        raise ValueError("Inconsistent top-1 error")

    if evaluation.best_candidate_error_km != min(errors):
        raise ValueError("Inconsistent candidate oracle error")

    expected_rank = errors.index(min(errors)) + 1

    if evaluation.best_candidate_rank != expected_rank:
        raise ValueError("Inconsistent best candidate rank")


def calculate_top_k_recall(
    evaluations: list[ImageEvaluation],
    candidate_counts: tuple[int, ...] = RECALL_CANDIDATE_COUNTS,
) -> dict[int, dict[int, float]]:
    if not evaluations:
        raise ValueError("Evaluation dataset cannot be empty")

    if not candidate_counts:
        raise ValueError("Candidate counts cannot be empty")

    if any(type(count) is not int or count < 1 for count in candidate_counts):
        raise ValueError("Candidate counts must be positive integers")

    for evaluation in evaluations:
        validate_image_evaluation(evaluation)

    available_count = len(evaluations[0].candidate_errors_km)

    if any(
        len(evaluation.candidate_errors_km) != available_count
        for evaluation in evaluations
    ):
        raise ValueError("Inconsistent candidate pool sizes")

    valid_counts = sorted(
        {count for count in candidate_counts if count <= available_count}
    )

    if not valid_counts:
        raise ValueError("No requested candidate counts are available")

    output: dict[int, dict[int, float]] = {}

    for count in valid_counts:
        best_errors = [
            min(evaluation.candidate_errors_km[:count]) for evaluation in evaluations
        ]

        output[count] = {
            threshold: (
                sum(error <= threshold for error in best_errors) / len(evaluations)
            )
            for threshold in DISTANCE_THRESHOLDS_KM
        }

    return output


def compare_evaluations(
    reference: list[ImageEvaluation],
    experiment: list[ImageEvaluation],
) -> AblationComparison:
    if not reference or not experiment:
        raise ValueError("Comparison datasets cannot be empty")

    if len(reference) != len(experiment):
        raise ValueError("Comparison datasets must have equal size")

    for reference_item, experiment_item in zip(
        reference,
        experiment,
        strict=True,
    ):
        validate_image_evaluation(reference_item)
        validate_image_evaluation(experiment_item)

        if sorted(reference_item.candidate_errors_km) != sorted(
            experiment_item.candidate_errors_km
        ):
            raise ValueError("Candidate error distribution changed between experiments")

    reference_errors = [item.top_1_error_km for item in reference]

    experiment_errors = [item.top_1_error_km for item in experiment]

    changes = [
        compare_errors(before, after)
        for before, after in zip(
            reference_errors,
            experiment_errors,
            strict=True,
        )
    ]

    recovered: dict[int, int] = {}
    introduced: dict[int, int] = {}
    net_recovered: dict[int, int] = {}

    for threshold in DISTANCE_THRESHOLDS_KM:
        recovered[threshold] = sum(
            before > threshold and after <= threshold
            for before, after in zip(
                reference_errors,
                experiment_errors,
                strict=True,
            )
        )

        introduced[threshold] = sum(
            before <= threshold and after > threshold
            for before, after in zip(
                reference_errors,
                experiment_errors,
                strict=True,
            )
        )

        net_recovered[threshold] = recovered[threshold] - introduced[threshold]

    reference_mean = mean(reference_errors)
    experiment_mean = mean(experiment_errors)

    reduction = reference_mean - experiment_mean

    return AblationComparison(
        sample_count=len(reference),
        improved_predictions=changes.count("improved"),
        degraded_predictions=changes.count("degraded"),
        unchanged_predictions=changes.count("unchanged"),
        mean_reference_error_km=reference_mean,
        mean_experiment_error_km=experiment_mean,
        mean_error_reduction_km=reduction,
        mean_error_reduction_fraction=(
            reduction / reference_mean if reference_mean > 0 else None
        ),
        recovered_failures=recovered,
        introduced_failures=introduced,
        net_recovered_failures=net_recovered,
    )
