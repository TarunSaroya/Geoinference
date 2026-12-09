from dataclasses import dataclass

from src.core.application_result import ApplicationResult
from src.evaluation.ablation import (
    ABLATION_CONFIGURATIONS,
    ABLATION_FUSION_STRENGTH,
    AblationConfiguration,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.reasoning_result import ReasoningResult
from src.reasoning.reranker import CandidateReranker


@dataclass(frozen=True, slots=True)
class AblationRun:
    experiment: AblationConfiguration
    reasoning_result: ReasoningResult

    @property
    def experiment_id(self) -> str:
        return self.experiment.experiment_id


@dataclass(frozen=True, slots=True)
class AblationRunResult:
    runs: tuple[AblationRun, ...]
    candidate_count: int

    def __post_init__(self) -> None:
        if self.candidate_count < 1:
            raise ValueError("Candidate count must be positive")

        if not self.runs:
            raise ValueError("Ablation runs cannot be empty")

        identifiers = [run.experiment_id for run in self.runs]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate experiment IDs")

        for run in self.runs:
            if run.reasoning_result.candidate_count != self.candidate_count:
                raise ValueError("Inconsistent experiment candidate count")

    def get_run(
        self,
        experiment_id: str,
    ) -> AblationRun:
        for run in self.runs:
            if run.experiment_id == experiment_id:
                return run

        raise KeyError(f"Unknown experiment: {experiment_id}")

    @property
    def experiment_count(self) -> int:
        return len(self.runs)

    @property
    def total_reasoning_time_ms(self) -> float:
        return sum(run.reasoning_result.execution_time_ms for run in self.runs)


class AblationRunner:
    def __init__(
        self,
        base_configuration: ReasoningConfiguration | None = None,
        experiments: tuple[AblationConfiguration, ...] = ABLATION_CONFIGURATIONS,
    ) -> None:
        if not experiments:
            raise ValueError("Experiments cannot be empty")

        identifiers = [experiment.experiment_id for experiment in experiments]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate experiment IDs")

        self.experiments = tuple(experiments)

        self.base_configuration = base_configuration or ReasoningConfiguration()

        self._rerankers = {
            experiment.experiment_id: CandidateReranker(
                configuration=(
                    experiment.build_reasoning_configuration(self.base_configuration)
                ),
                fusion_strength=ABLATION_FUSION_STRENGTH,
            )
            for experiment in self.experiments
        }

    def run(
        self,
        application_result: ApplicationResult,
    ) -> AblationRunResult:
        enrichment = application_result.candidate_enrichment

        text_analysis = application_result.geographic_text_analysis

        if enrichment is None:
            raise ValueError("Candidate enrichment is required")

        if text_analysis is None:
            raise ValueError("Geographic text analysis is required")

        original_candidates = tuple(application_result.geographic_prediction.candidates)

        if not original_candidates:
            raise ValueError("Original candidate pool cannot be empty")

        original_ranks = tuple(candidate.rank for candidate in original_candidates)

        expected_ranks = tuple(range(1, len(original_candidates) + 1))

        if original_ranks != expected_ranks:
            raise ValueError("Original candidates must have sequential ranks")

        enriched_candidates = tuple(item.candidate for item in enrichment.candidates)

        if enriched_candidates != original_candidates:
            raise ValueError("Enrichment changed the original candidate pool")

        original_by_rank = {
            candidate.rank: candidate for candidate in original_candidates
        }

        runs: list[AblationRun] = []

        for experiment in self.experiments:
            reranker = self._rerankers[experiment.experiment_id]

            reasoning_result = reranker.rerank(
                enrichment,
                text_analysis,
                observations=(application_result.geographic_observations),
            )

            if reasoning_result.candidate_count != len(original_candidates):
                raise ValueError(f"{experiment.experiment_id}: Candidate count changed")

            observed_ranks = tuple(
                hypothesis.original_rank for hypothesis in reasoning_result.hypotheses
            )

            if sorted(observed_ranks) != list(expected_ranks):
                raise ValueError(
                    f"{experiment.experiment_id}: Candidate identities changed"
                )

            for hypothesis in reasoning_result.hypotheses:
                original = original_by_rank[hypothesis.original_rank]

                if hypothesis.candidate != original:
                    raise ValueError(
                        f"{experiment.experiment_id}: Original candidate was modified"
                    )

            reranked_ranks = tuple(
                hypothesis.reranked_rank for hypothesis in reasoning_result.hypotheses
            )

            if reranked_ranks != expected_ranks:
                raise ValueError(
                    f"{experiment.experiment_id}: Invalid reranked candidate sequence"
                )

            evidence_disabled = not any(
                (
                    experiment.enable_geographic_text,
                    experiment.enable_scripts,
                    experiment.enable_identifiers,
                )
            )

            if evidence_disabled:
                if observed_ranks != original_ranks:
                    raise ValueError(
                        "Evidence-disabled experiment changed original ranking"
                    )

                if any(
                    hypothesis.evidence_support != 0.0
                    for hypothesis in reasoning_result.hypotheses
                ):
                    raise ValueError(
                        "Evidence-disabled experiment applied geographic support"
                    )

            runs.append(
                AblationRun(
                    experiment=experiment,
                    reasoning_result=reasoning_result,
                )
            )

        return AblationRunResult(
            runs=tuple(runs),
            candidate_count=len(original_candidates),
        )
