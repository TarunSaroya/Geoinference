from dataclasses import dataclass
from math import isfinite

from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.hypothesis import LocationHypothesis


@dataclass(frozen=True, slots=True)
class ReasoningResult:
    hypotheses: tuple[LocationHypothesis, ...]
    configuration: ReasoningConfiguration
    fusion_strength: float
    execution_time_ms: float
    score_type: str = "heuristic_log_score"

    def __post_init__(self) -> None:
        if not isfinite(self.fusion_strength) or self.fusion_strength < 0:
            raise ValueError("Fusion strength must be finite and nonnegative")

        if not isfinite(self.execution_time_ms) or self.execution_time_ms < 0:
            raise ValueError("Execution time must be finite and nonnegative")

        expected_ranks = tuple(range(1, len(self.hypotheses) + 1))

        actual_ranks = tuple(hypothesis.reranked_rank for hypothesis in self.hypotheses)

        if actual_ranks != expected_ranks:
            raise ValueError("Hypotheses must have sequential reranked ranks")

        original_ranks = {hypothesis.original_rank for hypothesis in self.hypotheses}

        if len(original_ranks) != len(self.hypotheses):
            raise ValueError("Duplicate original candidate ranks")

        for first, second in zip(
            self.hypotheses,
            self.hypotheses[1:],
        ):
            if first.fused_score < second.fused_score:
                raise ValueError("Hypotheses must be ordered by fused score")

    @property
    def candidate_count(self) -> int:
        return len(self.hypotheses)

    @property
    def best_hypothesis(self) -> LocationHypothesis | None:
        if not self.hypotheses:
            return None

        return self.hypotheses[0]

    @property
    def baseline_hypothesis(self) -> LocationHypothesis | None:
        if not self.hypotheses:
            return None

        return min(
            self.hypotheses,
            key=lambda item: item.original_rank,
        )

    @property
    def top_candidate_changed(self) -> bool:
        best = self.best_hypothesis
        baseline = self.baseline_hypothesis

        if best is None or baseline is None:
            return False

        return best.original_rank != baseline.original_rank

    @property
    def changed_candidate_count(self) -> int:
        return sum(hypothesis.rank_change != 0 for hypothesis in self.hypotheses)
