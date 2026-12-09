from dataclasses import dataclass, field

from src.core.evidence import Evidence
from src.core.geographic_candidate import GeographicCandidate
from src.core.meta import GeographicMeta
from src.core.prediction import GeographicPrediction
from src.core.result import ExtractorResult
from src.knowledge.candidate_enricher import CandidateEnrichmentResult
from src.knowledge.geographic_text_evidence import GeographicTextAnalysis
from src.reasoning.hypothesis import LocationHypothesis
from src.reasoning.observation import GeographicObservationSet
from src.reasoning.reasoning_result import ReasoningResult


@dataclass(frozen=True, slots=True)
class ApplicationResult:
    extractor_results: tuple[ExtractorResult, ...]
    evidence: tuple[Evidence, ...]
    geographic_metas: tuple[GeographicMeta, ...]
    geographic_prediction: GeographicPrediction
    execution_time_ms: float

    candidate_enrichment: CandidateEnrichmentResult | None = None
    geographic_text_analysis: GeographicTextAnalysis | None = None
    knowledge_loading_time_ms: float = 0.0

    reasoning_result: ReasoningResult | None = None

    geographic_observations: GeographicObservationSet = field(
        default_factory=GeographicObservationSet
    )

    observation_building_time_ms: float = 0.0

    @property
    def successful_extractors(self) -> int:
        return sum(result.success for result in self.extractor_results)

    @property
    def failed_extractors(self) -> int:
        return sum(not result.success for result in self.extractor_results)

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)

    @property
    def meta_count(self) -> int:
        return len(self.geographic_metas)

    @property
    def observation_count(self) -> int:
        return self.geographic_observations.observation_count

    @property
    def eligible_observation_count(self) -> int:
        return self.geographic_observations.eligible_count

    @property
    def observation_family_counts(self) -> dict[str, int]:
        return self.geographic_observations.family_counts

    @property
    def enriched_candidate_count(self) -> int:
        if self.candidate_enrichment is None:
            return 0

        return self.candidate_enrichment.candidate_count

    @property
    def geographic_text_match_count(self) -> int:
        if self.geographic_text_analysis is None:
            return 0

        return self.geographic_text_analysis.total_matches

    @property
    def reasoning_available(self) -> bool:
        return self.reasoning_result is not None

    @property
    def reasoning_execution_time_ms(self) -> float:
        if self.reasoning_result is None:
            return 0.0

        return self.reasoning_result.execution_time_ms

    @property
    def reranked_candidate_count(self) -> int:
        if self.reasoning_result is None:
            return 0

        return self.reasoning_result.candidate_count

    @property
    def baseline_candidate(self) -> GeographicCandidate | None:
        return self.geographic_prediction.best_candidate

    @property
    def best_hypothesis(self) -> LocationHypothesis | None:
        if self.reasoning_result is None:
            return None

        return self.reasoning_result.best_hypothesis

    @property
    def best_candidate(self) -> GeographicCandidate | None:
        hypothesis = self.best_hypothesis

        if hypothesis is not None:
            return hypothesis.candidate

        return self.baseline_candidate

    @property
    def ranked_candidates(
        self,
    ) -> tuple[GeographicCandidate, ...]:
        if self.reasoning_result is None:
            return self.geographic_prediction.candidates

        return tuple(
            hypothesis.candidate for hypothesis in self.reasoning_result.hypotheses
        )

    @property
    def top_candidate_changed(self) -> bool:
        if self.reasoning_result is None:
            return False

        return self.reasoning_result.top_candidate_changed
