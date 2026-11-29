from dataclasses import replace
from time import perf_counter

from src.knowledge.candidate_enricher import CandidateEnrichmentResult
from src.knowledge.geographic_text_evidence import GeographicTextAnalysis
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.reasoning_result import ReasoningResult
from src.reasoning.scorer import GeoScorer


class CandidateReranker:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
        fusion_strength: float = 1.0,
    ) -> None:
        self._scorer = GeoScorer(
            configuration=configuration,
            fusion_strength=fusion_strength,
        )

    def rerank(
        self,
        enrichment: CandidateEnrichmentResult,
        text_analysis: GeographicTextAnalysis,
    ) -> ReasoningResult:
        start = perf_counter()

        original_ranks = [item.candidate.rank for item in enrichment.candidates]

        if len(original_ranks) != len(set(original_ranks)):
            raise ValueError("Duplicate candidate ranks")

        hypotheses = [
            self._scorer.score(
                candidate,
                text_analysis.observations,
            )
            for candidate in enrichment.candidates
        ]

        ordered = sorted(
            hypotheses,
            key=lambda item: (
                -item.fused_score,
                item.original_rank,
            ),
        )

        ranked = tuple(
            replace(
                hypothesis,
                reranked_rank=index,
            )
            for index, hypothesis in enumerate(
                ordered,
                start=1,
            )
        )

        return ReasoningResult(
            hypotheses=ranked,
            configuration=self._scorer.configuration,
            fusion_strength=self._scorer.fusion_strength,
            execution_time_ms=(perf_counter() - start) * 1000,
        )
