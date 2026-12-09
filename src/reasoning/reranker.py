from dataclasses import replace
from time import perf_counter

from src.knowledge.candidate_attributes import (
    CandidateAttributeBuilder,
)
from src.knowledge.candidate_enricher import (
    CandidateEnrichmentResult,
)
from src.knowledge.geographic_text_evidence import (
    GeographicTextAnalysis,
)
from src.reasoning.attribute_fusion import (
    AttributeFusionConfiguration,
    assess,
    contribute,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.observation import GeographicObservationSet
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

        self._attribute_builder = CandidateAttributeBuilder()

        self._attribute_configuration = AttributeFusionConfiguration(
            enable_scripts=(self._scorer.configuration.enable_scripts),
            enable_identifiers=(self._scorer.configuration.enable_identifiers),
        )

    def rerank(
        self,
        enrichment: CandidateEnrichmentResult,
        text_analysis: GeographicTextAnalysis,
        observations: GeographicObservationSet | None = None,
    ) -> ReasoningResult:
        start = perf_counter()

        configuration = self._scorer.configuration

        original_ranks = [item.candidate.rank for item in enrichment.candidates]

        if len(original_ranks) != len(set(original_ranks)):
            raise ValueError("Duplicate candidate ranks")

        text_observations = (
            text_analysis.observations if configuration.enable_geographic_text else ()
        )

        clues = ()

        if observations is not None and (
            configuration.enable_scripts or configuration.enable_identifiers
        ):
            clues = assess(
                observations,
                text_analysis,
                self._attribute_configuration,
            )

        hypotheses = []

        for candidate in enrichment.candidates:
            hypothesis = self._scorer.score(
                candidate,
                text_observations,
            )

            if clues:
                profile = self._attribute_builder.build(
                    candidate,
                )

                attribute_contributions = contribute(
                    profile=profile,
                    clues=clues,
                    text=hypothesis.contributions,
                    config=self._attribute_configuration,
                    strength=self._scorer.fusion_strength,
                )

                attribute_support = sum(
                    item.score_delta for item in attribute_contributions
                )

                evidence_support = hypothesis.text_support + attribute_support

                hypothesis = replace(
                    hypothesis,
                    attribute_contributions=(attribute_contributions),
                    evidence_support=evidence_support,
                    fused_score=(hypothesis.baseline_log_score + evidence_support),
                )

            hypotheses.append(hypothesis)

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
            configuration=configuration,
            fusion_strength=self._scorer.fusion_strength,
            execution_time_ms=(perf_counter() - start) * 1000,
        )
