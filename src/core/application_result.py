from dataclasses import dataclass

from src.core.evidence import Evidence
from src.core.meta import GeographicMeta
from src.core.prediction import GeographicPrediction
from src.core.result import ExtractorResult
from src.knowledge.candidate_enricher import CandidateEnrichmentResult
from src.knowledge.geographic_text_evidence import GeographicTextAnalysis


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
    def enriched_candidate_count(self) -> int:
        if self.candidate_enrichment is None:
            return 0

        return self.candidate_enrichment.candidate_count

    @property
    def geographic_text_match_count(self) -> int:
        if self.geographic_text_analysis is None:
            return 0

        return self.geographic_text_analysis.total_matches
