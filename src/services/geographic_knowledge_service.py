from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

from src.analysis.geographic_text_analyzer import GeographicTextAnalyzer
from src.core.evidence import Evidence
from src.core.prediction import GeographicPrediction
from src.knowledge.administrative_resolver import AdministrativeResolver
from src.knowledge.candidate_enricher import (
    CandidateEnricher,
    CandidateEnrichmentResult,
)
from src.knowledge.gazetteer import Gazetteer
from src.knowledge.geographic_name_index import GeographicNameIndex
from src.knowledge.geographic_resolver import GeographicResolver
from src.knowledge.geographic_text_evidence import GeographicTextAnalysis
from src.knowledge.knowledge_repository import KnowledgeRepository


class GeographicKnowledgeService:
    def __init__(
        self,
        data_directory: str | Path = "data/knowledge",
    ) -> None:
        self._directory = Path(data_directory)

        self._gazetteer: Gazetteer | None = None
        self._enricher: CandidateEnricher | None = None
        self._text_analyzer: GeographicTextAnalyzer | None = None

        self.loading_time_ms = 0.0

    @property
    def is_loaded(self) -> bool:
        return (
            self._gazetteer is not None
            and self._enricher is not None
            and self._text_analyzer is not None
        )

    def load(self) -> None:
        if self.is_loaded:
            return

        start = perf_counter()

        country_resolver = GeographicResolver.from_shapefile(
            self._directory / "boundaries" / "countries.zip"
        )

        administrative_resolver = AdministrativeResolver.from_shapefile(
            self._directory / "boundaries" / "admin1.zip"
        )

        repository = KnowledgeRepository.from_directory(self._directory / "countries")

        if repository.country_count == 0:
            raise RuntimeError("Country knowledge repository is empty")

        name_index = GeographicNameIndex(
            countries=repository.countries,
            regions=administrative_resolver.regions,
        )

        gazetteer = Gazetteer(self._directory / "gazetteer" / "places.sqlite3")

        try:
            enricher = CandidateEnricher(
                resolver=country_resolver,
                repository=repository,
                administrative_resolver=administrative_resolver,
            )

            analyzer = GeographicTextAnalyzer(
                gazetteer=gazetteer,
                name_index=name_index,
            )

        except Exception:
            gazetteer.close()
            raise

        self._gazetteer = gazetteer
        self._enricher = enricher
        self._text_analyzer = analyzer

        self.loading_time_ms = (perf_counter() - start) * 1000

    def enrich(
        self,
        prediction: GeographicPrediction,
    ) -> CandidateEnrichmentResult:
        self.load()

        if self._enricher is None:
            raise RuntimeError("Candidate enricher is unavailable")

        return self._enricher.enrich(prediction)

    def analyze_text(
        self,
        evidence: Iterable[Evidence],
    ) -> GeographicTextAnalysis:
        self.load()

        if self._text_analyzer is None:
            raise RuntimeError("Geographic text analyzer is unavailable")

        return self._text_analyzer.analyze(evidence)

    def close(self) -> None:
        if self._gazetteer is not None:
            self._gazetteer.close()

        self._gazetteer = None
        self._enricher = None
        self._text_analyzer = None
