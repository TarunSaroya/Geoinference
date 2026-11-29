from dataclasses import dataclass
from time import perf_counter

from src.core.geographic_candidate import GeographicCandidate
from src.core.prediction import GeographicPrediction
from src.knowledge.geographic_profile import GeographicProfile
from src.knowledge.geographic_resolver import GeographicResolver
from src.knowledge.knowledge_repository import KnowledgeRepository


@dataclass(frozen=True, slots=True)
class EnrichedCandidate:
    candidate: GeographicCandidate
    profile: GeographicProfile

    @property
    def country_code(self) -> str | None:
        return self.profile.location.country_code

    @property
    def country_name(self) -> str | None:
        return self.profile.location.country_name

    @property
    def is_resolved(self) -> bool:
        return self.profile.location.is_resolved

    @property
    def has_knowledge(self) -> bool:
        return bool(self.profile.attributes)


@dataclass(frozen=True, slots=True)
class CandidateEnrichmentResult:
    candidates: tuple[EnrichedCandidate, ...]
    execution_time_ms: float

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def resolved_count(self) -> int:
        return sum(candidate.is_resolved for candidate in self.candidates)

    @property
    def unresolved_count(self) -> int:
        return self.candidate_count - self.resolved_count

    @property
    def knowledge_count(self) -> int:
        return sum(candidate.has_knowledge for candidate in self.candidates)


class CandidateEnricher:
    def __init__(
        self,
        resolver: GeographicResolver,
        repository: KnowledgeRepository,
    ) -> None:
        self._resolver = resolver
        self._repository = repository

    def enrich(
        self,
        prediction: GeographicPrediction,
    ) -> CandidateEnrichmentResult:
        start = perf_counter()

        candidates = []

        for candidate in prediction.candidates:
            location = self._resolver.resolve(
                latitude=candidate.latitude,
                longitude=candidate.longitude,
            )

            profile = self._repository.get_profile(location)

            candidates.append(
                EnrichedCandidate(
                    candidate=candidate,
                    profile=profile,
                )
            )

        return CandidateEnrichmentResult(
            candidates=tuple(candidates),
            execution_time_ms=(perf_counter() - start) * 1000,
        )
