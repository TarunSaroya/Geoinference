from dataclasses import dataclass

from src.knowledge.place import GeographicPlace


@dataclass(frozen=True, slots=True)
class GeographicName:
    name: str
    entity_type: str
    country_code: str
    entity_id: str
    source: str
    administrative_code: str | None = None


@dataclass(frozen=True, slots=True)
class GeographicTextMatch:
    matched_text: str
    entity_type: str
    places: tuple[GeographicPlace, ...] = ()
    geographic_names: tuple[GeographicName, ...] = ()
    truncated: bool = False

    @property
    def match_count(self) -> int:
        return len(self.places) + len(self.geographic_names)

    @property
    def is_ambiguous(self) -> bool:
        return self.match_count > 1 or self.truncated

    @property
    def country_codes(self) -> tuple[str, ...]:
        codes = {place.country_code for place in self.places}

        codes.update(name.country_code for name in self.geographic_names)

        return tuple(sorted(codes))


@dataclass(frozen=True, slots=True)
class SuppressedGeographicTextMatch:
    match: GeographicTextMatch
    reason: str


@dataclass(frozen=True, slots=True)
class GeographicTextEvidence:
    evidence_index: int
    original_text: str
    ocr_confidence: float
    matches: tuple[GeographicTextMatch, ...]
    classification: str
    geographic_relevance: str = "unassessed"
    source_evidence_indices: tuple[int, ...] = ()
    source_texts: tuple[str, ...] = ()
    source_confidences: tuple[float, ...] = ()
    suppressed_matches: tuple[SuppressedGeographicTextMatch, ...] = ()

    @property
    def match_count(self) -> int:
        return len(self.matches)

    @property
    def has_matches(self) -> bool:
        return bool(self.matches)

    @property
    def suppressed_match_count(self) -> int:
        return len(self.suppressed_matches)

    @property
    def raw_match_count(self) -> int:
        return self.match_count + self.suppressed_match_count

    @property
    def evidence_indices(self) -> tuple[int, ...]:
        return self.source_evidence_indices or (self.evidence_index,)

    @property
    def is_reconstructed(self) -> bool:
        return len(self.evidence_indices) > 1


@dataclass(frozen=True, slots=True)
class ExcludedTextEvidence:
    evidence_index: int
    original_text: str
    ocr_confidence: float
    reason: str


@dataclass(frozen=True, slots=True)
class GeographicTextAnalysis:
    observations: tuple[GeographicTextEvidence, ...]
    execution_time_ms: float
    excluded_observations: tuple[ExcludedTextEvidence, ...] = ()

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def matched_observation_count(self) -> int:
        return sum(observation.has_matches for observation in self.observations)

    @property
    def total_matches(self) -> int:
        return sum(observation.match_count for observation in self.observations)

    @property
    def suppressed_match_count(self) -> int:
        return sum(
            observation.suppressed_match_count for observation in self.observations
        )

    @property
    def raw_match_count(self) -> int:
        return self.total_matches + self.suppressed_match_count

    @property
    def reconstructed_observation_count(self) -> int:
        return sum(observation.is_reconstructed for observation in self.observations)

    @property
    def excluded_observation_count(self) -> int:
        return len(self.excluded_observations)
