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
class GeographicTextEvidence:
    evidence_index: int
    original_text: str
    ocr_confidence: float
    matches: tuple[GeographicTextMatch, ...]
    classification: str
    geographic_relevance: str = "unassessed"

    @property
    def match_count(self) -> int:
        return len(self.matches)

    @property
    def has_matches(self) -> bool:
        return bool(self.matches)


@dataclass(frozen=True, slots=True)
class GeographicTextAnalysis:
    observations: tuple[GeographicTextEvidence, ...]
    execution_time_ms: float

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def matched_observation_count(self) -> int:
        return sum(observation.has_matches for observation in self.observations)

    @property
    def total_matches(self) -> int:
        return sum(observation.match_count for observation in self.observations)
