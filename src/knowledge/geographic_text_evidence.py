from dataclasses import dataclass

from src.analysis.text_script import (
    ScriptAnalysis,
    analyze_text_script,
)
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
class LinguisticTextEvidence:
    evidence_index: int
    text: str
    ocr_confidence: float
    script_analysis: ScriptAnalysis
    retained_for_geographic_matching: bool
    exclusion_reason: str | None = None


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

    @property
    def script_analysis(self) -> ScriptAnalysis:
        return analyze_text_script(self.original_text)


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

    @property
    def linguistic_evidence(
        self,
    ) -> tuple[LinguisticTextEvidence, ...]:
        results = []

        for observation in self.observations:
            indices = observation.evidence_indices

            texts = observation.source_texts or (observation.original_text,)

            confidences = observation.source_confidences or (
                observation.ocr_confidence,
            )

            if not (len(indices) == len(texts) == len(confidences)):
                raise ValueError("Inconsistent linguistic evidence provenance")

            for index, text, confidence in zip(
                indices,
                texts,
                confidences,
                strict=True,
            ):
                results.append(
                    LinguisticTextEvidence(
                        evidence_index=index,
                        text=text,
                        ocr_confidence=confidence,
                        script_analysis=analyze_text_script(text),
                        retained_for_geographic_matching=True,
                    )
                )

        for observation in self.excluded_observations:
            results.append(
                LinguisticTextEvidence(
                    evidence_index=observation.evidence_index,
                    text=observation.original_text,
                    ocr_confidence=observation.ocr_confidence,
                    script_analysis=analyze_text_script(observation.original_text),
                    retained_for_geographic_matching=False,
                    exclusion_reason=observation.reason,
                )
            )

        return tuple(
            sorted(
                results,
                key=lambda item: item.evidence_index,
            )
        )
