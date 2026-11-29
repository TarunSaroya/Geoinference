from dataclasses import dataclass
from math import isfinite

from src.knowledge.geographic_text_evidence import (
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.text_normalizer import normalize_place_name
from src.reasoning.configuration import ReasoningConfiguration


@dataclass(frozen=True, slots=True)
class EvidenceReliability:
    ocr_confidence: float
    ambiguity_factor: float
    name_factor: float
    phrase_factor: float
    truncation_factor: float

    reliability: float
    accepted: bool
    reason: str


class EvidenceRelevanceEvaluator:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
    ) -> None:
        self._configuration = configuration or ReasoningConfiguration()

    def evaluate(
        self,
        observation: GeographicTextEvidence,
        match: GeographicTextMatch,
        primary_names: tuple[str, ...],
    ) -> EvidenceReliability:
        configuration = self._configuration

        confidence = observation.ocr_confidence

        if not isfinite(confidence):
            raise ValueError("OCR confidence must be finite")

        if not 0 <= confidence <= 1:
            raise ValueError("OCR confidence must be between 0 and 1")

        normalized_match = normalize_place_name(match.matched_text)

        normalized_primary_names = {
            normalize_place_name(name) for name in primary_names
        }

        is_primary = normalized_match in normalized_primary_names

        name_factor = (
            configuration.primary_name_factor
            if is_primary
            else configuration.alternate_name_factor
        )

        ambiguity_factor = 1.0 / (
            max(1, match.match_count) ** configuration.ambiguity_exponent
        )

        phrase_factor = (
            configuration.single_word_factor
            if len(normalized_match.split()) == 1
            else 1.0
        )

        truncation_factor = (
            configuration.truncated_match_factor if match.truncated else 1.0
        )

        reliability = (
            confidence
            * ambiguity_factor
            * name_factor
            * phrase_factor
            * truncation_factor
        )

        eligible = (
            observation.classification == "possible_location_text"
            and match.match_count > 0
        )

        accepted = eligible and reliability >= configuration.minimum_reliability

        reasons = [
            "Primary name match" if is_primary else "Alternate name match",
            f"{match.match_count} possible entities",
            f"OCR confidence={confidence:.3f}",
        ]

        if phrase_factor < 1:
            reasons.append("Single-word reliability adjustment")

        if match.truncated:
            reasons.append("Truncated geographic search results")

        if not eligible:
            reasons.append("Observation is not eligible")

        elif not accepted:
            reasons.append("Reliability below minimum threshold")

        return EvidenceReliability(
            ocr_confidence=confidence,
            ambiguity_factor=ambiguity_factor,
            name_factor=name_factor,
            phrase_factor=phrase_factor,
            truncation_factor=truncation_factor,
            reliability=reliability,
            accepted=accepted,
            reason="; ".join(reasons),
        )
