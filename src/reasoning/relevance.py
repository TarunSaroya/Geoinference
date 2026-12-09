from dataclasses import dataclass
from math import isfinite

from src.knowledge.geographic_text_evidence import (
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.text_normalizer import (
    normalize_place_name,
)
from src.reasoning.configuration import (
    ReasoningConfiguration,
)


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

    entity_type: str | None = None


class EvidenceRelevanceEvaluator:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
    ) -> None:
        self._configuration = configuration or ReasoningConfiguration()

    def _phrase_factor(
        self,
        normalized_match: str,
        is_primary: bool,
        entity_type: str | None,
    ) -> float:
        configuration = self._configuration

        if len(normalized_match.split()) != 1:
            return 1.0

        if not configuration.enable_entity_aware_reliability:
            return configuration.single_word_factor

        if not is_primary:
            return configuration.single_word_factor

        if entity_type == "country":
            return configuration.country_single_word_factor

        if entity_type == "administrative_region":
            return configuration.administrative_single_word_factor

        return configuration.single_word_factor

    def evaluate(
        self,
        observation: GeographicTextEvidence,
        match: GeographicTextMatch,
        primary_names: tuple[str, ...],
        entity_type: str | None = None,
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

        phrase_factor = self._phrase_factor(
            normalized_match,
            is_primary,
            entity_type,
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
            and bool(normalized_match)
        )

        accepted = eligible and reliability >= configuration.minimum_reliability

        reasons = [
            ("Primary name match" if is_primary else "Alternate name match"),
            f"{match.match_count} possible entities",
            f"OCR confidence={confidence:.3f}",
        ]

        if entity_type is not None:
            reasons.append(f"Entity type={entity_type}")

        if len(normalized_match.split()) == 1 and phrase_factor < 1:
            reasons.append("Single-word reliability adjustment")

        if (
            configuration.enable_entity_aware_reliability
            and is_primary
            and entity_type in {"country", "administrative_region"}
            and len(normalized_match.split()) == 1
        ):
            reasons.append(f"Entity-aware phrase factor={phrase_factor:.3f}")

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
            entity_type=entity_type,
        )
