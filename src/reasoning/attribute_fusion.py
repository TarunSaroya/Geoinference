import re
from dataclasses import dataclass, replace
from math import isfinite

from src.knowledge.candidate_attributes import CandidateAttributeProfile
from src.knowledge.geographic_profile import KnowledgeSource
from src.knowledge.geographic_text_evidence import GeographicTextAnalysis
from src.reasoning.contribution import EvidenceContribution
from src.reasoning.observation import (
    GeographicObservation,
    GeographicObservationSet,
)


@dataclass(frozen=True, slots=True)
class AttributeFusionConfiguration:
    enable_scripts: bool = True
    enable_identifiers: bool = True

    minimum_ocr_confidence: float = 0.5
    minimum_script_letters: int = 3

    script_reliability_factor: float = 0.5
    domain_reliability_factor: float = 0.5
    calling_code_reliability_factor: float = 0.4

    script_weight: float = 0.5
    identifier_weight: float = 1.0

    def __post_init__(self) -> None:
        for value in (
            self.minimum_ocr_confidence,
            self.script_reliability_factor,
            self.domain_reliability_factor,
            self.calling_code_reliability_factor,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    "Confidence and reliability factors must be between 0 and 1"
                )

        for weight in (
            self.script_weight,
            self.identifier_weight,
        ):
            if not isfinite(weight) or weight < 0:
                raise ValueError("Attribute weights must be finite and nonnegative")

        if self.minimum_script_letters < 1:
            raise ValueError("Minimum script letter count must be positive")


@dataclass(frozen=True, slots=True)
class AttributeClue:
    observation: GeographicObservation
    attribute: str
    value: str
    reliability: float

    def __post_init__(self) -> None:
        if not self.attribute.strip():
            raise ValueError("Attribute name is required")

        if not self.value.strip():
            raise ValueError("Attribute value is required")

        if not isfinite(self.reliability):
            raise ValueError("Reliability must be finite")

        if not 0 < self.reliability <= 1:
            raise ValueError("Reliability must be greater than 0 and at most 1")

        if not self.observation.eligible_for_scoring:
            raise ValueError("Attribute clues require eligible observations")

        if self.observation.geographic_reliability != self.reliability:
            raise ValueError("Inconsistent observation reliability")


@dataclass(frozen=True, slots=True)
class AttributeContribution:
    clue: AttributeClue
    attribute: str
    value: str

    compatibility: float
    reliability: float
    weight: float

    sources: tuple[KnowledgeSource, ...]

    applied: bool
    score_delta: float
    reason: str

    def __post_init__(self) -> None:
        if self.attribute != self.clue.attribute:
            raise ValueError("Inconsistent contribution attribute")

        if self.value != self.clue.value:
            raise ValueError("Inconsistent contribution value")

        if self.reliability != self.clue.reliability:
            raise ValueError("Inconsistent contribution reliability")

        if not isfinite(self.compatibility):
            raise ValueError("Compatibility must be finite")

        if not 0 <= self.compatibility <= 1:
            raise ValueError("Compatibility must be between 0 and 1")

        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError("Weight must be finite and nonnegative")

        if not isfinite(self.score_delta) or self.score_delta < 0:
            raise ValueError("Score delta must be finite and nonnegative")

        if self.applied != (self.score_delta > 0):
            raise ValueError("Inconsistent contribution application status")

        if self.applied and not self.sources:
            raise ValueError("Applied contributions require knowledge provenance")

        if not self.reason.strip():
            raise ValueError("Contribution reason is required")

    @property
    def evidence_indices(self) -> tuple[int, ...]:
        return self.clue.observation.provenance.evidence_indices

    @property
    def observation_id(self) -> str:
        return self.clue.observation.observation_id

    @property
    def correlation_id(self) -> str:
        return self.clue.observation.provenance.correlation_id

    @property
    def weighted_support(self) -> float:
        return self.compatibility * self.reliability * self.weight


DOMAIN_PATTERN = re.compile(
    r"\b(?:https?://|www\.)"
    r"[a-z0-9-]+"
    r"(?:\.[a-z0-9-]+)*"
    r"\.([a-z]{2})"
    r"(?![a-z0-9.-])",
    flags=re.IGNORECASE,
)


CALLING_CODE_PATTERN = re.compile(
    r"\b(?:tel|phone|fax)"
    r"\s*[:.]?\s*"
    r"(\+[1-9]\d{0,2})"
    r"\s+"
    r"\d[\d -]{5,}\d",
    flags=re.IGNORECASE,
)


def assess(
    observations: GeographicObservationSet,
    analysis: GeographicTextAnalysis,
    config: AttributeFusionConfiguration | None = None,
) -> tuple[AttributeClue, ...]:
    configuration = config or AttributeFusionConfiguration()

    retained_indices = {
        item.evidence_index
        for item in analysis.linguistic_evidence
        if item.retained_for_geographic_matching
    }

    clues: list[AttributeClue] = []

    for observation in observations.observations:
        if observation.provenance.source != "ocr":
            continue

        if observation.status in {"rejected", "unsupported"}:
            continue

        evidence_indices = set(observation.provenance.evidence_indices)

        if not evidence_indices:
            continue

        if not evidence_indices <= retained_indices:
            continue

        confidence = observation.detection_confidence

        if confidence is None:
            continue

        if confidence < configuration.minimum_ocr_confidence:
            continue

        if not isinstance(observation.value, dict):
            continue

        candidates: list[tuple[str, str, float]] = []

        if (
            configuration.enable_scripts
            and observation.feature_type == "writing_script"
        ):
            script = observation.value.get("dominant_script")
            letter_count = observation.value.get("letter_count", 0)
            is_mixed = observation.value.get("is_mixed", True)

            if (
                isinstance(script, str)
                and script not in {"Latin", "Unknown", "Other", ""}
                and isinstance(letter_count, int)
                and letter_count >= configuration.minimum_script_letters
                and is_mixed is False
            ):
                candidates.append(
                    (
                        "writing_scripts",
                        script,
                        confidence * configuration.script_reliability_factor,
                    )
                )

        if (
            configuration.enable_identifiers
            and observation.feature_type == "detected_text"
        ):
            text = observation.value.get("observation")

            if isinstance(text, str):
                domains = {
                    "." + match.lower() for match in DOMAIN_PATTERN.findall(text)
                }

                for domain in sorted(domains):
                    candidates.append(
                        (
                            "internet_domains",
                            domain,
                            confidence * configuration.domain_reliability_factor,
                        )
                    )

                calling_codes = set(CALLING_CODE_PATTERN.findall(text))

                for calling_code in sorted(calling_codes):
                    candidates.append(
                        (
                            "calling_codes",
                            calling_code,
                            confidence * configuration.calling_code_reliability_factor,
                        )
                    )

        for attribute, value, reliability in candidates:
            if reliability <= 0:
                continue

            assessed_observation = replace(
                observation,
                status="eligible",
                geographic_reliability=reliability,
                reason=(
                    "Context-retained OCR observation with "
                    "heuristic geographic attribute reliability."
                ),
                limitations=(
                    *observation.limitations,
                    "Attribute reliability is not empirically calibrated.",
                    "Positive association does not establish image location.",
                ),
            )

            clues.append(
                AttributeClue(
                    observation=assessed_observation,
                    attribute=attribute,
                    value=value,
                    reliability=reliability,
                )
            )

    return tuple(clues)


def attribute_weight(
    attribute: str,
    configuration: AttributeFusionConfiguration,
) -> float:
    if attribute == "writing_scripts":
        return configuration.script_weight

    if attribute in {"internet_domains", "calling_codes"}:
        return configuration.identifier_weight

    return 0.0


def contribute(
    profile: CandidateAttributeProfile,
    clues: tuple[AttributeClue, ...],
    text: tuple[EvidenceContribution, ...] = (),
    config: AttributeFusionConfiguration | None = None,
    strength: float = 1.0,
) -> tuple[AttributeContribution, ...]:
    if not isfinite(strength) or strength < 0:
        raise ValueError("Fusion strength must be finite and nonnegative")

    configuration = config or AttributeFusionConfiguration()

    used_indices = {
        index
        for contribution in text
        if contribution.applied
        for index in contribution.evidence_indices
    }

    used_attributes: set[str] = set()
    used_groups: set[str] = set()

    output: list[AttributeContribution] = []

    ordered_clues = sorted(
        clues,
        key=lambda clue: (
            -clue.reliability
            * attribute_weight(
                clue.attribute,
                configuration,
            ),
            clue.observation.observation_id,
            clue.value,
        ),
    )

    for clue in ordered_clues:
        knowledge = profile.get_attribute(clue.attribute)

        match = bool(knowledge and clue.value in knowledge.values)

        weight = attribute_weight(
            clue.attribute,
            configuration,
        )

        indices = set(clue.observation.provenance.evidence_indices)

        group = clue.observation.provenance.correlation_id

        delta = 0.0

        if knowledge is None or not knowledge.has_values:
            reason = "Unknown candidate knowledge; neutral"

        elif not match:
            reason = "No positive association; neutral"

        elif (
            indices & used_indices
            or group in used_groups
            or clue.attribute in used_attributes
        ):
            reason = "Correlated or repeated evidence"

        elif strength == 0 or weight == 0:
            reason = "Fusion or attribute weight disabled"

        else:
            delta = strength * weight * clue.reliability

            used_indices.update(indices)
            used_groups.add(group)
            used_attributes.add(clue.attribute)

            reason = "Positive candidate attribute association"

        output.append(
            AttributeContribution(
                clue=clue,
                attribute=clue.attribute,
                value=clue.value,
                compatibility=float(match),
                reliability=clue.reliability,
                weight=weight,
                sources=(knowledge.sources if knowledge is not None else ()),
                applied=delta > 0,
                score_delta=delta,
                reason=reason,
            )
        )

    return tuple(output)
