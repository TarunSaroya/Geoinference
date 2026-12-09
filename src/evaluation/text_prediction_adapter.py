from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from src.analysis.text_geometry import TextBounds
from src.analysis.text_script import analyze_text_script
from src.core.application_result import ApplicationResult
from src.core.evidence import Evidence
from src.evaluation.text_annotation import AnnotationBounds
from src.evaluation.text_evaluation_metrics import GeographicEntityKey
from src.evaluation.text_region_matching import validate_bounds
from src.knowledge.geographic_text_evidence import (
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
    LinguisticTextEvidence,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.relevance import (
    EvidenceRelevanceEvaluator,
    EvidenceReliability,
)


@dataclass(frozen=True, slots=True)
class OCRPrediction:
    evidence_index: int
    text: str
    confidence: float
    bbox: AnnotationBounds | None
    geometry_error: str | None = None


@dataclass(frozen=True, slots=True)
class EntityInterpretation:
    entity: GeographicEntityKey
    evidence_indices: tuple[int, ...]
    matched_text: str
    status: str
    reliability: float | None
    reason: str
    truncated: bool = False
    reliability_assessment: EvidenceReliability | None = None


@dataclass(frozen=True, slots=True)
class TextPredictionBundle:
    detections: tuple[OCRPrediction, ...]
    retained_indices: tuple[int, ...]
    excluded_indices: tuple[int, ...]
    interpretations: tuple[EntityInterpretation, ...]
    reconstructed_observation_count: int
    exclusion_reasons: tuple[tuple[int, str], ...] = ()
    linguistic_evidence: tuple[LinguisticTextEvidence, ...] = ()

    @property
    def valid_geometry_count(self) -> int:
        return sum(detection.bbox is not None for detection in self.detections)

    @property
    def invalid_geometry_count(self) -> int:
        return len(self.detections) - self.valid_geometry_count

    @property
    def retrieved_entities(self) -> tuple[GeographicEntityKey, ...]:
        return tuple(
            interpretation.entity
            for interpretation in self.interpretations
            if interpretation.status in {"accepted", "rejected"}
        )

    @property
    def accepted_entities(self) -> tuple[GeographicEntityKey, ...]:
        return tuple(
            interpretation.entity
            for interpretation in self.interpretations
            if interpretation.status == "accepted"
        )


def normalize_evidence_bounds(
    evidence: Evidence,
) -> AnnotationBounds:
    location = evidence.location

    if location is None:
        raise ValueError("Missing OCR location")

    bounds = TextBounds.from_location(location)

    if bounds is None:
        raise ValueError("Invalid OCR polygon")

    try:
        width = float(location["image_width"])
        height = float(location["image_height"])
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as error:
        raise ValueError("Invalid image dimensions") from error

    if not isfinite(width) or not isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be finite and positive")

    normalized = AnnotationBounds(
        x_min=max(0.0, min(1.0, bounds.left / width)),
        y_min=max(0.0, min(1.0, bounds.top / height)),
        x_max=max(0.0, min(1.0, bounds.right / width)),
        y_max=max(0.0, min(1.0, bounds.bottom / height)),
    )

    validate_bounds(normalized)

    return normalized


def extract_ocr_predictions(
    evidence_items: Sequence[Evidence],
) -> tuple[OCRPrediction, ...]:
    predictions = []

    for index, evidence in enumerate(evidence_items):
        if evidence.evidence_type != "text":
            continue

        if evidence.source != "ocr":
            continue

        if not isinstance(evidence.value, str):
            raise ValueError(f"OCR evidence {index} has a non-string value")

        confidence = float(evidence.confidence)

        if not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"OCR evidence {index} has invalid confidence")

        geometry_error = None

        try:
            bbox = normalize_evidence_bounds(evidence)
        except ValueError as error:
            bbox = None
            geometry_error = str(error)

        predictions.append(
            OCRPrediction(
                evidence_index=index,
                text=evidence.value,
                confidence=confidence,
                bbox=bbox,
                geometry_error=geometry_error,
            )
        )

    return tuple(predictions)


def build_linguistic_evidence(
    detections: Sequence[OCRPrediction],
    retained_indices: set[int],
    exclusion_reasons: dict[int, str],
) -> tuple[LinguisticTextEvidence, ...]:
    """
    Preserve linguistic observations directly from raw OCR.

    Geographic reconstruction may combine several detections,
    but linguistic evidence retains the original text,
    confidence and evidence index of every detection.
    """

    known_indices = {detection.evidence_index for detection in detections}

    excluded_indices = set(exclusion_reasons)

    if len(known_indices) != len(detections):
        raise ValueError("Duplicate OCR evidence indices")

    if retained_indices & excluded_indices:
        raise ValueError("Linguistic evidence cannot be both retained and excluded")

    if retained_indices | excluded_indices != known_indices:
        raise ValueError("Incomplete linguistic evidence retention decisions")

    return tuple(
        LinguisticTextEvidence(
            evidence_index=detection.evidence_index,
            text=detection.text,
            ocr_confidence=detection.confidence,
            script_analysis=analyze_text_script(detection.text),
            retained_for_geographic_matching=(
                detection.evidence_index in retained_indices
            ),
            exclusion_reason=exclusion_reasons.get(detection.evidence_index),
        )
        for detection in sorted(
            detections,
            key=lambda item: item.evidence_index,
        )
    )


class TextPredictionAdapter:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
    ) -> None:
        self.relevance = EvidenceRelevanceEvaluator(configuration)

    def _interpret_match(
        self,
        observation: GeographicTextEvidence,
        match: GeographicTextMatch,
        suppression_reason: str | None = None,
    ) -> tuple[EntityInterpretation, ...]:
        alternatives: list[tuple[GeographicEntityKey, tuple[str, ...]]] = []

        for place in match.places:
            alternatives.append(
                (
                    GeographicEntityKey(
                        entity_type="populated_place",
                        country_code=place.country_code,
                        name=place.name,
                        entity_id=str(place.geonames_id),
                    ),
                    (place.name, place.ascii_name),
                )
            )

        for name in match.geographic_names:
            if name.entity_type not in {
                "country",
                "administrative_region",
            }:
                continue

            alternatives.append(
                (
                    GeographicEntityKey(
                        entity_type=name.entity_type,
                        country_code=name.country_code,
                        name=name.name,
                        entity_id=name.entity_id,
                    ),
                    (name.name,),
                )
            )

        interpretations = []

        for entity, primary_names in alternatives:
            assessment = None

            if suppression_reason is not None:
                status = "suppressed"
                reliability = None
                reason = suppression_reason

            else:
                assessment = self.relevance.evaluate(
                    observation,
                    match,
                    primary_names,
                    entity_type=entity.entity_type,
                )

                status = "accepted" if assessment.accepted else "rejected"

                reliability = assessment.reliability
                reason = assessment.reason

            interpretations.append(
                EntityInterpretation(
                    entity=entity,
                    evidence_indices=observation.evidence_indices,
                    matched_text=match.matched_text,
                    status=status,
                    reliability=reliability,
                    reason=reason,
                    truncated=match.truncated,
                    reliability_assessment=assessment,
                )
            )

        return tuple(interpretations)

    def adapt_evidence(
        self,
        evidence: Sequence[Evidence],
        analysis: GeographicTextAnalysis,
    ) -> TextPredictionBundle:
        detections = extract_ocr_predictions(evidence)

        known_indices = {detection.evidence_index for detection in detections}

        retained: set[int] = set()
        excluded: set[int] = set()

        interpretations = []
        exclusion_reasons: dict[int, str] = {}

        for observation in analysis.observations:
            indices = set(observation.evidence_indices)

            if not indices <= known_indices:
                raise ValueError(
                    "Geographic observation references unknown OCR evidence"
                )

            retained.update(indices)

            for match in observation.matches:
                interpretations.extend(
                    self._interpret_match(
                        observation,
                        match,
                    )
                )

            for suppressed in observation.suppressed_matches:
                interpretations.extend(
                    self._interpret_match(
                        observation,
                        suppressed.match,
                        suppression_reason=suppressed.reason,
                    )
                )

        for observation in analysis.excluded_observations:
            index = observation.evidence_index

            if index not in known_indices:
                raise ValueError("Excluded observation references unknown OCR evidence")

            if index in exclusion_reasons:
                raise ValueError("Duplicate OCR exclusion decision")

            excluded.add(index)
            exclusion_reasons[index] = observation.reason

        if retained & excluded:
            raise ValueError("OCR evidence cannot be both retained and excluded")

        if retained | excluded != known_indices:
            raise ValueError("Some OCR evidence has no geographic analysis decision")

        linguistic_evidence = build_linguistic_evidence(
            detections=detections,
            retained_indices=retained,
            exclusion_reasons=exclusion_reasons,
        )

        return TextPredictionBundle(
            detections=detections,
            retained_indices=tuple(sorted(retained)),
            excluded_indices=tuple(sorted(excluded)),
            interpretations=tuple(interpretations),
            reconstructed_observation_count=(analysis.reconstructed_observation_count),
            exclusion_reasons=tuple(exclusion_reasons.items()),
            linguistic_evidence=linguistic_evidence,
        )

    def adapt(
        self,
        result: ApplicationResult,
    ) -> TextPredictionBundle:
        ocr_results = [
            item for item in result.extractor_results if item.extractor == "ocr"
        ]

        if len(ocr_results) != 1:
            raise ValueError("Expected exactly one OCR extractor result")

        if not ocr_results[0].success:
            raise RuntimeError("OCR extraction failed")

        analysis = result.geographic_text_analysis

        if analysis is None:
            raise ValueError("Geographic text analysis is unavailable")

        return self.adapt_evidence(
            result.evidence,
            analysis,
        )
