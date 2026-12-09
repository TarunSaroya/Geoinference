from dataclasses import dataclass

from src.evaluation.text_annotation import ImageTextAnnotation
from src.evaluation.text_evaluation_metrics import (
    BinaryClassificationMetrics,
    GeographicEntityEvaluation,
    GeographicEntityKey,
    entities_match,
    evaluate_binary_classification,
    evaluate_geographic_entities,
)
from src.evaluation.text_prediction_adapter import (
    TextPredictionBundle,
)
from src.evaluation.text_recognition_metrics import (
    TextRecognitionResult,
    evaluate_transcription,
)
from src.evaluation.text_region_matching import (
    TextRegionMatchingResult,
    match_text_regions,
)


@dataclass(frozen=True, slots=True)
class RegionEvaluation:
    annotation_index: int
    evidence_index: int | None
    transcription: str
    predicted_text: str | None
    legibility: str
    role: str
    script: str
    geographic_use: str
    iou: float | None
    retained: bool | None
    recognition: TextRecognitionResult | None
    exclusion_reason: str | None
    failure_categories: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImageTextEvaluation:
    image_id: str
    annotation_status: str
    matching: TextRegionMatchingResult
    regions: tuple[RegionEvaluation, ...]
    recognition_results: tuple[TextRecognitionResult, ...]
    end_to_end_recognition_results: tuple[TextRecognitionResult, ...]
    context_metrics: BinaryClassificationMetrics
    retrieved_entities: GeographicEntityEvaluation
    accepted_entities: GeographicEntityEvaluation
    prediction: TextPredictionBundle
    unmatched_evidence_indices: tuple[int, ...]
    invalid_geometry_indices: tuple[int, ...]
    indirect_retained_count: int
    indirect_matched_count: int
    uncertain_matched_count: int


def annotation_entities(
    annotation: ImageTextAnnotation,
) -> tuple[GeographicEntityKey, ...]:
    return tuple(
        GeographicEntityKey(
            entity_type=referent.entity_type,
            country_code=referent.country_code,
            name=referent.name,
            entity_id=referent.entity_id,
        )
        for region in annotation.text_regions
        if region.geographic_use == "direct"
        for referent in region.referents
    )


class ImageTextEvaluator:
    def __init__(
        self,
        iou_threshold: float = 0.5,
        case_sensitive: bool = True,
    ) -> None:
        match_text_regions([], [], iou_threshold)

        self.iou_threshold = iou_threshold
        self.case_sensitive = case_sensitive

    def evaluate(
        self,
        annotation: ImageTextAnnotation,
        prediction: TextPredictionBundle,
    ) -> ImageTextEvaluation:
        valid_predictions = [
            detection
            for detection in prediction.detections
            if detection.bbox is not None
        ]

        prediction_bounds = [
            detection.bbox
            for detection in valid_predictions
            if detection.bbox is not None
        ]

        matching = match_text_regions(
            [region.bbox for region in annotation.text_regions],
            prediction_bounds,
            self.iou_threshold,
        )

        matches = {match.annotation_index: match for match in matching.matches}

        retained_indices = set(prediction.retained_indices)

        exclusion_reasons = dict(prediction.exclusion_reasons)

        recognition_results = []
        end_to_end_results = []
        context_references = []
        context_predictions = []
        region_results = []

        indirect_retained = 0
        indirect_matched = 0
        uncertain_matched = 0

        for index, region in enumerate(annotation.text_regions):
            match = matches.get(index)
            recognition = None
            failures = []

            if match is None:
                failures.append("unmatched_annotation")

                if region.is_readable:
                    end_to_end_results.append(
                        evaluate_transcription(
                            region.transcription,
                            "",
                            self.case_sensitive,
                        )
                    )

                region_results.append(
                    RegionEvaluation(
                        annotation_index=index,
                        evidence_index=None,
                        transcription=region.transcription,
                        predicted_text=None,
                        legibility=region.legibility,
                        role=region.role,
                        script=region.script,
                        geographic_use=region.geographic_use,
                        iou=None,
                        retained=None,
                        recognition=None,
                        exclusion_reason=None,
                        failure_categories=tuple(failures),
                    )
                )

                continue

            detection = valid_predictions[match.prediction_index]

            retained = detection.evidence_index in retained_indices

            if region.is_readable:
                recognition = evaluate_transcription(
                    region.transcription,
                    detection.text,
                    self.case_sensitive,
                )

                recognition_results.append(recognition)
                end_to_end_results.append(recognition)

                if not recognition.exact_match:
                    failures.append("recognition_mismatch")

            if region.geographic_use in {"direct", "none"}:
                expected_retention = region.geographic_use == "direct"

                context_references.append(expected_retention)
                context_predictions.append(retained)

                if expected_retention and not retained:
                    failures.append("direct_evidence_excluded")

                if not expected_retention and retained:
                    failures.append("non_geographic_text_retained")

            elif region.geographic_use == "indirect":
                indirect_matched += 1
                indirect_retained += int(retained)

            else:
                uncertain_matched += 1

            if region.geographic_use == "direct":
                expected_entities = [
                    GeographicEntityKey(
                        entity_type=referent.entity_type,
                        country_code=referent.country_code,
                        name=referent.name,
                        entity_id=referent.entity_id,
                    )
                    for referent in region.referents
                ]

                linked_interpretations = [
                    item
                    for item in prediction.interpretations
                    if detection.evidence_index in item.evidence_indices
                ]

                for expected in expected_entities:
                    relevant = [
                        item
                        for item in linked_interpretations
                        if entities_match(expected, item.entity)
                    ]

                    active = [
                        item
                        for item in relevant
                        if item.status in {"accepted", "rejected"}
                    ]

                    accepted = [item for item in active if item.status == "accepted"]

                    if not active:
                        if relevant:
                            failures.append("correct_entity_suppressed")
                        else:
                            failures.append("correct_entity_not_retrieved")

                    elif not accepted:
                        failures.append("correct_entity_rejected")

            region_results.append(
                RegionEvaluation(
                    annotation_index=index,
                    evidence_index=detection.evidence_index,
                    transcription=region.transcription,
                    predicted_text=detection.text,
                    legibility=region.legibility,
                    role=region.role,
                    script=region.script,
                    geographic_use=region.geographic_use,
                    iou=match.iou,
                    retained=retained,
                    recognition=recognition,
                    exclusion_reason=exclusion_reasons.get(detection.evidence_index),
                    failure_categories=tuple(dict.fromkeys(failures)),
                )
            )

        references = annotation_entities(annotation)

        return ImageTextEvaluation(
            image_id=annotation.image_id,
            annotation_status=annotation.annotation_status,
            matching=matching,
            regions=tuple(region_results),
            recognition_results=tuple(recognition_results),
            end_to_end_recognition_results=tuple(end_to_end_results),
            context_metrics=evaluate_binary_classification(
                context_references,
                context_predictions,
            ),
            retrieved_entities=evaluate_geographic_entities(
                references,
                prediction.retrieved_entities,
            ),
            accepted_entities=evaluate_geographic_entities(
                references,
                prediction.accepted_entities,
            ),
            prediction=prediction,
            unmatched_evidence_indices=tuple(
                valid_predictions[index].evidence_index
                for index in matching.unmatched_prediction_indices
            ),
            invalid_geometry_indices=tuple(
                detection.evidence_index
                for detection in prediction.detections
                if detection.bbox is None
            ),
            indirect_retained_count=indirect_retained,
            indirect_matched_count=indirect_matched,
            uncertain_matched_count=uncertain_matched,
        )
