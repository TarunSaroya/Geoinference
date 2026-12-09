import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.evaluation.text_annotation import AnnotationBounds


@dataclass(frozen=True, slots=True)
class TextRegionMatch:
    annotation_index: int
    prediction_index: int
    iou: float


@dataclass(frozen=True, slots=True)
class TextRegionMatchingResult:
    matches: tuple[TextRegionMatch, ...]
    unmatched_annotation_indices: tuple[int, ...]
    unmatched_prediction_indices: tuple[int, ...]
    iou_threshold: float

    @property
    def true_positives(self) -> int:
        return len(self.matches)

    @property
    def false_positives(self) -> int:
        return len(self.unmatched_prediction_indices)

    @property
    def false_negatives(self) -> int:
        return len(self.unmatched_annotation_indices)

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        denominator = self.precision + self.recall

        if not denominator:
            return 0.0

        return 2 * self.precision * self.recall / denominator

    @property
    def mean_iou(self) -> float:
        if not self.matches:
            return 0.0

        return sum(match.iou for match in self.matches) / len(self.matches)


def validate_bounds(bounds: AnnotationBounds) -> None:
    coordinates = bounds.as_tuple()

    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Bounding box coordinates must be finite")

    if not all(0.0 <= value <= 1.0 for value in coordinates):
        raise ValueError("Bounding box coordinates must be between 0 and 1")

    if bounds.width <= 0.0 or bounds.height <= 0.0:
        raise ValueError("Bounding box must have positive width and height")


def intersection_over_union(
    first: AnnotationBounds,
    second: AnnotationBounds,
) -> float:
    validate_bounds(first)
    validate_bounds(second)

    intersection_width = max(
        0.0,
        min(first.x_max, second.x_max) - max(first.x_min, second.x_min),
    )

    intersection_height = max(
        0.0,
        min(first.y_max, second.y_max) - max(first.y_min, second.y_min),
    )

    intersection = intersection_width * intersection_height
    union = first.area + second.area - intersection

    if union <= 0.0:
        return 0.0

    return min(1.0, intersection / union)


def match_text_regions(
    annotations: Sequence[AnnotationBounds],
    predictions: Sequence[AnnotationBounds],
    iou_threshold: float = 0.5,
) -> TextRegionMatchingResult:
    if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be finite and in (0, 1]")

    for bounds in annotations:
        validate_bounds(bounds)

    for bounds in predictions:
        validate_bounds(bounds)

    adjacency: dict[int, list[tuple[int, float]]] = {}
    overlaps: dict[tuple[int, int], float] = {}

    for annotation_index, annotation in enumerate(annotations):
        eligible = []

        for prediction_index, prediction in enumerate(predictions):
            iou = intersection_over_union(annotation, prediction)

            if iou >= iou_threshold:
                eligible.append((prediction_index, iou))
                overlaps[(annotation_index, prediction_index)] = iou

        eligible.sort(key=lambda item: (-item[1], item[0]))
        adjacency[annotation_index] = eligible

    prediction_owners: dict[int, int] = {}

    def augment(
        annotation_index: int,
        visited_predictions: set[int],
    ) -> bool:
        for prediction_index, _ in adjacency[annotation_index]:
            if prediction_index in visited_predictions:
                continue

            visited_predictions.add(prediction_index)

            owner = prediction_owners.get(prediction_index)

            if owner is None or augment(owner, visited_predictions):
                prediction_owners[prediction_index] = annotation_index
                return True

        return False

    annotation_order = sorted(
        range(len(annotations)),
        key=lambda index: (
            len(adjacency[index]),
            -max(
                (iou for _, iou in adjacency[index]),
                default=0.0,
            ),
            index,
        ),
    )

    for annotation_index in annotation_order:
        augment(annotation_index, set())

    matches = tuple(
        sorted(
            (
                TextRegionMatch(
                    annotation_index=annotation_index,
                    prediction_index=prediction_index,
                    iou=overlaps[(annotation_index, prediction_index)],
                )
                for prediction_index, annotation_index in prediction_owners.items()
            ),
            key=lambda match: match.annotation_index,
        )
    )

    matched_annotations = {match.annotation_index for match in matches}

    matched_predictions = {match.prediction_index for match in matches}

    return TextRegionMatchingResult(
        matches=matches,
        unmatched_annotation_indices=tuple(
            index
            for index in range(len(annotations))
            if index not in matched_annotations
        ),
        unmatched_prediction_indices=tuple(
            index
            for index in range(len(predictions))
            if index not in matched_predictions
        ),
        iou_threshold=iou_threshold,
    )
