from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    RoadSpatialConfiguration,
    evaluate_road_surface,
    match_road_markings,
)

DEFAULT_REGION_MATCH_THRESHOLD = 0.5

ROAD_CATEGORICAL_ATTRIBUTES = (
    "road_visibility",
    "marking_visibility",
    "road_material",
    "marking_color",
    "marking_pattern",
    "marking_role",
    "driving_side",
)

EXCLUDED_REFERENCE_VALUES = frozenset(
    {
        "unknown",
        "uncertain",
        "not_visible",
        "indeterminate",
    }
)

ABSTENTION_VALUES = frozenset(
    {
        "unknown",
        "uncertain",
        "not_visible",
        "indeterminate",
    }
)

VISIBILITY_LABELS = frozenset(
    {
        "visible",
        "absent",
        "unknown",
        "uncertain",
        "not_visible",
    }
)

DRIVING_SIDE_LABELS = frozenset(
    {
        "left",
        "right",
        "unknown",
        "indeterminate",
    }
)


def _safe_ratio(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


def _validate_label(
    value: str | None,
    allowed: frozenset[str],
    name: str,
) -> None:
    if value is None:
        return

    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid {name}: {value!r}")


@dataclass(frozen=True, slots=True)
class RoadCategoricalConfiguration:
    region_match_threshold: float = DEFAULT_REGION_MATCH_THRESHOLD

    spatial_configuration: RoadSpatialConfiguration = RoadSpatialConfiguration()

    def __post_init__(self) -> None:
        value = self.region_match_threshold

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not 0.0 < value <= 1.0
        ):
            raise ValueError("Region match threshold must be finite and in (0, 1]")

        if not isinstance(
            self.spatial_configuration,
            RoadSpatialConfiguration,
        ):
            raise ValueError("Invalid spatial configuration")


@dataclass(frozen=True, slots=True)
class CategoricalObservation:
    attribute: str
    reference: str
    prediction: str | None
    detection_matched: bool = True
    prediction_available: bool = True

    def __post_init__(self) -> None:
        if self.attribute not in ROAD_CATEGORICAL_ATTRIBUTES:
            raise ValueError(f"Unsupported attribute: {self.attribute}")

        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("Reference label must be nonempty")

        if self.prediction is not None and (
            not isinstance(self.prediction, str) or not self.prediction.strip()
        ):
            raise ValueError("Prediction label must be nonempty")

        if type(self.detection_matched) is not bool:
            raise ValueError("Detection matched must be boolean")

        if type(self.prediction_available) is not bool:
            raise ValueError("Prediction availability must be boolean")

        if not self.prediction_available:
            if self.prediction is not None:
                raise ValueError("Unavailable output cannot contain a prediction")

        if not self.detection_matched and self.prediction is not None:
            raise ValueError("Unmatched detection cannot contain a classification")

    @property
    def status(self) -> str:
        if self.reference in EXCLUDED_REFERENCE_VALUES:
            return "excluded_reference"

        if not self.prediction_available:
            return "missing_prediction"

        if not self.detection_matched:
            return "missed_detection"

        if self.prediction is None or self.prediction in ABSTENTION_VALUES:
            return "abstained"

        if self.prediction == self.reference:
            return "correct"

        return "incorrect"


@dataclass(frozen=True, slots=True)
class ConfusionEntry:
    reference: str
    prediction: str
    count: int


@dataclass(frozen=True, slots=True)
class CategoricalMetrics:
    attribute: str
    correct_count: int
    incorrect_count: int
    abstained_count: int
    missed_detection_count: int
    missing_prediction_count: int
    excluded_reference_count: int
    confusion_entries: tuple[ConfusionEntry, ...] = ()

    def __post_init__(self) -> None:
        if self.attribute not in ROAD_CATEGORICAL_ATTRIBUTES:
            raise ValueError(f"Unsupported attribute: {self.attribute}")

        for count in (
            self.correct_count,
            self.incorrect_count,
            self.abstained_count,
            self.missed_detection_count,
            self.missing_prediction_count,
            self.excluded_reference_count,
        ):
            if type(count) is not int or count < 0:
                raise ValueError("Metric counts must be non-negative integers")

    @property
    def classified_count(self) -> int:
        return self.correct_count + self.incorrect_count

    @property
    def matched_count(self) -> int:
        return self.classified_count + self.abstained_count

    @property
    def evaluable_count(self) -> int:
        return (
            self.matched_count
            + self.missed_detection_count
            + self.missing_prediction_count
        )

    @property
    def total_count(self) -> int:
        return self.evaluable_count + self.excluded_reference_count

    @property
    def classification_accuracy(self) -> float | None:
        return _safe_ratio(
            self.correct_count,
            self.classified_count,
        )

    @property
    def classification_coverage(self) -> float | None:
        return _safe_ratio(
            self.classified_count,
            self.evaluable_count,
        )

    @property
    def conditional_classification_coverage(
        self,
    ) -> float | None:
        return _safe_ratio(
            self.classified_count,
            self.matched_count,
        )

    @property
    def detection_coverage(self) -> float | None:
        return _safe_ratio(
            self.matched_count,
            self.evaluable_count,
        )

    @property
    def end_to_end_accuracy(self) -> float | None:
        return _safe_ratio(
            self.correct_count,
            self.evaluable_count,
        )

    @property
    def abstention_rate(self) -> float | None:
        return _safe_ratio(
            self.abstained_count,
            self.matched_count,
        )

    @property
    def missing_prediction_rate(self) -> float | None:
        return _safe_ratio(
            self.missing_prediction_count,
            self.evaluable_count,
        )

    @property
    def reference_coverage(self) -> float | None:
        return _safe_ratio(
            self.evaluable_count,
            self.total_count,
        )


def summarize_categorical_observations(
    attribute: str,
    observations: Sequence[CategoricalObservation],
) -> CategoricalMetrics:
    if attribute not in ROAD_CATEGORICAL_ATTRIBUTES:
        raise ValueError(f"Unsupported attribute: {attribute}")

    statuses: Counter[str] = Counter()

    confusion: Counter[tuple[str, str]] = Counter()

    for observation in observations:
        if observation.attribute != attribute:
            raise ValueError(
                "Observation attribute does not match requested summary attribute"
            )

        status = observation.status

        statuses[status] += 1

        if status in ("correct", "incorrect") and observation.prediction is not None:
            confusion[
                (
                    observation.reference,
                    observation.prediction,
                )
            ] += 1

    return CategoricalMetrics(
        attribute=attribute,
        correct_count=statuses["correct"],
        incorrect_count=statuses["incorrect"],
        abstained_count=statuses["abstained"],
        missed_detection_count=statuses["missed_detection"],
        missing_prediction_count=statuses["missing_prediction"],
        excluded_reference_count=statuses["excluded_reference"],
        confusion_entries=tuple(
            ConfusionEntry(
                reference=reference,
                prediction=prediction,
                count=count,
            )
            for (reference, prediction), count in sorted(confusion.items())
        ),
    )


@dataclass(frozen=True, slots=True)
class RoadRegionMatch:
    annotation_index: int
    prediction_index: int
    iou: float


@dataclass(frozen=True, slots=True)
class RoadRegionMatchingResult:
    matches: tuple[RoadRegionMatch, ...]
    unmatched_annotation_indices: tuple[int, ...]
    unmatched_prediction_indices: tuple[int, ...]

    @property
    def true_positives(self) -> int:
        return len(self.matches)

    @property
    def false_positives(self) -> int:
        return len(self.unmatched_prediction_indices)

    @property
    def false_negatives(self) -> int:
        return len(self.unmatched_annotation_indices)


def _validate_region_ids(
    regions: Sequence[RoadRegionAnnotation],
    name: str,
) -> None:
    identifiers = []

    for region in regions:
        if not isinstance(
            region,
            RoadRegionAnnotation,
        ):
            raise ValueError("Expected RoadRegionAnnotation")

        identifiers.append(region.region_id)

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Duplicate {name} region IDs")


def match_road_regions(
    annotations: Sequence[RoadRegionAnnotation],
    predictions: Sequence[RoadRegionAnnotation],
    configuration: RoadCategoricalConfiguration | None = None,
) -> RoadRegionMatchingResult:
    """Match road regions using geometry, not material labels."""

    configuration = configuration or RoadCategoricalConfiguration()

    _validate_region_ids(
        annotations,
        "annotation",
    )

    _validate_region_ids(
        predictions,
        "prediction",
    )

    adjacency: dict[
        int,
        list[tuple[int, float]],
    ] = {}

    pair_scores: dict[
        tuple[int, int],
        float,
    ] = {}

    for annotation_index, annotation in enumerate(annotations):
        eligible = []

        for prediction_index, prediction in enumerate(predictions):
            metrics = evaluate_road_surface(
                (annotation.polygon,),
                (prediction.polygon,),
            )

            score = metrics.iou or 0.0

            if score >= configuration.region_match_threshold:
                eligible.append((prediction_index, score))

                pair_scores[(annotation_index, prediction_index)] = score

        eligible.sort(key=lambda item: (-item[1], item[0]))

        adjacency[annotation_index] = eligible

    owners: dict[int, int] = {}

    def augment(
        annotation_index: int,
        visited: set[int],
    ) -> bool:
        for prediction_index, _ in adjacency[annotation_index]:
            if prediction_index in visited:
                continue

            visited.add(prediction_index)

            owner = owners.get(prediction_index)

            if owner is None or augment(
                owner,
                visited,
            ):
                owners[prediction_index] = annotation_index
                return True

        return False

    order = sorted(
        range(len(annotations)),
        key=lambda index: (
            len(adjacency[index]),
            -max(
                (score for _, score in adjacency[index]),
                default=0.0,
            ),
            index,
        ),
    )

    for annotation_index in order:
        augment(annotation_index, set())

    matches = tuple(
        sorted(
            (
                RoadRegionMatch(
                    annotation_index=annotation_index,
                    prediction_index=prediction_index,
                    iou=pair_scores[
                        (
                            annotation_index,
                            prediction_index,
                        )
                    ],
                )
                for prediction_index, annotation_index in owners.items()
            ),
            key=lambda match: match.annotation_index,
        )
    )

    matched_annotations = {match.annotation_index for match in matches}

    matched_predictions = {match.prediction_index for match in matches}

    return RoadRegionMatchingResult(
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
    )


@dataclass(frozen=True, slots=True)
class ImageRoadCategoricalEvaluation:
    image_id: str
    configuration: RoadCategoricalConfiguration
    observations: tuple[CategoricalObservation, ...]
    region_status: str
    marking_status: str
    unmatched_predicted_region_count: int
    unmatched_predicted_marking_count: int

    def get_metrics(
        self,
        attribute: str,
    ) -> CategoricalMetrics:
        return summarize_categorical_observations(
            attribute,
            tuple(
                observation
                for observation in self.observations
                if observation.attribute == attribute
            ),
        )

    @property
    def metrics(self) -> tuple[CategoricalMetrics, ...]:
        return tuple(
            self.get_metrics(attribute) for attribute in ROAD_CATEGORICAL_ATTRIBUTES
        )


def _image_observation(
    attribute: str,
    reference: str,
    prediction: str | None,
) -> CategoricalObservation:
    return CategoricalObservation(
        attribute=attribute,
        reference=reference,
        prediction=prediction,
        prediction_available=prediction is not None,
    )


def _geometry_status(
    visibility: str,
    predictions_available: bool,
) -> str:
    if visibility not in ("visible", "absent"):
        return f"excluded_{visibility}"

    if not predictions_available:
        return "missing_prediction"

    return "evaluated"


def evaluate_image_road_categorical(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    predicted_road_visibility: str | None = None,
    predicted_marking_visibility: str | None = None,
    predicted_regions: (Sequence[RoadRegionAnnotation] | None) = None,
    predicted_markings: (Sequence[RoadMarkingAnnotation] | None) = None,
    predicted_driving_side: str | None = None,
    configuration: RoadCategoricalConfiguration | None = None,
) -> ImageRoadCategoricalEvaluation:
    """Evaluate road attributes against verified annotations."""

    if not annotation.is_verified:
        raise ValueError("Categorical evaluation requires verified annotations")

    configuration = configuration or RoadCategoricalConfiguration()

    _validate_label(
        predicted_road_visibility,
        VISIBILITY_LABELS,
        "road visibility",
    )

    _validate_label(
        predicted_marking_visibility,
        VISIBILITY_LABELS,
        "marking visibility",
    )

    _validate_label(
        predicted_driving_side,
        DRIVING_SIDE_LABELS,
        "driving side",
    )

    observations = [
        _image_observation(
            "road_visibility",
            annotation.road_visibility,
            predicted_road_visibility,
        ),
        _image_observation(
            "marking_visibility",
            annotation.marking_visibility,
            predicted_marking_visibility,
        ),
        _image_observation(
            "driving_side",
            annotation.driving_side.side,
            predicted_driving_side,
        ),
    ]

    region_status = _geometry_status(
        annotation.road_visibility,
        predicted_regions is not None,
    )

    marking_status = _geometry_status(
        annotation.marking_visibility,
        predicted_markings is not None,
    )

    region_matches: dict[int, int] = {}
    marking_matches: dict[int, int] = {}

    unmatched_region_count = 0
    unmatched_marking_count = 0

    if region_status == "evaluated" and predicted_regions is not None:
        matching = match_road_regions(
            annotation.road_regions,
            predicted_regions,
            configuration,
        )

        region_matches = {
            match.annotation_index: match.prediction_index for match in matching.matches
        }

        unmatched_region_count = matching.false_positives

    if marking_status == "evaluated" and predicted_markings is not None:
        matching = match_road_markings(
            annotation.road_markings,
            predicted_markings,
            dimensions,
            configuration.spatial_configuration,
        )

        marking_matches = {
            match.annotation_index: match.prediction_index for match in matching.matches
        }

        unmatched_marking_count = matching.false_positives

    for index, region in enumerate(annotation.road_regions):
        prediction_index = region_matches.get(index)

        prediction = None

        if prediction_index is not None and predicted_regions is not None:
            prediction = predicted_regions[prediction_index].material

        reference = region.material

        if region_status.startswith("excluded_"):
            reference = "uncertain"

        observations.append(
            CategoricalObservation(
                attribute="road_material",
                reference=reference,
                prediction=prediction,
                detection_matched=(prediction_index is not None),
                prediction_available=(predicted_regions is not None),
            )
        )

    for index, marking in enumerate(annotation.road_markings):
        prediction_index = marking_matches.get(index)

        predicted_marking = None

        if prediction_index is not None and predicted_markings is not None:
            predicted_marking = predicted_markings[prediction_index]

        for attribute, field in (
            ("marking_color", "color"),
            ("marking_pattern", "pattern"),
            ("marking_role", "role"),
        ):
            reference = getattr(marking, field)

            if marking_status.startswith("excluded_"):
                reference = "uncertain"

            prediction = (
                getattr(predicted_marking, field)
                if predicted_marking is not None
                else None
            )

            observations.append(
                CategoricalObservation(
                    attribute=attribute,
                    reference=reference,
                    prediction=prediction,
                    detection_matched=(prediction_index is not None),
                    prediction_available=(predicted_markings is not None),
                )
            )

    return ImageRoadCategoricalEvaluation(
        image_id=annotation.image_id,
        configuration=configuration,
        observations=tuple(observations),
        region_status=region_status,
        marking_status=marking_status,
        unmatched_predicted_region_count=(unmatched_region_count),
        unmatched_predicted_marking_count=(unmatched_marking_count),
    )


@dataclass(frozen=True, slots=True)
class DatasetRoadCategoricalEvaluation:
    image_count: int
    configuration: RoadCategoricalConfiguration
    metrics: tuple[CategoricalMetrics, ...]
    region_status_counts: tuple[tuple[str, int], ...]
    marking_status_counts: tuple[tuple[str, int], ...]
    unmatched_predicted_region_count: int
    unmatched_predicted_marking_count: int

    def get_metrics(
        self,
        attribute: str,
    ) -> CategoricalMetrics:
        for metrics in self.metrics:
            if metrics.attribute == attribute:
                return metrics

        raise ValueError(f"Unsupported attribute: {attribute}")


def evaluate_dataset_road_categorical(
    evaluations: Sequence[ImageRoadCategoricalEvaluation],
) -> DatasetRoadCategoricalEvaluation:
    """Aggregate categorical observations across images."""

    if not evaluations:
        raise ValueError("At least one image evaluation is required")

    identifiers = [evaluation.image_id for evaluation in evaluations]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate image evaluations")

    configuration = evaluations[0].configuration

    if any(evaluation.configuration != configuration for evaluation in evaluations):
        raise ValueError("Cannot aggregate different configurations")

    observations = tuple(
        observation
        for evaluation in evaluations
        for observation in evaluation.observations
    )

    metrics = tuple(
        summarize_categorical_observations(
            attribute,
            tuple(
                observation
                for observation in observations
                if observation.attribute == attribute
            ),
        )
        for attribute in ROAD_CATEGORICAL_ATTRIBUTES
    )

    region_status_counts = Counter(
        evaluation.region_status for evaluation in evaluations
    )

    marking_status_counts = Counter(
        evaluation.marking_status for evaluation in evaluations
    )

    return DatasetRoadCategoricalEvaluation(
        image_count=len(evaluations),
        configuration=configuration,
        metrics=metrics,
        region_status_counts=tuple(sorted(region_status_counts.items())),
        marking_status_counts=tuple(sorted(marking_status_counts.items())),
        unmatched_predicted_region_count=sum(
            evaluation.unmatched_predicted_region_count for evaluation in evaluations
        ),
        unmatched_predicted_marking_count=sum(
            evaluation.unmatched_predicted_marking_count for evaluation in evaluations
        ),
    )
