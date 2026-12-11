from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite

from shapely.geometry import GeometryCollection, LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadAnnotationPolygon,
    RoadMarkingAnnotation,
)

DEFAULT_MARKING_TOLERANCE_FRACTION = 0.005
DEFAULT_MARKING_MATCH_THRESHOLD = 0.5

EVALUABLE_VISIBILITY_VALUES = frozenset(
    {
        "visible",
        "absent",
    }
)


def _safe_ratio(
    numerator: float,
    denominator: float,
) -> float | None:
    if denominator == 0.0:
        return None

    return numerator / denominator


def _validate_fraction(
    value: float,
    name: str,
) -> None:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ValueError(f"{name} must be numeric")

    if not isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1]")


def _validate_nonnegative(
    value: float,
    name: str,
) -> None:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ValueError(f"{name} must be numeric")

    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ImageDimensions:
    width: int
    height: int

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("Image width must be a positive integer")

        if type(self.height) is not int or self.height <= 0:
            raise ValueError("Image height must be a positive integer")

    @property
    def diagonal(self) -> float:
        return hypot(self.width, self.height)


@dataclass(frozen=True, slots=True)
class RoadSpatialConfiguration:
    marking_tolerance_fraction: float = DEFAULT_MARKING_TOLERANCE_FRACTION

    marking_match_threshold: float = DEFAULT_MARKING_MATCH_THRESHOLD

    def __post_init__(self) -> None:
        _validate_fraction(
            self.marking_tolerance_fraction,
            "Marking tolerance fraction",
        )

        _validate_fraction(
            self.marking_match_threshold,
            "Marking match threshold",
        )

    def tolerance_pixels(
        self,
        dimensions: ImageDimensions,
    ) -> float:
        return dimensions.diagonal * self.marking_tolerance_fraction


@dataclass(frozen=True, slots=True)
class RoadSurfaceMetrics:
    intersection_area: float
    false_positive_area: float
    false_negative_area: float

    def __post_init__(self) -> None:
        for name, value in (
            ("Intersection area", self.intersection_area),
            ("False-positive area", self.false_positive_area),
            ("False-negative area", self.false_negative_area),
        ):
            _validate_nonnegative(value, name)

        if self.union_area > 1.0 + 1e-9:
            raise ValueError("Normalized union area must not exceed one")

    @property
    def annotation_area(self) -> float:
        return self.intersection_area + self.false_negative_area

    @property
    def prediction_area(self) -> float:
        return self.intersection_area + self.false_positive_area

    @property
    def union_area(self) -> float:
        return (
            self.intersection_area + self.false_positive_area + self.false_negative_area
        )

    @property
    def true_negative_area(self) -> float:
        return max(0.0, 1.0 - self.union_area)

    @property
    def iou(self) -> float | None:
        return _safe_ratio(
            self.intersection_area,
            self.union_area,
        )

    @property
    def dice(self) -> float | None:
        return _safe_ratio(
            2.0 * self.intersection_area,
            self.annotation_area + self.prediction_area,
        )

    @property
    def precision(self) -> float | None:
        return _safe_ratio(
            self.intersection_area,
            self.prediction_area,
        )

    @property
    def recall(self) -> float | None:
        return _safe_ratio(
            self.intersection_area,
            self.annotation_area,
        )

    @property
    def is_correctly_empty(self) -> bool:
        return self.annotation_area == 0.0 and self.prediction_area == 0.0


def _polygon_union(
    polygons: Sequence[RoadAnnotationPolygon],
) -> BaseGeometry:
    if not polygons:
        return GeometryCollection()

    geometries = []

    for polygon in polygons:
        if not isinstance(
            polygon,
            RoadAnnotationPolygon,
        ):
            raise ValueError("Expected RoadAnnotationPolygon geometry")

        geometry = polygon.to_polygon()

        if not geometry.is_valid or geometry.is_empty or geometry.area <= 0.0:
            raise ValueError("Invalid road polygon")

        geometries.append(geometry)

    return unary_union(geometries)


def evaluate_road_surface(
    annotations: Sequence[RoadAnnotationPolygon],
    predictions: Sequence[RoadAnnotationPolygon],
) -> RoadSurfaceMetrics:
    """Evaluate normalized road surface geometry."""

    annotation_geometry = _polygon_union(annotations)
    prediction_geometry = _polygon_union(predictions)

    intersection = annotation_geometry.intersection(prediction_geometry)

    false_positive = prediction_geometry.difference(annotation_geometry)

    false_negative = annotation_geometry.difference(prediction_geometry)

    return RoadSurfaceMetrics(
        intersection_area=float(intersection.area),
        false_positive_area=float(false_positive.area),
        false_negative_area=float(false_negative.area),
    )


@dataclass(frozen=True, slots=True)
class MarkingLocalizationMetrics:
    annotation_length_pixels: float
    prediction_length_pixels: float
    covered_annotation_length_pixels: float
    covered_prediction_length_pixels: float
    tolerance_pixels: float

    def __post_init__(self) -> None:
        for name, value in (
            (
                "Annotation length",
                self.annotation_length_pixels,
            ),
            (
                "Prediction length",
                self.prediction_length_pixels,
            ),
            (
                "Covered annotation length",
                self.covered_annotation_length_pixels,
            ),
            (
                "Covered prediction length",
                self.covered_prediction_length_pixels,
            ),
            (
                "Tolerance",
                self.tolerance_pixels,
            ),
        ):
            _validate_nonnegative(value, name)

        if self.tolerance_pixels <= 0.0:
            raise ValueError("Tolerance must be positive")

        if self.covered_annotation_length_pixels > self.annotation_length_pixels:
            raise ValueError("Covered annotation length exceeds total length")

        if self.covered_prediction_length_pixels > self.prediction_length_pixels:
            raise ValueError("Covered prediction length exceeds total length")

    @property
    def precision(self) -> float | None:
        return _safe_ratio(
            self.covered_prediction_length_pixels,
            self.prediction_length_pixels,
        )

    @property
    def recall(self) -> float | None:
        return _safe_ratio(
            self.covered_annotation_length_pixels,
            self.annotation_length_pixels,
        )

    @property
    def f1(self) -> float | None:
        if (
            self.annotation_length_pixels == 0.0
            and self.prediction_length_pixels == 0.0
        ):
            return None

        precision = self.precision or 0.0
        recall = self.recall or 0.0

        if precision + recall == 0.0:
            return 0.0

        return 2.0 * precision * recall / (precision + recall)

    @property
    def unmatched_annotation_length_pixels(self) -> float:
        return self.annotation_length_pixels - self.covered_annotation_length_pixels

    @property
    def unmatched_prediction_length_pixels(self) -> float:
        return self.prediction_length_pixels - self.covered_prediction_length_pixels

    @property
    def is_correctly_empty(self) -> bool:
        return (
            self.annotation_length_pixels == 0.0
            and self.prediction_length_pixels == 0.0
        )


def _marking_geometry(
    marking: RoadMarkingAnnotation,
    dimensions: ImageDimensions,
) -> BaseGeometry:
    if not isinstance(
        marking,
        RoadMarkingAnnotation,
    ):
        raise ValueError("Expected RoadMarkingAnnotation geometry")

    lines = []

    for polyline in marking.polylines:
        coordinates = [
            (
                point.x * dimensions.width,
                point.y * dimensions.height,
            )
            for point in polyline.points
        ]

        line = LineString(coordinates)

        if not line.is_valid or line.is_empty or line.length <= 0.0:
            raise ValueError("Invalid road marking polyline")

        lines.append(line)

    if not lines:
        raise ValueError("Road marking must contain line geometry")

    return unary_union(lines)


def _covered_length(
    geometry: BaseGeometry,
    reference: BaseGeometry,
    tolerance_pixels: float,
) -> float:
    if geometry.is_empty or reference.is_empty:
        return 0.0

    tolerance_region = reference.buffer(
        tolerance_pixels,
        quad_segs=32,
    )

    covered = geometry.intersection(tolerance_region)

    return min(
        float(geometry.length),
        max(0.0, float(covered.length)),
    )


def _evaluate_line_geometries(
    annotation_geometry: BaseGeometry,
    prediction_geometry: BaseGeometry,
    tolerance_pixels: float,
) -> MarkingLocalizationMetrics:
    annotation_length = float(annotation_geometry.length)

    prediction_length = float(prediction_geometry.length)

    covered_annotation = _covered_length(
        annotation_geometry,
        prediction_geometry,
        tolerance_pixels,
    )

    covered_prediction = _covered_length(
        prediction_geometry,
        annotation_geometry,
        tolerance_pixels,
    )

    return MarkingLocalizationMetrics(
        annotation_length_pixels=annotation_length,
        prediction_length_pixels=prediction_length,
        covered_annotation_length_pixels=covered_annotation,
        covered_prediction_length_pixels=covered_prediction,
        tolerance_pixels=tolerance_pixels,
    )


def evaluate_marking_localization(
    annotations: Sequence[RoadMarkingAnnotation],
    predictions: Sequence[RoadMarkingAnnotation],
    dimensions: ImageDimensions,
    configuration: RoadSpatialConfiguration | None = None,
) -> MarkingLocalizationMetrics:
    """Evaluate aggregate marking centerline coverage."""

    configuration = configuration or RoadSpatialConfiguration()

    tolerance = configuration.tolerance_pixels(dimensions)

    annotation_geometry = unary_union(
        [_marking_geometry(marking, dimensions) for marking in annotations]
    )

    prediction_geometry = unary_union(
        [_marking_geometry(marking, dimensions) for marking in predictions]
    )

    return _evaluate_line_geometries(
        annotation_geometry,
        prediction_geometry,
        tolerance,
    )


@dataclass(frozen=True, slots=True)
class RoadMarkingMatch:
    annotation_index: int
    prediction_index: int
    localization: MarkingLocalizationMetrics

    @property
    def score(self) -> float:
        return self.localization.f1 or 0.0


@dataclass(frozen=True, slots=True)
class RoadMarkingMatchingResult:
    matches: tuple[RoadMarkingMatch, ...]
    unmatched_annotation_indices: tuple[int, ...]
    unmatched_prediction_indices: tuple[int, ...]
    match_threshold: float
    tolerance_pixels: float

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
    def annotation_count(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def prediction_count(self) -> int:
        return self.true_positives + self.false_positives

    @property
    def precision(self) -> float | None:
        return _safe_ratio(
            self.true_positives,
            self.prediction_count,
        )

    @property
    def recall(self) -> float | None:
        return _safe_ratio(
            self.true_positives,
            self.annotation_count,
        )

    @property
    def f1(self) -> float | None:
        return _safe_ratio(
            2 * self.true_positives,
            self.annotation_count + self.prediction_count,
        )

    @property
    def mean_matched_score(self) -> float | None:
        return _safe_ratio(
            sum(match.score for match in self.matches),
            len(self.matches),
        )

    @property
    def is_correctly_empty(self) -> bool:
        return self.annotation_count == 0 and self.prediction_count == 0


def _validate_marking_ids(
    markings: Sequence[RoadMarkingAnnotation],
    name: str,
) -> None:
    identifiers = [marking.marking_id for marking in markings]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Duplicate {name} marking IDs")


def match_road_markings(
    annotations: Sequence[RoadMarkingAnnotation],
    predictions: Sequence[RoadMarkingAnnotation],
    dimensions: ImageDimensions,
    configuration: RoadSpatialConfiguration | None = None,
) -> RoadMarkingMatchingResult:
    """Find a maximum-cardinality one-to-one matching."""

    configuration = configuration or RoadSpatialConfiguration()

    _validate_marking_ids(
        annotations,
        "annotation",
    )

    _validate_marking_ids(
        predictions,
        "prediction",
    )

    tolerance = configuration.tolerance_pixels(dimensions)

    threshold = configuration.marking_match_threshold

    annotation_geometries = [
        _marking_geometry(marking, dimensions) for marking in annotations
    ]

    prediction_geometries = [
        _marking_geometry(marking, dimensions) for marking in predictions
    ]

    adjacency: dict[
        int,
        list[tuple[int, float]],
    ] = {}

    pair_metrics: dict[
        tuple[int, int],
        MarkingLocalizationMetrics,
    ] = {}

    for annotation_index, annotation in enumerate(annotation_geometries):
        eligible = []

        for prediction_index, prediction in enumerate(prediction_geometries):
            localization = _evaluate_line_geometries(
                annotation,
                prediction,
                tolerance,
            )

            score = localization.f1 or 0.0

            if score >= threshold:
                eligible.append((prediction_index, score))

                pair_metrics[(annotation_index, prediction_index)] = localization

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

            if owner is None or augment(
                owner,
                visited_predictions,
            ):
                prediction_owners[prediction_index] = annotation_index

                return True

        return False

    annotation_order = sorted(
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

    for annotation_index in annotation_order:
        augment(annotation_index, set())

    matches = tuple(
        sorted(
            (
                RoadMarkingMatch(
                    annotation_index=annotation_index,
                    prediction_index=prediction_index,
                    localization=pair_metrics[
                        (
                            annotation_index,
                            prediction_index,
                        )
                    ],
                )
                for prediction_index, annotation_index in prediction_owners.items()
            ),
            key=lambda match: match.annotation_index,
        )
    )

    matched_annotations = {match.annotation_index for match in matches}

    matched_predictions = {match.prediction_index for match in matches}

    return RoadMarkingMatchingResult(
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
        match_threshold=threshold,
        tolerance_pixels=tolerance,
    )


@dataclass(frozen=True, slots=True)
class ImageRoadSpatialEvaluation:
    image_id: str
    dimensions: ImageDimensions
    configuration: RoadSpatialConfiguration
    road_surface: RoadSurfaceMetrics | None
    marking_localization: MarkingLocalizationMetrics | None
    marking_matching: RoadMarkingMatchingResult | None
    road_status: str
    marking_status: str

    @property
    def road_evaluated(self) -> bool:
        return self.road_surface is not None

    @property
    def markings_evaluated(self) -> bool:
        return (
            self.marking_localization is not None and self.marking_matching is not None
        )


def _evaluation_status(
    visibility: str,
    predictions_available: bool,
) -> str:
    if visibility not in EVALUABLE_VISIBILITY_VALUES:
        return f"excluded_{visibility}"

    if not predictions_available:
        return "missing_prediction"

    return "evaluated"


def evaluate_image_road_spatial(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    predicted_road_polygons: (Sequence[RoadAnnotationPolygon] | None),
    predicted_markings: (Sequence[RoadMarkingAnnotation] | None),
    configuration: RoadSpatialConfiguration | None = None,
) -> ImageRoadSpatialEvaluation:
    """Evaluate spatial predictions against a verified image."""

    if not annotation.is_verified:
        raise ValueError("Spatial evaluation requires verified annotations")

    configuration = configuration or RoadSpatialConfiguration()

    road_status = _evaluation_status(
        annotation.road_visibility,
        predicted_road_polygons is not None,
    )

    marking_status = _evaluation_status(
        annotation.marking_visibility,
        predicted_markings is not None,
    )

    road_surface = None
    marking_localization = None
    marking_matching = None

    if road_status == "evaluated" and predicted_road_polygons is not None:
        road_surface = evaluate_road_surface(
            annotations=tuple(region.polygon for region in annotation.road_regions),
            predictions=predicted_road_polygons,
        )

    if marking_status == "evaluated" and predicted_markings is not None:
        marking_localization = evaluate_marking_localization(
            annotations=annotation.road_markings,
            predictions=predicted_markings,
            dimensions=dimensions,
            configuration=configuration,
        )

        marking_matching = match_road_markings(
            annotations=annotation.road_markings,
            predictions=predicted_markings,
            dimensions=dimensions,
            configuration=configuration,
        )

    return ImageRoadSpatialEvaluation(
        image_id=annotation.image_id,
        dimensions=dimensions,
        configuration=configuration,
        road_surface=road_surface,
        marking_localization=marking_localization,
        marking_matching=marking_matching,
        road_status=road_status,
        marking_status=marking_status,
    )
