from dataclasses import dataclass
from math import isfinite

from src.core.result import ExtractorResult
from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadAnnotationPolygon,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)
from src.evaluation.road_categorical_metrics import (
    ImageRoadCategoricalEvaluation,
    RoadCategoricalConfiguration,
    evaluate_image_road_categorical,
)
from src.evaluation.road_spatial_metrics import (
    ImageDimensions,
    ImageRoadSpatialEvaluation,
    evaluate_image_road_spatial,
)

BASELINE_NAME = "legacy_road_extractor"

UNSUPPORTED_FEATURES = (
    "road_visibility",
    "road_surface",
    "road_material",
    "marking_visibility",
    "marking_localization",
    "marking_detection",
    "marking_color",
    "marking_pattern",
    "marking_role",
    "driving_side",
)


def _validate_count(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_number(
    value: float,
    name: str,
    nonnegative: bool = True,
) -> None:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ValueError(f"{name} must be numeric")

    if not isfinite(value):
        raise ValueError(f"{name} must be finite")

    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, slots=True)
class RoadBaselineDiagnostics:
    line_count: int
    mean_line_length: float
    weighted_line_angle: float
    line_density: float

    mean_brightness: float
    brightness_std: float
    mean_saturation: float
    mean_value: float

    marking_candidate_count: int
    left_candidate_count: int
    center_candidate_count: int
    right_candidate_count: int

    execution_time_ms: float

    def __post_init__(self) -> None:
        for name in (
            "line_count",
            "marking_candidate_count",
            "left_candidate_count",
            "center_candidate_count",
            "right_candidate_count",
        ):
            _validate_count(getattr(self, name), name)

        for name in (
            "mean_line_length",
            "line_density",
            "mean_brightness",
            "brightness_std",
            "mean_saturation",
            "mean_value",
            "execution_time_ms",
        ):
            _validate_number(getattr(self, name), name)

        _validate_number(
            self.weighted_line_angle,
            "weighted_line_angle",
            nonnegative=False,
        )

        if not -180 <= self.weighted_line_angle <= 180:
            raise ValueError("Weighted line angle is outside its valid range")

        for name in (
            "mean_brightness",
            "mean_saturation",
            "mean_value",
        ):
            if getattr(self, name) > 255:
                raise ValueError(f"{name} must not exceed 255")

        if self.marking_candidate_count > 30:
            raise ValueError("Legacy marking candidate limit exceeded")

        if (
            self.left_candidate_count
            + self.center_candidate_count
            + self.right_candidate_count
            != self.marking_candidate_count
        ):
            raise ValueError("Marking candidate distribution is inconsistent")

    @property
    def has_detected_lines(self) -> bool:
        return self.line_count > 0

    @property
    def has_marking_candidates(self) -> bool:
        return self.marking_candidate_count > 0


@dataclass(frozen=True, slots=True)
class RoadBaselinePrediction:
    diagnostics: RoadBaselineDiagnostics

    @property
    def source(self) -> str:
        return BASELINE_NAME

    @property
    def unsupported_features(self) -> tuple[str, ...]:
        return UNSUPPORTED_FEATURES

    @property
    def road_visibility(self) -> str | None:
        return None

    @property
    def road_regions(
        self,
    ) -> tuple[RoadRegionAnnotation, ...] | None:
        return None

    @property
    def road_polygons(
        self,
    ) -> tuple[RoadAnnotationPolygon, ...] | None:
        return None

    @property
    def marking_visibility(self) -> str | None:
        return None

    @property
    def road_markings(
        self,
    ) -> tuple[RoadMarkingAnnotation, ...] | None:
        return None

    @property
    def driving_side(self) -> str | None:
        return None


@dataclass(frozen=True, slots=True)
class RoadBaselineImageEvaluation:
    prediction: RoadBaselinePrediction
    spatial: ImageRoadSpatialEvaluation
    categorical: ImageRoadCategoricalEvaluation

    def __post_init__(self) -> None:
        if self.spatial.image_id != self.categorical.image_id:
            raise ValueError("Evaluation image identities do not match")

    @property
    def image_id(self) -> str:
        return self.spatial.image_id

    @property
    def execution_time_ms(self) -> float:
        return self.prediction.diagnostics.execution_time_ms


def adapt_road_baseline(
    result: ExtractorResult,
    execution_time_ms: float | None = None,
) -> RoadBaselinePrediction:
    """Preserve legacy diagnostics without inventing road predictions."""

    if result.extractor != "road":
        raise ValueError("Expected a road extractor result")

    if not result.success:
        raise ValueError("Cannot adapt an unsuccessful road extraction")

    if execution_time_ms is None:
        execution_time_ms = result.execution_time_ms

    try:
        data = result.data
        surface = data["surface_features"]
        marking = data["lane_marking_analysis"]
        distribution = marking["spatial_distribution"]

        if marking["method"] != "bright_low_saturation_regions":
            raise ValueError("Unexpected legacy marking detection method")

        line_count = data["line_count"]
        candidate_count = marking["candidate_count"]

        if line_count != len(data["lines"]):
            raise ValueError("Line count does not match detected lines")

        if candidate_count != len(marking["candidates"]):
            raise ValueError("Candidate count does not match marking candidates")

        diagnostics = RoadBaselineDiagnostics(
            line_count=line_count,
            mean_line_length=data["mean_line_length"],
            weighted_line_angle=data["weighted_line_angle"],
            line_density=data["line_density"],
            mean_brightness=surface["mean_brightness"],
            brightness_std=surface["brightness_std"],
            mean_saturation=surface["mean_saturation"],
            mean_value=surface["mean_value"],
            marking_candidate_count=candidate_count,
            left_candidate_count=distribution["left"],
            center_candidate_count=distribution["center"],
            right_candidate_count=distribution["right"],
            execution_time_ms=execution_time_ms,
        )

    except (KeyError, TypeError) as error:
        raise ValueError(f"Malformed legacy road extractor result: {error}") from error

    return RoadBaselinePrediction(diagnostics=diagnostics)


def evaluate_road_baseline(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    prediction: RoadBaselinePrediction,
    configuration: RoadCategoricalConfiguration | None = None,
) -> RoadBaselineImageEvaluation:
    """Evaluate only outputs actually supported by the legacy extractor."""

    configuration = configuration or RoadCategoricalConfiguration()

    spatial = evaluate_image_road_spatial(
        annotation=annotation,
        dimensions=dimensions,
        predicted_road_polygons=prediction.road_polygons,
        predicted_markings=prediction.road_markings,
        configuration=configuration.spatial_configuration,
    )

    categorical = evaluate_image_road_categorical(
        annotation=annotation,
        dimensions=dimensions,
        predicted_road_visibility=prediction.road_visibility,
        predicted_marking_visibility=prediction.marking_visibility,
        predicted_regions=prediction.road_regions,
        predicted_markings=prediction.road_markings,
        predicted_driving_side=prediction.driving_side,
        configuration=configuration,
    )

    return RoadBaselineImageEvaluation(
        prediction=prediction,
        spatial=spatial,
        categorical=categorical,
    )
