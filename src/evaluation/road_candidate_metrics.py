from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from shapely.geometry import LineString, box
from shapely.ops import unary_union

from src.core.result import ExtractorResult
from src.evaluation.road_annotation import ImageRoadAnnotation
from src.evaluation.road_spatial_metrics import ImageDimensions


@dataclass(frozen=True, slots=True)
class RoadCandidateConfiguration:
    tolerance_fraction: float = 0.005
    minimum_marking_coverage: float = 0.5

    def __post_init__(self) -> None:
        for name, value in (
            ("Tolerance fraction", self.tolerance_fraction),
            (
                "Minimum marking coverage",
                self.minimum_marking_coverage,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0.0 < value <= 1.0
            ):
                raise ValueError(f"{name} must be finite and in (0, 1]")


@dataclass(frozen=True, slots=True)
class RoadMarkingCandidate:
    candidate_index: int
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    pixel_area: int

    def __post_init__(self) -> None:
        for name in (
            "candidate_index",
            "x_min",
            "y_min",
            "x_max",
            "y_max",
            "pixel_area",
        ):
            value = getattr(self, name)

            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

        if self.x_max <= self.x_min:
            raise ValueError("Candidate width must be positive")

        if self.y_max <= self.y_min:
            raise ValueError("Candidate height must be positive")

        if not 0 < self.pixel_area <= self.bounding_box_area:
            raise ValueError("Invalid candidate pixel area")

    @property
    def bounding_box_area(self) -> int:
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)

    def validate_dimensions(
        self,
        dimensions: ImageDimensions,
    ) -> None:
        if self.x_max > dimensions.width or self.y_max > dimensions.height:
            raise ValueError("Candidate exceeds image dimensions")


@dataclass(frozen=True, slots=True)
class RoadCandidateAssessment:
    candidate_index: int
    supported_marking_ids: tuple[str, ...]
    covered_length_pixels: float

    @property
    def is_supported(self) -> bool:
        return bool(self.supported_marking_ids)


@dataclass(frozen=True, slots=True)
class RoadMarkingCoverage:
    marking_id: str
    annotation_length_pixels: float
    covered_length_pixels: float
    minimum_coverage: float

    @property
    def coverage(self) -> float:
        return self.covered_length_pixels / self.annotation_length_pixels

    @property
    def is_recalled(self) -> bool:
        return self.coverage >= self.minimum_coverage


def _safe_ratio(
    numerator: float,
    denominator: float,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


@dataclass(frozen=True, slots=True)
class ImageRoadCandidateEvaluation:
    image_id: str
    dimensions: ImageDimensions
    configuration: RoadCandidateConfiguration
    status: str

    candidates: tuple[RoadMarkingCandidate, ...]
    assessments: tuple[RoadCandidateAssessment, ...]
    marking_coverages: tuple[RoadMarkingCoverage, ...]

    annotation_length_pixels: float
    covered_length_pixels: float
    candidate_union_area_pixels: float

    @property
    def is_evaluated(self) -> bool:
        return self.status == "evaluated"

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def supported_candidate_count(self) -> int | None:
        if not self.is_evaluated:
            return None

        return sum(assessment.is_supported for assessment in self.assessments)

    @property
    def unsupported_candidate_count(self) -> int | None:
        supported = self.supported_candidate_count

        if supported is None:
            return None

        return self.candidate_count - supported

    @property
    def candidate_precision(self) -> float | None:
        supported = self.supported_candidate_count

        if supported is None:
            return None

        return _safe_ratio(
            supported,
            self.candidate_count,
        )

    @property
    def annotation_marking_count(self) -> int | None:
        if not self.is_evaluated:
            return None

        return len(self.marking_coverages)

    @property
    def recalled_marking_count(self) -> int | None:
        if not self.is_evaluated:
            return None

        return sum(coverage.is_recalled for coverage in self.marking_coverages)

    @property
    def marking_instance_recall(self) -> float | None:
        recalled = self.recalled_marking_count

        if recalled is None:
            return None

        return _safe_ratio(
            recalled,
            len(self.marking_coverages),
        )

    @property
    def centerline_coverage(self) -> float | None:
        if not self.is_evaluated:
            return None

        return _safe_ratio(
            self.covered_length_pixels,
            self.annotation_length_pixels,
        )

    @property
    def candidate_image_coverage(self) -> float:
        return self.candidate_union_area_pixels / (
            self.dimensions.width * self.dimensions.height
        )

    @property
    def tolerance_pixels(self) -> float:
        return self.configuration.tolerance_fraction * self.dimensions.diagonal

    @property
    def is_correctly_empty(self) -> bool:
        return self.is_evaluated and not self.marking_coverages and not self.candidates


def extract_road_marking_candidates(
    result: ExtractorResult,
    dimensions: ImageDimensions,
) -> tuple[RoadMarkingCandidate, ...]:
    """Read legacy proposals without changing their geometry."""

    if result.extractor != "road":
        raise ValueError("Expected a road extractor result")

    if not result.success:
        raise ValueError("Road extraction was unsuccessful")

    try:
        analysis = result.data["lane_marking_analysis"]

        if analysis["method"] != "bright_low_saturation_regions":
            raise ValueError("Unexpected marking candidate method")

        raw_candidates = analysis["candidates"]
        candidate_count = analysis["candidate_count"]

        if not isinstance(raw_candidates, (list, tuple)):
            raise ValueError("Expected a candidate sequence")

        if (
            type(candidate_count) is not int
            or candidate_count != len(raw_candidates)
            or not 0 <= candidate_count <= 30
        ):
            raise ValueError("Invalid marking candidate count")

        candidates = []

        for index, raw in enumerate(raw_candidates):
            bounds = raw["bounding_box"]

            candidate = RoadMarkingCandidate(
                candidate_index=index,
                x_min=bounds["x_min"],
                y_min=bounds["y_min"],
                x_max=bounds["x_max"],
                y_max=bounds["y_max"],
                pixel_area=raw["pixel_area"],
            )

            candidate.validate_dimensions(dimensions)
            candidates.append(candidate)

    except (KeyError, TypeError) as error:
        raise ValueError(f"Malformed marking candidate result: {error}") from error

    return tuple(candidates)


def evaluate_road_candidates(
    annotation: ImageRoadAnnotation,
    dimensions: ImageDimensions,
    candidates: Sequence[RoadMarkingCandidate],
    configuration: RoadCandidateConfiguration | None = None,
) -> ImageRoadCandidateEvaluation:
    """Evaluate proposal support, not verified marking detection."""

    if not annotation.is_verified:
        raise ValueError("Candidate evaluation requires verified annotations")

    configuration = configuration or RoadCandidateConfiguration()
    candidates = tuple(candidates)

    indices = []

    for candidate in candidates:
        if not isinstance(candidate, RoadMarkingCandidate):
            raise ValueError("Expected RoadMarkingCandidate")

        candidate.validate_dimensions(dimensions)
        indices.append(candidate.candidate_index)

    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate candidate indices")

    candidate_geometries = tuple(
        box(
            candidate.x_min,
            candidate.y_min,
            candidate.x_max,
            candidate.y_max,
        )
        for candidate in candidates
    )

    candidate_union = unary_union(candidate_geometries)

    union_area = float(candidate_union.area)

    if annotation.marking_visibility not in ("visible", "absent"):
        return ImageRoadCandidateEvaluation(
            image_id=annotation.image_id,
            dimensions=dimensions,
            configuration=configuration,
            status=f"excluded_{annotation.marking_visibility}",
            candidates=candidates,
            assessments=(),
            marking_coverages=(),
            annotation_length_pixels=0.0,
            covered_length_pixels=0.0,
            candidate_union_area_pixels=union_area,
        )

    tolerance = configuration.tolerance_fraction * dimensions.diagonal

    marking_geometries = tuple(
        (
            marking.marking_id,
            unary_union(
                [
                    LineString(
                        [
                            (
                                point.x * dimensions.width,
                                point.y * dimensions.height,
                            )
                            for point in polyline.points
                        ]
                    )
                    for polyline in marking.polylines
                ]
            ),
        )
        for marking in annotation.road_markings
    )

    annotation_union = unary_union([geometry for _, geometry in marking_geometries])

    assessments = []

    for candidate, geometry in zip(
        candidates,
        candidate_geometries,
        strict=True,
    ):
        expanded = geometry.buffer(
            tolerance,
            quad_segs=32,
        )

        supported_ids = tuple(
            marking_id
            for marking_id, marking_geometry in marking_geometries
            if marking_geometry.intersection(expanded).length > 0.0
        )

        covered_length = float(annotation_union.intersection(expanded).length)

        assessments.append(
            RoadCandidateAssessment(
                candidate_index=candidate.candidate_index,
                supported_marking_ids=supported_ids,
                covered_length_pixels=covered_length,
            )
        )

    expanded_union = candidate_union.buffer(
        tolerance,
        quad_segs=32,
    )

    marking_coverages = []

    for marking_id, geometry in marking_geometries:
        length = float(geometry.length)

        if length <= 0.0:
            raise ValueError("Invalid annotation marking length")

        covered = min(
            length,
            float(geometry.intersection(expanded_union).length),
        )

        marking_coverages.append(
            RoadMarkingCoverage(
                marking_id=marking_id,
                annotation_length_pixels=length,
                covered_length_pixels=covered,
                minimum_coverage=(configuration.minimum_marking_coverage),
            )
        )

    total_length = float(annotation_union.length)

    covered_length = min(
        total_length,
        float(annotation_union.intersection(expanded_union).length),
    )

    return ImageRoadCandidateEvaluation(
        image_id=annotation.image_id,
        dimensions=dimensions,
        configuration=configuration,
        status="evaluated",
        candidates=candidates,
        assessments=tuple(assessments),
        marking_coverages=tuple(marking_coverages),
        annotation_length_pixels=total_length,
        covered_length_pixels=covered_length,
        candidate_union_area_pixels=union_area,
    )
