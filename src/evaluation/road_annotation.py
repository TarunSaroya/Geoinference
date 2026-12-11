from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from shapely.geometry import Polygon

from src.evaluation.text_annotation import ANNOTATION_STATUSES

ROAD_VISIBILITY_VALUES = frozenset(
    {
        "visible",
        "absent",
        "not_visible",
        "uncertain",
        "unknown",
    }
)

MARKING_VISIBILITY_VALUES = frozenset(
    {
        "visible",
        "absent",
        "not_visible",
        "uncertain",
        "unknown",
    }
)

ROAD_MATERIAL_VALUES = frozenset(
    {
        "asphalt",
        "concrete",
        "gravel",
        "dirt",
        "paving_stones",
        "other",
        "unknown",
    }
)

MARKING_COLOR_VALUES = frozenset(
    {
        "white",
        "yellow",
        "other",
        "unknown",
    }
)

MARKING_PATTERN_VALUES = frozenset(
    {
        "solid",
        "dashed",
        "double_solid",
        "double_dashed",
        "mixed",
        "other",
        "unknown",
    }
)

MARKING_ROLE_VALUES = frozenset(
    {
        "center",
        "edge",
        "lane_divider",
        "other",
        "unknown",
    }
)

DRIVING_SIDE_VALUES = frozenset(
    {
        "left",
        "right",
        "indeterminate",
        "unknown",
    }
)

VISIBILITY_LIMITATIONS = frozenset(
    {
        "occlusion",
        "blur",
        "low_light",
        "glare",
        "shadow",
        "distance",
        "weather",
        "camera_artifact",
        "cropping",
        "other",
    }
)

ROAD_ANNOTATION_SCHEMA_VERSION = 1

ROAD_ANNOTATION_DATASET_TYPE = "road_annotation"

ROAD_ANNOTATION_SPLITS = frozenset(
    {
        "smoke",
        "development",
        "test",
    }
)


def _validate_choice(
    value: str,
    choices: frozenset[str],
    field_name: str,
) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(
            f"Invalid {field_name}: {value!r}. "
            f"Expected one of: {', '.join(sorted(choices))}"
        )


def _validate_coordinate(
    value: float,
    field_name: str,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")

    if not 0.0 <= value <= 1.0 or not isfinite(value):
        raise ValueError(f"{field_name} must be finite and between 0 and 1")


def _validate_limitations(
    limitations: tuple[str, ...],
) -> None:
    for limitation in limitations:
        _validate_choice(
            limitation,
            VISIBILITY_LIMITATIONS,
            "visibility limitation",
        )

    if len(limitations) != len(set(limitations)):
        raise ValueError("Duplicate visibility limitations")


def _validate_identifier(
    value: str,
    field_name: str,
) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _validate_notes(notes: str) -> None:
    if not isinstance(notes, str):
        raise ValueError("Annotation notes must be a string")


@dataclass(frozen=True, slots=True)
class RoadAnnotationPoint:
    x: float
    y: float

    def __post_init__(self) -> None:
        _validate_coordinate(self.x, "x")
        _validate_coordinate(self.y, "y")

    def as_tuple(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class RoadAnnotationPolygon:
    points: tuple[RoadAnnotationPoint, ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("Road polygon requires at least three points")

        if len(self.points) != len(set(self.points)):
            raise ValueError("Road polygon must not contain duplicate points")

        polygon = self.to_polygon()

        if not polygon.is_valid:
            raise ValueError("Road polygon has invalid geometry")

        if polygon.area <= 0.0:
            raise ValueError("Road polygon must have positive area")

    def to_polygon(self) -> Polygon:
        return Polygon([point.as_tuple() for point in self.points])

    @property
    def area(self) -> float:
        return float(self.to_polygon().area)

    @property
    def point_count(self) -> int:
        return len(self.points)


@dataclass(frozen=True, slots=True)
class RoadAnnotationPolyline:
    points: tuple[RoadAnnotationPoint, ...]

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("Road polyline requires at least two points")

        for first, second in zip(
            self.points,
            self.points[1:],
        ):
            if first == second:
                raise ValueError("Road polyline contains consecutive duplicate points")

    @property
    def point_count(self) -> int:
        return len(self.points)

    @property
    def segment_count(self) -> int:
        return len(self.points) - 1


@dataclass(frozen=True, slots=True)
class RoadRegionAnnotation:
    region_id: str
    polygon: RoadAnnotationPolygon
    material: str = "unknown"
    limitations: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(
            self.region_id,
            "Road region ID",
        )

        _validate_choice(
            self.material,
            ROAD_MATERIAL_VALUES,
            "road material",
        )

        _validate_limitations(self.limitations)
        _validate_notes(self.notes)

    @property
    def has_known_material(self) -> bool:
        return self.material != "unknown"


@dataclass(frozen=True, slots=True)
class RoadMarkingAnnotation:
    marking_id: str
    polylines: tuple[RoadAnnotationPolyline, ...]
    color: str = "unknown"
    pattern: str = "unknown"
    role: str = "unknown"
    limitations: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(
            self.marking_id,
            "Road marking ID",
        )

        if not self.polylines:
            raise ValueError("Road marking requires at least one polyline")

        if len(self.polylines) != len(set(self.polylines)):
            raise ValueError("Duplicate road marking polylines")

        _validate_choice(
            self.color,
            MARKING_COLOR_VALUES,
            "marking color",
        )

        _validate_choice(
            self.pattern,
            MARKING_PATTERN_VALUES,
            "marking pattern",
        )

        _validate_choice(
            self.role,
            MARKING_ROLE_VALUES,
            "marking role",
        )

        _validate_limitations(self.limitations)
        _validate_notes(self.notes)

    @property
    def polyline_count(self) -> int:
        return len(self.polylines)

    @property
    def has_known_color(self) -> bool:
        return self.color != "unknown"

    @property
    def has_known_pattern(self) -> bool:
        return self.pattern != "unknown"

    @property
    def has_known_role(self) -> bool:
        return self.role != "unknown"


@dataclass(frozen=True, slots=True)
class DrivingSideAnnotation:
    side: str = "unknown"
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_choice(
            self.side,
            DRIVING_SIDE_VALUES,
            "driving side",
        )

        _validate_notes(self.notes)

        if self.side in {"left", "right"} and not self.notes.strip():
            raise ValueError("Determinate driving side requires explanatory notes")

    @property
    def is_determinate(self) -> bool:
        return self.side in {"left", "right"}


@dataclass(frozen=True, slots=True)
class ImageRoadAnnotation:
    image_id: str
    image_path: Path
    annotation_status: str
    road_visibility: str = "unknown"
    marking_visibility: str = "unknown"
    road_regions: tuple[RoadRegionAnnotation, ...] = ()
    road_markings: tuple[RoadMarkingAnnotation, ...] = ()
    driving_side: DrivingSideAnnotation = DrivingSideAnnotation()
    limitations: tuple[str, ...] = ()
    image_notes: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(
            self.image_id,
            "Image ID",
        )

        if not isinstance(self.image_path, Path):
            raise ValueError("Image path must be a Path")

        _validate_choice(
            self.annotation_status,
            ANNOTATION_STATUSES,
            "annotation status",
        )

        _validate_choice(
            self.road_visibility,
            ROAD_VISIBILITY_VALUES,
            "road visibility",
        )

        _validate_choice(
            self.marking_visibility,
            MARKING_VISIBILITY_VALUES,
            "marking visibility",
        )

        _validate_limitations(self.limitations)
        _validate_notes(self.image_notes)

        region_ids = [region.region_id for region in self.road_regions]

        if len(region_ids) != len(set(region_ids)):
            raise ValueError("Duplicate road region IDs")

        marking_ids = [marking.marking_id for marking in self.road_markings]

        if len(marking_ids) != len(set(marking_ids)):
            raise ValueError("Duplicate road marking IDs")

        if self.road_regions and self.road_visibility not in {
            "visible",
            "uncertain",
        }:
            raise ValueError(
                "Road regions require visible or uncertain road visibility"
            )

        if self.road_markings and self.marking_visibility not in {
            "visible",
            "uncertain",
        }:
            raise ValueError(
                "Road markings require visible or uncertain marking visibility"
            )

        if self.road_visibility in {"absent", "not_visible"}:
            if self.marking_visibility == "visible" or self.road_markings:
                raise ValueError("Visible road markings require a visible road")

            if self.driving_side.is_determinate:
                raise ValueError("Determinate driving side requires a visible road")

        if self.annotation_status == "pending":
            self._validate_pending()

        if self.is_verified:
            self._validate_verified()

    def _validate_pending(self) -> None:
        if (
            self.road_regions
            or self.road_markings
            or self.road_visibility != "unknown"
            or self.marking_visibility != "unknown"
            or self.driving_side.side != "unknown"
            or self.driving_side.notes
            or self.limitations
        ):
            raise ValueError("Pending records must not contain completed annotations")

    def _validate_verified(self) -> None:
        if self.road_visibility == "unknown":
            raise ValueError("Verified records require assessed road visibility")

        if self.marking_visibility == "unknown":
            raise ValueError("Verified records require assessed marking visibility")

        if self.driving_side.side == "unknown":
            raise ValueError("Verified records require assessed driving side")

        if self.road_visibility == "visible" and not self.road_regions:
            raise ValueError("Verified visible roads require annotated road regions")

        if self.marking_visibility == "visible" and not self.road_markings:
            raise ValueError("Verified visible markings require annotated markings")

        if self.road_visibility != "visible" or self.marking_visibility != "visible":
            if not self.image_notes.strip():
                raise ValueError(
                    "Verified non-visible or uncertain features "
                    "require explanatory image notes"
                )

        if self.driving_side.is_determinate and self.road_visibility != "visible":
            raise ValueError("Verified driving side requires a visible road")

        for region in self.road_regions:
            if not region.has_known_material and not region.notes.strip():
                raise ValueError("Verified regions with unknown material require notes")

        for marking in self.road_markings:
            if (
                not marking.has_known_color
                or not marking.has_known_pattern
                or not marking.has_known_role
            ) and not marking.notes.strip():
                raise ValueError(
                    "Verified markings with unknown attributes require notes"
                )

    @property
    def is_verified(self) -> bool:
        return self.annotation_status == "verified"

    @property
    def region_count(self) -> int:
        return len(self.road_regions)

    @property
    def marking_count(self) -> int:
        return len(self.road_markings)

    @property
    def has_visible_road(self) -> bool:
        return self.road_visibility == "visible"

    @property
    def has_visible_markings(self) -> bool:
        return self.marking_visibility == "visible"

    @property
    def known_material_count(self) -> int:
        return sum(region.has_known_material for region in self.road_regions)


@dataclass(frozen=True, slots=True)
class RoadAnnotationDataset:
    schema_version: int
    dataset_type: str
    source_manifest: Path
    source_split: str
    path_base: str
    records: tuple[ImageRoadAnnotation, ...]

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != ROAD_ANNOTATION_SCHEMA_VERSION
        ):
            raise ValueError(f"Unsupported schema version: {self.schema_version}")

        if self.dataset_type != ROAD_ANNOTATION_DATASET_TYPE:
            raise ValueError("Invalid road annotation dataset type")

        if not isinstance(self.source_manifest, Path):
            raise ValueError("Source manifest must be a Path")

        _validate_choice(
            self.source_split,
            ROAD_ANNOTATION_SPLITS,
            "source split",
        )

        if self.path_base != "repository_root":
            raise ValueError("Annotation path base must be repository_root")

        if not self.records:
            raise ValueError("Road annotation dataset must not be empty")

        image_ids = [record.image_id for record in self.records]

        if len(image_ids) != len(set(image_ids)):
            raise ValueError("Duplicate image IDs")

        image_paths = [record.image_path.resolve() for record in self.records]

        if len(image_paths) != len(set(image_paths)):
            raise ValueError("Duplicate image paths")

    @property
    def sample_count(self) -> int:
        return len(self.records)

    @property
    def region_count(self) -> int:
        return sum(record.region_count for record in self.records)

    @property
    def marking_count(self) -> int:
        return sum(record.marking_count for record in self.records)

    @property
    def verified_records(self) -> tuple[ImageRoadAnnotation, ...]:
        return tuple(record for record in self.records if record.is_verified)

    @property
    def verified_count(self) -> int:
        return len(self.verified_records)

    @property
    def is_fully_verified(self) -> bool:
        return self.verified_count == self.sample_count

    @property
    def visible_road_count(self) -> int:
        return sum(record.has_visible_road for record in self.records)

    @property
    def visible_marking_count(self) -> int:
        return sum(record.has_visible_markings for record in self.records)

    @property
    def determinate_driving_side_count(self) -> int:
        return sum(record.driving_side.is_determinate for record in self.records)

    def require_verified_records(
        self,
    ) -> tuple[ImageRoadAnnotation, ...]:
        if not self.is_fully_verified:
            raise ValueError(
                "Dataset contains unverified road annotations. "
                "Formal evaluation requires a fully verified dataset."
            )

        return self.records
