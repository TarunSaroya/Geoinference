from dataclasses import dataclass
from pathlib import Path

ANNOTATION_STATUSES = frozenset(
    {
        "pending",
        "review_required",
        "verified",
    }
)

LEGIBILITY_VALUES = frozenset(
    {
        "clear",
        "partial",
        "unreadable",
    }
)

TEXT_ROLES = frozenset(
    {
        "government_vehicle",
        "government_sign",
        "camera_overlay",
        "interface_text",
        "vehicle_instruction",
        "business_name",
        "business_description",
        "parking_instruction",
        "traffic_instruction",
        "advertisement",
        "road_sign",
        "directional_sign",
        "administrative_sign",
        "street_name",
        "address",
        "contact_information",
        "license_plate",
        "landmark_name",
        "other",
        "unknown",
    }
)

SCRIPT_VALUES = frozenset(
    {
        "Latin",
        "Devanagari",
        "Thai",
        "Hangul",
        "Han",
        "Hiragana",
        "Katakana",
        "Cyrillic",
        "Arabic",
        "Hebrew",
        "Greek",
        "Bengali",
        "Tamil",
        "Telugu",
        "Gujarati",
        "Gurmukhi",
        "Kannada",
        "Malayalam",
        "Odia",
        "Sinhala",
        "Khmer",
        "Lao",
        "Myanmar",
        "Georgian",
        "Armenian",
        "Ethiopic",
        "mixed",
        "other",
        "unknown",
    }
)

GEOGRAPHIC_USE_VALUES = frozenset(
    {
        "direct",
        "indirect",
        "none",
        "uncertain",
    }
)

ENTITY_TYPES = frozenset(
    {
        "country",
        "administrative_region",
        "populated_place",
    }
)

RELATIONSHIP_VALUES = frozenset(
    {
        "local_location",
        "destination",
        "referenced_location",
        "institutional_affiliation",
        "origin",
        "unknown",
    }
)


@dataclass(frozen=True, slots=True)
class AnnotationBounds:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.x_min,
            self.y_min,
            self.x_max,
            self.y_max,
        )


@dataclass(frozen=True, slots=True)
class GeographicReferentAnnotation:
    text: str
    entity_type: str
    name: str
    country_code: str
    relationship: str
    distance_km: float | None = None
    entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class TextRegionAnnotation:
    transcription: str
    bbox: AnnotationBounds
    legibility: str
    role: str
    script: str
    geographic_use: str
    referents: tuple[GeographicReferentAnnotation, ...]
    notes: str = ""

    @property
    def is_readable(self) -> bool:
        return self.legibility == "clear" and bool(self.transcription.strip())

    @property
    def has_geographic_referents(self) -> bool:
        return bool(self.referents)

    @property
    def is_direct_geographic_evidence(self) -> bool:
        return self.geographic_use == "direct"

    @property
    def is_indirect_geographic_evidence(self) -> bool:
        return self.geographic_use == "indirect"

    @property
    def is_non_geographic_text(self) -> bool:
        return self.geographic_use == "none"


@dataclass(frozen=True, slots=True)
class ImageTextAnnotation:
    image_id: str
    image_path: Path
    annotation_status: str
    text_regions: tuple[TextRegionAnnotation, ...]
    image_notes: str = ""

    @property
    def is_verified(self) -> bool:
        return self.annotation_status == "verified"

    @property
    def region_count(self) -> int:
        return len(self.text_regions)

    @property
    def referent_count(self) -> int:
        return sum(len(region.referents) for region in self.text_regions)

    @property
    def readable_region_count(self) -> int:
        return sum(region.is_readable for region in self.text_regions)

    @property
    def has_direct_geographic_evidence(self) -> bool:
        return any(region.is_direct_geographic_evidence for region in self.text_regions)


@dataclass(frozen=True, slots=True)
class TextAnnotationDataset:
    schema_version: int
    dataset_type: str
    source_manifest: Path
    source_split: str
    path_base: str
    records: tuple[ImageTextAnnotation, ...]

    @property
    def sample_count(self) -> int:
        return len(self.records)

    @property
    def region_count(self) -> int:
        return sum(record.region_count for record in self.records)

    @property
    def referent_count(self) -> int:
        return sum(record.referent_count for record in self.records)

    @property
    def verified_records(self) -> tuple[ImageTextAnnotation, ...]:
        return tuple(record for record in self.records if record.is_verified)

    @property
    def verified_count(self) -> int:
        return len(self.verified_records)

    @property
    def is_fully_verified(self) -> bool:
        return bool(self.records) and self.verified_count == self.sample_count

    def require_verified_records(
        self,
    ) -> tuple[ImageTextAnnotation, ...]:
        if not self.is_fully_verified:
            raise ValueError(
                "Dataset contains unverified annotations. "
                "Formal evaluation requires a fully verified dataset."
            )

        return self.records
