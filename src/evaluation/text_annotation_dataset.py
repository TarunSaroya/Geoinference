import csv
import json
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from src.evaluation.text_annotation import (
    ANNOTATION_STATUSES,
    ENTITY_TYPES,
    GEOGRAPHIC_USE_VALUES,
    LEGIBILITY_VALUES,
    RELATIONSHIP_VALUES,
    SCRIPT_VALUES,
    TEXT_ROLES,
    AnnotationBounds,
    GeographicReferentAnnotation,
    ImageTextAnnotation,
    TextAnnotationDataset,
    TextRegionAnnotation,
)

SUPPORTED_SCHEMA_VERSION = 1

SUPPORTED_SPLITS = frozenset(
    {
        "smoke",
        "development",
        "test",
    }
)

DATASET_TYPE = "geographic_text_annotation"


class AnnotationValidationError(ValueError):
    """Raised when geographic text annotations are invalid."""


def _fail(context: str, message: str) -> None:
    raise AnnotationValidationError(f"{context}: {message}")


def _object(
    value: Any,
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AnnotationValidationError(f"{context}: Expected a JSON object")

    return value


def _array(
    value: Any,
    context: str,
) -> list[Any]:
    if not isinstance(value, list):
        raise AnnotationValidationError(f"{context}: Expected a JSON array")

    return value


def _required(
    data: dict[str, Any],
    field: str,
    context: str,
) -> Any:
    if field not in data:
        raise AnnotationValidationError(f"{context}: Missing required field '{field}'")

    return data[field]


def _string(
    value: Any,
    context: str,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise AnnotationValidationError(f"{context}: Expected a string")

    if not allow_empty and not value.strip():
        _fail(context, "String must not be empty")

    return value


def _integer(
    value: Any,
    context: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AnnotationValidationError(f"{context}: Expected an integer")

    return value


def _number(
    value: Any,
    context: str,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise AnnotationValidationError(f"{context}: Expected a number")

    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise AnnotationValidationError(f"{context}: Number must be finite") from error

    if not math.isfinite(result):
        _fail(context, "Number must be finite")

    return result


def _choice(
    value: Any,
    choices: frozenset[str],
    context: str,
) -> str:
    result = _string(value, context)

    if result not in choices:
        _fail(
            context,
            f"Unsupported value '{result}'. "
            f"Expected one of: {', '.join(sorted(choices))}",
        )

    return result


def _repository_path(
    value: Any,
    root: Path,
    context: str,
) -> Path:
    raw = _string(value, context)

    posix_path = PurePosixPath(raw)
    windows_path = PureWindowsPath(raw)

    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or "\\" in raw
    ):
        _fail(
            context,
            "Expected a repository-relative POSIX path",
        )

    if ".." in posix_path.parts:
        _fail(
            context,
            "Parent-directory traversal is not permitted",
        )

    resolved = (root / raw).resolve()

    if not resolved.is_relative_to(root):
        _fail(
            context,
            "Path resolves outside the repository",
        )

    return resolved


def _parse_bounds(
    value: Any,
    context: str,
) -> AnnotationBounds:
    coordinates = _array(value, context)

    if len(coordinates) != 4:
        _fail(
            context,
            "Bounding box must contain four coordinates",
        )

    x_min, y_min, x_max, y_max = (
        _number(
            coordinate,
            f"{context}[{index}]",
        )
        for index, coordinate in enumerate(coordinates)
    )

    if not all(
        0.0 <= coordinate <= 1.0
        for coordinate in (
            x_min,
            y_min,
            x_max,
            y_max,
        )
    ):
        _fail(
            context,
            "Bounding box coordinates must be between 0 and 1",
        )

    if x_min >= x_max or y_min >= y_max:
        _fail(
            context,
            "Bounding box must have positive width and height",
        )

    return AnnotationBounds(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def _parse_referent(
    value: Any,
    context: str,
) -> GeographicReferentAnnotation:
    data = _object(value, context)

    text = _string(
        _required(data, "text", context),
        f"{context}.text",
    )

    entity_type = _choice(
        _required(data, "entity_type", context),
        ENTITY_TYPES,
        f"{context}.entity_type",
    )

    name = _string(
        _required(data, "name", context),
        f"{context}.name",
    )

    country_code = _string(
        _required(data, "country_code", context),
        f"{context}.country_code",
    )

    if re.fullmatch(r"[A-Z]{2}", country_code) is None:
        _fail(
            f"{context}.country_code",
            "Expected a two-letter uppercase country code",
        )

    relationship = _choice(
        _required(data, "relationship", context),
        RELATIONSHIP_VALUES,
        f"{context}.relationship",
    )

    distance_km = None

    if data.get("distance_km") is not None:
        distance_km = _number(
            data["distance_km"],
            f"{context}.distance_km",
        )

        if distance_km < 0.0:
            _fail(
                f"{context}.distance_km",
                "Distance must not be negative",
            )

    entity_id = None

    if data.get("entity_id") is not None:
        entity_id = _string(
            data["entity_id"],
            f"{context}.entity_id",
        )

    return GeographicReferentAnnotation(
        text=text,
        entity_type=entity_type,
        name=name,
        country_code=country_code,
        relationship=relationship,
        distance_km=distance_km,
        entity_id=entity_id,
    )


def _parse_region(
    value: Any,
    context: str,
) -> TextRegionAnnotation:
    data = _object(value, context)

    transcription = _string(
        _required(data, "transcription", context),
        f"{context}.transcription",
        allow_empty=True,
    )

    bbox = _parse_bounds(
        _required(data, "bbox", context),
        f"{context}.bbox",
    )

    legibility = _choice(
        _required(data, "legibility", context),
        LEGIBILITY_VALUES,
        f"{context}.legibility",
    )

    role = _choice(
        _required(data, "role", context),
        TEXT_ROLES,
        f"{context}.role",
    )

    script = _choice(
        _required(data, "script", context),
        SCRIPT_VALUES,
        f"{context}.script",
    )

    geographic_use = _choice(
        _required(data, "geographic_use", context),
        GEOGRAPHIC_USE_VALUES,
        f"{context}.geographic_use",
    )

    raw_referents = _array(
        _required(data, "referents", context),
        f"{context}.referents",
    )

    referents = tuple(
        _parse_referent(
            referent,
            f"{context}.referents[{index}]",
        )
        for index, referent in enumerate(raw_referents)
    )

    notes = _string(
        data.get("notes", ""),
        f"{context}.notes",
        allow_empty=True,
    )

    if legibility == "clear" and not transcription.strip():
        _fail(
            context,
            "Clear text requires a non-empty transcription",
        )

    if legibility == "unreadable" and transcription.strip():
        _fail(
            context,
            "Unreadable text must not contain a transcription",
        )

    if geographic_use == "direct" and not referents:
        _fail(
            context,
            "Direct geographic evidence requires a referent",
        )

    if geographic_use == "none" and referents:
        _fail(
            context,
            "Non-geographic text must not contain referents",
        )

    if not transcription.strip() and referents:
        _fail(
            context,
            "Empty transcription must not contain referents",
        )

    if len(referents) != len(set(referents)):
        _fail(
            context,
            "Duplicate geographic referents",
        )

    return TextRegionAnnotation(
        transcription=transcription,
        bbox=bbox,
        legibility=legibility,
        role=role,
        script=script,
        geographic_use=geographic_use,
        referents=referents,
        notes=notes,
    )


def _parse_record(
    value: Any,
    root: Path,
    context: str,
    check_images: bool,
) -> ImageTextAnnotation:
    data = _object(value, context)

    image_id = _string(
        _required(data, "image_id", context),
        f"{context}.image_id",
    )

    image_path = _repository_path(
        _required(data, "image_path", context),
        root,
        f"{context}.image_path",
    )

    status = _choice(
        _required(data, "annotation_status", context),
        ANNOTATION_STATUSES,
        f"{context}.annotation_status",
    )

    raw_regions = _array(
        _required(data, "text_regions", context),
        f"{context}.text_regions",
    )

    regions = tuple(
        _parse_region(
            region,
            f"{context}.text_regions[{index}]",
        )
        for index, region in enumerate(raw_regions)
    )

    notes = _string(
        data.get("image_notes", ""),
        f"{context}.image_notes",
        allow_empty=True,
    )

    if status == "pending" and regions:
        _fail(
            context,
            "Pending records must not contain annotated regions",
        )

    if status == "verified" and not regions and not notes.strip():
        _fail(
            context,
            "Verified records without text regions require image notes",
        )

    if status == "verified":
        for index, region in enumerate(regions):
            if region.geographic_use == "uncertain" and not region.notes.strip():
                _fail(
                    f"{context}.text_regions[{index}]",
                    "Verified uncertain regions require explanatory notes",
                )

    if len(regions) != len(set(regions)):
        _fail(
            context,
            "Duplicate text region annotations",
        )

    if check_images and not image_path.is_file():
        _fail(
            f"{context}.image_path",
            f"Image file does not exist: {image_path}",
        )

    return ImageTextAnnotation(
        image_id=image_id,
        image_path=image_path,
        annotation_status=status,
        text_regions=regions,
        image_notes=notes,
    )


def _validate_manifest(
    dataset: TextAnnotationDataset,
    root: Path,
) -> None:
    manifest_path = dataset.source_manifest

    if not manifest_path.is_file():
        _fail(
            "source_manifest",
            f"Manifest does not exist: {manifest_path}",
        )

    available: dict[str, tuple[Path, str]] = {}

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            "image_id",
            "image_path",
            "split",
        }

        if not required_columns.issubset(set(reader.fieldnames or ())):
            _fail(
                "source_manifest",
                "Manifest is missing required columns",
            )

        for line_number, row in enumerate(
            reader,
            start=2,
        ):
            context = f"manifest line {line_number}"

            image_id = _string(
                row.get("image_id"),
                f"{context}.image_id",
            )

            if image_id in available:
                _fail(
                    context,
                    f"Duplicate manifest image ID: {image_id}",
                )

            raw_path = _string(
                row.get("image_path"),
                f"{context}.image_path",
            )

            split = _choice(
                row.get("split"),
                SUPPORTED_SPLITS,
                f"{context}.split",
            )

            # Existing evaluation manifests may contain
            # platform-native paths. Resolve them relative
            # to the manifest directory.
            image_path = (manifest_path.parent / raw_path).resolve()

            if not image_path.is_relative_to(root):
                _fail(
                    context,
                    "Manifest image path resolves outside repository",
                )

            available[image_id] = (
                image_path,
                split,
            )

    for record in dataset.records:
        context = f"image '{record.image_id}'"

        if record.image_id not in available:
            _fail(
                context,
                "Image ID not found in source manifest",
            )

        manifest_image_path, manifest_split = available[record.image_id]

        if manifest_split != dataset.source_split:
            _fail(
                context,
                "Image belongs to a different manifest split",
            )

        if record.image_path != manifest_image_path:
            _fail(
                context,
                "Annotation image path differs from manifest path",
            )


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise AnnotationValidationError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def _reject_json_constant(value: str) -> Any:
    raise AnnotationValidationError(f"Invalid JSON numeric constant: {value}")


def load_text_annotations(
    annotation_path: Path,
    root: Path | None = None,
    check_images: bool = True,
    check_manifest: bool = True,
    require_verified: bool = False,
) -> TextAnnotationDataset:
    repository_root = (root if root is not None else Path.cwd()).resolve()

    try:
        raw = json.loads(
            annotation_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise AnnotationValidationError(
            f"Unable to load annotation file: {error}"
        ) from error

    data = _object(raw, "dataset")

    schema_version = _integer(
        _required(data, "schema_version", "dataset"),
        "schema_version",
    )

    if schema_version != SUPPORTED_SCHEMA_VERSION:
        _fail(
            "schema_version",
            f"Unsupported schema version: {schema_version}",
        )

    dataset_type = _string(
        _required(data, "dataset_type", "dataset"),
        "dataset_type",
    )

    if dataset_type != DATASET_TYPE:
        _fail(
            "dataset_type",
            f"Expected '{DATASET_TYPE}'",
        )

    path_base = _string(
        _required(data, "path_base", "dataset"),
        "path_base",
    )

    if path_base != "repository_root":
        _fail(
            "path_base",
            "Expected 'repository_root'",
        )

    source_manifest = _repository_path(
        _required(data, "source_manifest", "dataset"),
        repository_root,
        "source_manifest",
    )

    source_split = _choice(
        _required(data, "source_split", "dataset"),
        SUPPORTED_SPLITS,
        "source_split",
    )

    declared_count = _integer(
        _required(data, "sample_count", "dataset"),
        "sample_count",
    )

    raw_records = _array(
        _required(data, "records", "dataset"),
        "records",
    )

    if declared_count != len(raw_records):
        _fail(
            "sample_count",
            "Declared sample count does not match record count",
        )

    if not raw_records:
        _fail(
            "records",
            "Annotation dataset must not be empty",
        )

    records = tuple(
        _parse_record(
            record,
            repository_root,
            f"records[{index}]",
            check_images,
        )
        for index, record in enumerate(raw_records)
    )

    image_ids = [record.image_id for record in records]

    if len(image_ids) != len(set(image_ids)):
        _fail(
            "records",
            "Duplicate image IDs",
        )

    image_paths = [record.image_path for record in records]

    if len(image_paths) != len(set(image_paths)):
        _fail(
            "records",
            "Duplicate image paths",
        )

    dataset = TextAnnotationDataset(
        schema_version=schema_version,
        dataset_type=dataset_type,
        source_manifest=source_manifest,
        source_split=source_split,
        path_base=path_base,
        records=records,
    )

    if check_manifest:
        try:
            _validate_manifest(
                dataset,
                repository_root,
            )
        except (OSError, UnicodeError, csv.Error) as error:
            raise AnnotationValidationError(
                f"Unable to validate manifest: {error}"
            ) from error

    if require_verified and not dataset.is_fully_verified:
        _fail(
            "records",
            "Dataset contains unverified annotations",
        )

    return dataset
