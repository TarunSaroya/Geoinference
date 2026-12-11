import csv
import json
from math import isfinite
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from src.evaluation.road_annotation import (
    ROAD_ANNOTATION_SPLITS,
    DrivingSideAnnotation,
    ImageRoadAnnotation,
    RoadAnnotationDataset,
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)


class RoadAnnotationValidationError(ValueError):
    """Raised when a road annotation dataset is invalid."""


def _fail(context: str, message: str) -> None:
    raise RoadAnnotationValidationError(f"{context}: {message}")


def _object(
    value: Any,
    context: str,
    required: set[str],
    optional: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RoadAnnotationValidationError(f"{context}: Expected a JSON object")

    missing = required - value.keys()

    if missing:
        _fail(
            context,
            f"Missing required fields: {', '.join(sorted(missing))}",
        )

    unexpected = value.keys() - required - (optional or set())

    if unexpected:
        _fail(
            context,
            f"Unexpected fields: {', '.join(sorted(unexpected))}",
        )

    return value


def _array(
    value: Any,
    context: str,
) -> list[Any]:
    if not isinstance(value, list):
        raise RoadAnnotationValidationError(f"{context}: Expected a JSON array")

    return value


def _string(
    value: Any,
    context: str,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise RoadAnnotationValidationError(f"{context}: Expected a string")

    if not allow_empty and not value.strip():
        _fail(context, "String must not be empty")

    return value


def _integer(
    value: Any,
    context: str,
) -> int:
    if type(value) is not int:
        raise RoadAnnotationValidationError(f"{context}: Expected an integer")

    return value


def _number(
    value: Any,
    context: str,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise RoadAnnotationValidationError(f"{context}: Expected a number")

    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise RoadAnnotationValidationError(
            f"{context}: Number must be finite"
        ) from error

    if not isfinite(result):
        _fail(context, "Number must be finite")

    return result


def _notes(
    data: dict[str, Any],
    field: str,
    context: str,
) -> str:
    return _string(
        data.get(field, ""),
        f"{context}.{field}",
        allow_empty=True,
    )


def _limitations(
    data: dict[str, Any],
    context: str,
) -> tuple[str, ...]:
    values = _array(
        data.get("limitations", []),
        f"{context}.limitations",
    )

    return tuple(
        _string(
            value,
            f"{context}.limitations[{index}]",
        )
        for index, value in enumerate(values)
    )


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
        or windows_path.root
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

    if ":" in raw or "\x00" in raw:
        _fail(context, "Invalid path characters")

    try:
        resolved = (root / raw).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        raise RoadAnnotationValidationError(
            f"{context}: Unable to resolve path"
        ) from error

    if not resolved.is_relative_to(root):
        _fail(
            context,
            "Path resolves outside the repository",
        )

    return resolved


def _parse_point(
    value: Any,
    context: str,
) -> RoadAnnotationPoint:
    coordinates = _array(value, context)

    if len(coordinates) != 2:
        _fail(
            context,
            "Point must contain exactly two coordinates",
        )

    try:
        return RoadAnnotationPoint(
            x=_number(
                coordinates[0],
                f"{context}.x",
            ),
            y=_number(
                coordinates[1],
                f"{context}.y",
            ),
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_polygon(
    value: Any,
    context: str,
) -> RoadAnnotationPolygon:
    values = _array(value, context)

    points = tuple(
        _parse_point(
            point,
            f"{context}[{index}]",
        )
        for index, point in enumerate(values)
    )

    try:
        return RoadAnnotationPolygon(points=points)
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_polyline(
    value: Any,
    context: str,
) -> RoadAnnotationPolyline:
    values = _array(value, context)

    points = tuple(
        _parse_point(
            point,
            f"{context}[{index}]",
        )
        for index, point in enumerate(values)
    )

    try:
        return RoadAnnotationPolyline(points=points)
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_region(
    value: Any,
    context: str,
) -> RoadRegionAnnotation:
    data = _object(
        value,
        context,
        required={
            "region_id",
            "polygon",
            "material",
        },
        optional={
            "limitations",
            "notes",
        },
    )

    try:
        return RoadRegionAnnotation(
            region_id=_string(
                data["region_id"],
                f"{context}.region_id",
            ),
            polygon=_parse_polygon(
                data["polygon"],
                f"{context}.polygon",
            ),
            material=_string(
                data["material"],
                f"{context}.material",
            ),
            limitations=_limitations(
                data,
                context,
            ),
            notes=_notes(
                data,
                "notes",
                context,
            ),
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_marking(
    value: Any,
    context: str,
) -> RoadMarkingAnnotation:
    data = _object(
        value,
        context,
        required={
            "marking_id",
            "polylines",
            "color",
            "pattern",
            "role",
        },
        optional={
            "limitations",
            "notes",
        },
    )

    raw_polylines = _array(
        data["polylines"],
        f"{context}.polylines",
    )

    polylines = tuple(
        _parse_polyline(
            polyline,
            f"{context}.polylines[{index}]",
        )
        for index, polyline in enumerate(raw_polylines)
    )

    try:
        return RoadMarkingAnnotation(
            marking_id=_string(
                data["marking_id"],
                f"{context}.marking_id",
            ),
            polylines=polylines,
            color=_string(
                data["color"],
                f"{context}.color",
            ),
            pattern=_string(
                data["pattern"],
                f"{context}.pattern",
            ),
            role=_string(
                data["role"],
                f"{context}.role",
            ),
            limitations=_limitations(
                data,
                context,
            ),
            notes=_notes(
                data,
                "notes",
                context,
            ),
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_driving_side(
    value: Any,
    context: str,
) -> DrivingSideAnnotation:
    data = _object(
        value,
        context,
        required={"side"},
        optional={"notes"},
    )

    try:
        return DrivingSideAnnotation(
            side=_string(
                data["side"],
                f"{context}.side",
            ),
            notes=_notes(
                data,
                "notes",
                context,
            ),
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _parse_record(
    value: Any,
    root: Path,
    context: str,
    check_images: bool,
) -> ImageRoadAnnotation:
    data = _object(
        value,
        context,
        required={
            "image_id",
            "image_path",
            "annotation_status",
            "road_visibility",
            "marking_visibility",
            "road_regions",
            "road_markings",
            "driving_side",
        },
        optional={
            "limitations",
            "image_notes",
        },
    )

    image_path = _repository_path(
        data["image_path"],
        root,
        f"{context}.image_path",
    )

    if check_images and not image_path.is_file():
        _fail(
            f"{context}.image_path",
            f"Image file does not exist: {image_path}",
        )

    raw_regions = _array(
        data["road_regions"],
        f"{context}.road_regions",
    )

    regions = tuple(
        _parse_region(
            region,
            f"{context}.road_regions[{index}]",
        )
        for index, region in enumerate(raw_regions)
    )

    raw_markings = _array(
        data["road_markings"],
        f"{context}.road_markings",
    )

    markings = tuple(
        _parse_marking(
            marking,
            f"{context}.road_markings[{index}]",
        )
        for index, marking in enumerate(raw_markings)
    )

    try:
        return ImageRoadAnnotation(
            image_id=_string(
                data["image_id"],
                f"{context}.image_id",
            ),
            image_path=image_path,
            annotation_status=_string(
                data["annotation_status"],
                f"{context}.annotation_status",
            ),
            road_visibility=_string(
                data["road_visibility"],
                f"{context}.road_visibility",
            ),
            marking_visibility=_string(
                data["marking_visibility"],
                f"{context}.marking_visibility",
            ),
            road_regions=regions,
            road_markings=markings,
            driving_side=_parse_driving_side(
                data["driving_side"],
                f"{context}.driving_side",
            ),
            limitations=_limitations(
                data,
                context,
            ),
            image_notes=_notes(
                data,
                "image_notes",
                context,
            ),
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"{context}: {error}") from error


def _validate_manifest(
    dataset: RoadAnnotationDataset,
    root: Path,
    require_complete_split: bool,
) -> None:
    manifest_path = dataset.source_manifest

    if not manifest_path.is_file():
        _fail(
            "source_manifest",
            f"Manifest does not exist: {manifest_path}",
        )

    available: dict[str, tuple[Path, str]] = {}

    try:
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

            columns = reader.fieldnames or []

            if not required_columns.issubset(columns):
                _fail(
                    "source_manifest",
                    "Manifest is missing required columns",
                )

            if len(columns) != len(set(columns)):
                _fail(
                    "source_manifest",
                    "Duplicate manifest column names",
                )

            for line_number, row in enumerate(
                reader,
                start=2,
            ):
                context = f"manifest line {line_number}"

                if None in row:
                    _fail(
                        context,
                        "Unexpected additional CSV fields",
                    )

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

                split = _string(
                    row.get("split"),
                    f"{context}.split",
                )

                if split not in ROAD_ANNOTATION_SPLITS:
                    _fail(
                        context,
                        f"Unsupported manifest split: {split}",
                    )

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

    except RoadAnnotationValidationError:
        raise
    except (
        OSError,
        UnicodeError,
        csv.Error,
        RuntimeError,
        ValueError,
    ) as error:
        raise RoadAnnotationValidationError(
            f"Unable to read source manifest: {error}"
        ) from error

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

    if require_complete_split:
        expected_ids = {
            image_id
            for image_id, (_, split) in available.items()
            if split == dataset.source_split
        }

        actual_ids = {record.image_id for record in dataset.records}

        missing_ids = expected_ids - actual_ids

        if missing_ids:
            _fail(
                "source_manifest",
                "Annotation dataset does not cover the complete split. "
                f"Missing {len(missing_ids)} image IDs",
            )


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise RoadAnnotationValidationError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def _reject_json_constant(value: str) -> Any:
    raise RoadAnnotationValidationError(f"Invalid JSON numeric constant: {value}")


def load_road_annotations(
    annotation_path: Path,
    root: Path | None = None,
    check_images: bool = True,
    check_manifest: bool = True,
    require_verified: bool = False,
    require_complete_split: bool = False,
) -> RoadAnnotationDataset:
    """Load and validate a road annotation JSON dataset."""

    repository_root = (root if root is not None else Path.cwd()).resolve()

    if require_complete_split and not check_manifest:
        raise RoadAnnotationValidationError(
            "Complete split validation requires manifest validation"
        )

    try:
        raw = json.loads(
            annotation_path.read_text(
                encoding="utf-8",
            ),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except RoadAnnotationValidationError:
        raise
    except (
        OSError,
        UnicodeError,
        ValueError,
        RecursionError,
    ) as error:
        raise RoadAnnotationValidationError(
            f"Unable to load annotation file: {error}"
        ) from error

    data = _object(
        raw,
        "dataset",
        required={
            "schema_version",
            "dataset_type",
            "source_manifest",
            "source_split",
            "path_base",
            "records",
        },
        optional={"sample_count"},
    )

    source_manifest = _repository_path(
        data["source_manifest"],
        repository_root,
        "dataset.source_manifest",
    )

    raw_records = _array(
        data["records"],
        "dataset.records",
    )

    if "sample_count" in data:
        declared_count = _integer(
            data["sample_count"],
            "dataset.sample_count",
        )

        if declared_count != len(raw_records):
            _fail(
                "dataset.sample_count",
                "Declared sample count differs from record count",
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

    try:
        dataset = RoadAnnotationDataset(
            schema_version=_integer(
                data["schema_version"],
                "dataset.schema_version",
            ),
            dataset_type=_string(
                data["dataset_type"],
                "dataset.dataset_type",
            ),
            source_manifest=source_manifest,
            source_split=_string(
                data["source_split"],
                "dataset.source_split",
            ),
            path_base=_string(
                data["path_base"],
                "dataset.path_base",
            ),
            records=records,
        )
    except RoadAnnotationValidationError:
        raise
    except ValueError as error:
        raise RoadAnnotationValidationError(f"dataset: {error}") from error

    if check_manifest:
        _validate_manifest(
            dataset,
            repository_root,
            require_complete_split,
        )

    if require_verified:
        try:
            dataset.require_verified_records()
        except ValueError as error:
            raise RoadAnnotationValidationError(f"dataset: {error}") from error

    return dataset
