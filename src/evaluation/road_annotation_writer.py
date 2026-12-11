import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadAnnotationDataset,
    RoadAnnotationPoint,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)
from src.evaluation.road_annotation_dataset import (
    load_road_annotations,
)


def _relative_path(
    path: Path,
    root: Path,
) -> str:
    resolved = (path if path.is_absolute() else root / path).resolve()

    if not resolved.is_relative_to(root):
        raise ValueError(f"Path resolves outside repository: {path}")

    return resolved.relative_to(root).as_posix()


def _serialize_points(
    points: tuple[RoadAnnotationPoint, ...],
) -> list[list[float]]:
    return [
        [
            float(point.x),
            float(point.y),
        ]
        for point in points
    ]


def _serialize_region(
    region: RoadRegionAnnotation,
) -> dict[str, Any]:
    return {
        "region_id": region.region_id,
        "polygon": _serialize_points(region.polygon.points),
        "material": region.material,
        "limitations": list(region.limitations),
        "notes": region.notes,
    }


def _serialize_marking(
    marking: RoadMarkingAnnotation,
) -> dict[str, Any]:
    return {
        "marking_id": marking.marking_id,
        "polylines": [
            _serialize_points(polyline.points) for polyline in marking.polylines
        ],
        "color": marking.color,
        "pattern": marking.pattern,
        "role": marking.role,
        "limitations": list(marking.limitations),
        "notes": marking.notes,
    }


def _serialize_record(
    record: ImageRoadAnnotation,
    root: Path,
) -> dict[str, Any]:
    return {
        "image_id": record.image_id,
        "image_path": _relative_path(
            record.image_path,
            root,
        ),
        "annotation_status": record.annotation_status,
        "road_visibility": record.road_visibility,
        "marking_visibility": record.marking_visibility,
        "road_regions": [_serialize_region(region) for region in record.road_regions],
        "road_markings": [
            _serialize_marking(marking) for marking in record.road_markings
        ],
        "driving_side": {
            "side": record.driving_side.side,
            "notes": record.driving_side.notes,
        },
        "limitations": list(record.limitations),
        "image_notes": record.image_notes,
    }


def serialize_road_annotations(
    dataset: RoadAnnotationDataset,
    root: Path | None = None,
) -> dict[str, Any]:
    """Serialize a road annotation dataset to schema-compatible JSON."""

    if not isinstance(dataset, RoadAnnotationDataset):
        raise ValueError("Expected RoadAnnotationDataset")

    repository_root = (root if root is not None else Path.cwd()).resolve()

    return {
        "schema_version": dataset.schema_version,
        "dataset_type": dataset.dataset_type,
        "source_manifest": _relative_path(
            dataset.source_manifest,
            repository_root,
        ),
        "source_split": dataset.source_split,
        "path_base": dataset.path_base,
        "sample_count": dataset.sample_count,
        "records": [
            _serialize_record(
                record,
                repository_root,
            )
            for record in dataset.records
        ],
    }


def save_road_annotations(
    dataset: RoadAnnotationDataset,
    output_path: Path,
    root: Path | None = None,
    overwrite: bool = False,
    require_verified: bool = False,
    require_complete_split: bool = False,
) -> Path:
    """Validate and persist annotations without partial file writes."""

    repository_root = (root if root is not None else Path.cwd()).resolve()

    destination = (
        output_path if output_path.is_absolute() else repository_root / output_path
    )

    if destination.is_symlink():
        raise ValueError("Annotation destination must not be a symbolic link")

    destination = destination.resolve()

    if not destination.is_relative_to(repository_root):
        raise ValueError("Annotation destination must be inside repository")

    if destination.suffix.lower() != ".json":
        raise ValueError("Annotation destination must be a JSON file")

    if destination.exists() and not overwrite:
        raise FileExistsError(f"Annotation file already exists: {destination}")

    protected_paths = {
        (
            dataset.source_manifest
            if dataset.source_manifest.is_absolute()
            else repository_root / dataset.source_manifest
        ).resolve(),
        *(
            (
                record.image_path
                if record.image_path.is_absolute()
                else repository_root / record.image_path
            ).resolve()
            for record in dataset.records
        ),
    }

    if destination in protected_paths:
        raise ValueError("Cannot overwrite a source manifest or image")

    payload = serialize_road_annotations(
        dataset,
        repository_root,
    )

    serialized = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{destination.stem}_",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            temporary_file.write(serialized)
            temporary_file.write("\n")
            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        load_road_annotations(
            annotation_path=temporary_path,
            root=repository_root,
            check_images=True,
            check_manifest=True,
            require_verified=require_verified,
            require_complete_split=require_complete_split,
        )

        if overwrite:
            os.replace(
                temporary_path,
                destination,
            )
        else:
            os.link(
                temporary_path,
                destination,
            )

        return destination

    finally:
        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True,
            )
