import json
from pathlib import Path

import pytest

from src.evaluation.road_annotation_dataset import (
    RoadAnnotationValidationError,
    load_road_annotations,
)


@pytest.fixture
def repository(tmp_path):
    evaluation_dir = tmp_path / "data" / "evaluation"
    images_dir = evaluation_dir / "images"

    images_dir.mkdir(parents=True)

    for name in (
        "image_1.jpg",
        "image_2.jpg",
        "image_3.jpg",
    ):
        (images_dir / name).write_bytes(b"test image")

    manifest = evaluation_dir / "manifest.csv"

    manifest.write_text(
        "image_id,image_path,split\n"
        "image_1,images/image_1.jpg,development\n"
        "image_2,images/image_2.jpg,development\n"
        "image_3,images/image_3.jpg,smoke\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture
def annotation_data():
    return {
        "schema_version": 1,
        "dataset_type": "road_annotation",
        "source_manifest": "data/evaluation/manifest.csv",
        "source_split": "development",
        "path_base": "repository_root",
        "sample_count": 1,
        "records": [
            {
                "image_id": "image_1",
                "image_path": ("data/evaluation/images/image_1.jpg"),
                "annotation_status": "verified",
                "road_visibility": "visible",
                "marking_visibility": "visible",
                "road_regions": [
                    {
                        "region_id": "road_1",
                        "polygon": [
                            [0.1, 0.5],
                            [0.9, 0.5],
                            [0.9, 1.0],
                            [0.1, 1.0],
                        ],
                        "material": "asphalt",
                        "limitations": [],
                        "notes": "",
                    }
                ],
                "road_markings": [
                    {
                        "marking_id": "marking_1",
                        "polylines": [
                            [
                                [0.5, 0.6],
                                [0.5, 0.7],
                            ],
                            [
                                [0.5, 0.8],
                                [0.5, 0.9],
                            ],
                        ],
                        "color": "yellow",
                        "pattern": "dashed",
                        "role": "center",
                        "limitations": [],
                        "notes": "",
                    }
                ],
                "driving_side": {
                    "side": "indeterminate",
                    "notes": "",
                },
                "limitations": [],
                "image_notes": "",
            }
        ],
    }


@pytest.fixture
def load_dataset(repository):
    def load(data, **kwargs):
        annotation_path = repository / "annotations.json"

        annotation_path.write_text(
            json.dumps(data),
            encoding="utf-8",
        )

        return load_road_annotations(
            annotation_path,
            root=repository,
            **kwargs,
        )

    return load


def test_load_valid_dataset(
    load_dataset,
    annotation_data,
):
    dataset = load_dataset(annotation_data)

    assert dataset.sample_count == 1
    assert dataset.region_count == 1
    assert dataset.marking_count == 1
    assert dataset.verified_count == 1

    assert dataset.source_split == "development"
    assert dataset.is_fully_verified


def test_resolved_paths(
    load_dataset,
    annotation_data,
    repository,
):
    dataset = load_dataset(annotation_data)

    assert (
        dataset.source_manifest
        == (repository / "data/evaluation/manifest.csv").resolve()
    )

    assert (
        dataset.records[0].image_path
        == (repository / "data/evaluation/images/image_1.jpg").resolve()
    )


def test_polygon_coordinates(
    load_dataset,
    annotation_data,
):
    dataset = load_dataset(annotation_data)

    polygon = dataset.records[0].road_regions[0].polygon

    assert polygon.point_count == 4
    assert polygon.area == pytest.approx(0.4)

    assert polygon.points[0].as_tuple() == (
        0.1,
        0.5,
    )


def test_marking_polylines(
    load_dataset,
    annotation_data,
):
    dataset = load_dataset(annotation_data)

    marking = dataset.records[0].road_markings[0]

    assert marking.polyline_count == 2
    assert marking.color == "yellow"
    assert marking.pattern == "dashed"
    assert marking.role == "center"


def test_verified_dataset_required(
    load_dataset,
    annotation_data,
):
    dataset = load_dataset(
        annotation_data,
        require_verified=True,
    )

    assert dataset.is_fully_verified


def test_unverified_dataset_rejected(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["annotation_status"] = "review_required"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="unverified",
    ):
        load_dataset(
            annotation_data,
            require_verified=True,
        )


def test_review_required_allowed(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["annotation_status"] = "review_required"

    dataset = load_dataset(annotation_data)

    assert dataset.verified_count == 0


def test_pending_record(
    load_dataset,
    annotation_data,
):
    record = annotation_data["records"][0]

    record.update(
        {
            "annotation_status": "pending",
            "road_visibility": "unknown",
            "marking_visibility": "unknown",
            "road_regions": [],
            "road_markings": [],
            "driving_side": {
                "side": "unknown",
            },
        }
    )

    dataset = load_dataset(annotation_data)

    assert dataset.verified_count == 0
    assert dataset.region_count == 0
    assert dataset.marking_count == 0


def test_pending_record_with_regions_rejected(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["annotation_status"] = "pending"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Pending",
    ):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "dataset_type",
        "source_manifest",
        "source_split",
        "path_base",
        "records",
    ],
)
def test_missing_dataset_fields(
    load_dataset,
    annotation_data,
    field,
):
    del annotation_data[field]

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Missing required fields",
    ):
        load_dataset(annotation_data)


def test_unexpected_dataset_field(
    load_dataset,
    annotation_data,
):
    annotation_data["unexpected"] = True

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unexpected fields",
    ):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "version",
    [
        0,
        2,
        True,
        1.0,
        "1",
    ],
)
def test_invalid_schema_version(
    load_dataset,
    annotation_data,
    version,
):
    annotation_data["schema_version"] = version

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_dataset_type(
    load_dataset,
    annotation_data,
):
    annotation_data["dataset_type"] = "text_annotation"

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_path_base(
    load_dataset,
    annotation_data,
):
    annotation_data["path_base"] = "absolute"

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_source_split(
    load_dataset,
    annotation_data,
):
    annotation_data["source_split"] = "invalid"

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_sample_count_optional(
    load_dataset,
    annotation_data,
):
    del annotation_data["sample_count"]

    dataset = load_dataset(annotation_data)

    assert dataset.sample_count == 1


@pytest.mark.parametrize(
    "count",
    [
        0,
        2,
        -1,
        True,
        1.0,
        "1",
    ],
)
def test_invalid_sample_count(
    load_dataset,
    annotation_data,
    count,
):
    annotation_data["sample_count"] = count

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_empty_dataset(
    load_dataset,
    annotation_data,
):
    annotation_data["records"] = []
    annotation_data["sample_count"] = 0

    with pytest.raises(
        RoadAnnotationValidationError,
        match="must not be empty",
    ):
        load_dataset(annotation_data)


def test_records_must_be_array(
    load_dataset,
    annotation_data,
):
    annotation_data["records"] = {}

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Expected a JSON array",
    ):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "field",
    [
        "image_id",
        "image_path",
        "annotation_status",
        "road_visibility",
        "marking_visibility",
        "road_regions",
        "road_markings",
        "driving_side",
    ],
)
def test_missing_record_fields(
    load_dataset,
    annotation_data,
    field,
):
    del annotation_data["records"][0][field]

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Missing required fields",
    ):
        load_dataset(annotation_data)


def test_unexpected_record_field(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["country"] = "India"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unexpected fields",
    ):
        load_dataset(annotation_data)


def test_record_must_be_object(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0] = []

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Expected a JSON object",
    ):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/image.jpg",
        "C:/images/image.jpg",
        "C:images/image.jpg",
        "../image.jpg",
        "data/../../image.jpg",
        "data\\images\\image.jpg",
        "//server/share/image.jpg",
        "data/image.jpg:stream",
        "data/image\x00.jpg",
        "",
    ],
)
def test_invalid_repository_paths(
    load_dataset,
    annotation_data,
    path,
):
    annotation_data["records"][0]["image_path"] = path

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_manifest_path(
    load_dataset,
    annotation_data,
):
    annotation_data["source_manifest"] = "../manifest.csv"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="traversal",
    ):
        load_dataset(annotation_data)


def test_missing_image(
    load_dataset,
    annotation_data,
    repository,
):
    (repository / "data/evaluation/images/image_1.jpg").unlink()

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Image file does not exist",
    ):
        load_dataset(annotation_data)


def test_image_check_can_be_disabled(
    load_dataset,
    annotation_data,
    repository,
):
    (repository / "data/evaluation/images/image_1.jpg").unlink()

    dataset = load_dataset(
        annotation_data,
        check_images=False,
    )

    assert dataset.sample_count == 1


def test_missing_manifest(
    load_dataset,
    annotation_data,
    repository,
):
    (repository / "data/evaluation/manifest.csv").unlink()

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Manifest does not exist",
    ):
        load_dataset(annotation_data)


def test_manifest_check_can_be_disabled(
    load_dataset,
    annotation_data,
    repository,
):
    (repository / "data/evaluation/manifest.csv").unlink()

    dataset = load_dataset(
        annotation_data,
        check_manifest=False,
    )

    assert dataset.sample_count == 1


def test_image_id_not_in_manifest(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["image_id"] = "unknown_image"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Image ID not found",
    ):
        load_dataset(annotation_data)


def test_manifest_image_path_mismatch(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["image_path"] = "data/evaluation/images/image_2.jpg"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="differs from manifest path",
    ):
        load_dataset(annotation_data)


def test_manifest_split_mismatch(
    load_dataset,
    annotation_data,
):
    annotation_data["source_split"] = "smoke"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="different manifest split",
    ):
        load_dataset(annotation_data)


def test_manifest_missing_columns(
    load_dataset,
    annotation_data,
    repository,
):
    manifest = repository / "data/evaluation/manifest.csv"

    manifest.write_text(
        "image_id,image_path\nimage_1,images/image_1.jpg\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="missing required columns",
    ):
        load_dataset(annotation_data)


def test_manifest_duplicate_columns(
    load_dataset,
    annotation_data,
    repository,
):
    manifest = repository / "data/evaluation/manifest.csv"

    manifest.write_text(
        "image_id,image_path,split,split\n"
        "image_1,images/image_1.jpg,development,development\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate manifest column",
    ):
        load_dataset(annotation_data)


def test_manifest_duplicate_image_ids(
    load_dataset,
    annotation_data,
    repository,
):
    manifest = repository / "data/evaluation/manifest.csv"

    manifest.write_text(
        "image_id,image_path,split\n"
        "image_1,images/image_1.jpg,development\n"
        "image_1,images/image_2.jpg,development\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate manifest image ID",
    ):
        load_dataset(annotation_data)


def test_manifest_invalid_split(
    load_dataset,
    annotation_data,
    repository,
):
    manifest = repository / "data/evaluation/manifest.csv"

    manifest.write_text(
        "image_id,image_path,split\nimage_1,images/image_1.jpg,invalid\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unsupported manifest split",
    ):
        load_dataset(annotation_data)


def test_manifest_path_outside_repository(
    load_dataset,
    annotation_data,
    repository,
):
    manifest = repository / "data/evaluation/manifest.csv"

    manifest.write_text(
        "image_id,image_path,split\nimage_1,../../../outside.jpg,development\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="outside repository",
    ):
        load_dataset(annotation_data)


def test_partial_split_allowed(
    load_dataset,
    annotation_data,
):
    dataset = load_dataset(annotation_data)

    assert dataset.sample_count == 1


def test_incomplete_split_rejected(
    load_dataset,
    annotation_data,
):
    with pytest.raises(
        RoadAnnotationValidationError,
        match="complete split",
    ):
        load_dataset(
            annotation_data,
            require_complete_split=True,
        )


def test_complete_split_validation(
    load_dataset,
    annotation_data,
):
    second = {
        **annotation_data["records"][0],
        "image_id": "image_2",
        "image_path": ("data/evaluation/images/image_2.jpg"),
    }

    annotation_data["records"].append(second)
    annotation_data["sample_count"] = 2

    dataset = load_dataset(
        annotation_data,
        require_complete_split=True,
    )

    assert dataset.sample_count == 2


def test_complete_split_requires_manifest(
    load_dataset,
    annotation_data,
):
    with pytest.raises(
        RoadAnnotationValidationError,
        match="requires manifest validation",
    ):
        load_dataset(
            annotation_data,
            check_manifest=False,
            require_complete_split=True,
        )


def test_duplicate_record_ids(
    load_dataset,
    annotation_data,
):
    second = {
        **annotation_data["records"][0],
        "image_path": ("data/evaluation/images/image_2.jpg"),
    }

    annotation_data["records"].append(second)
    annotation_data["sample_count"] = 2

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate image IDs",
    ):
        load_dataset(annotation_data)


def test_duplicate_record_paths(
    load_dataset,
    annotation_data,
):
    second = {
        **annotation_data["records"][0],
        "image_id": "image_2",
    }

    annotation_data["records"].append(second)
    annotation_data["sample_count"] = 2

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate image paths",
    ):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "coordinate",
    [
        -0.1,
        1.1,
        True,
        "0.5",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_polygon_coordinates(
    load_dataset,
    annotation_data,
    coordinate,
):
    annotation_data["records"][0]["road_regions"][0]["polygon"][0][0] = coordinate

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_point_length(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"][0]["polygon"][0] = [0.1]

    with pytest.raises(
        RoadAnnotationValidationError,
        match="exactly two coordinates",
    ):
        load_dataset(annotation_data)


def test_invalid_polygon_geometry(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"][0]["polygon"] = [
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ]

    with pytest.raises(
        RoadAnnotationValidationError,
        match="invalid geometry",
    ):
        load_dataset(annotation_data)


def test_invalid_polyline_geometry(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_markings"][0]["polylines"] = [
        [[0.5, 0.5]],
    ]

    with pytest.raises(
        RoadAnnotationValidationError,
        match="at least two points",
    ):
        load_dataset(annotation_data)


def test_invalid_region_material(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"][0]["material"] = "invalid"

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


@pytest.mark.parametrize(
    "field",
    [
        "color",
        "pattern",
        "role",
    ],
)
def test_invalid_marking_attributes(
    load_dataset,
    annotation_data,
    field,
):
    annotation_data["records"][0]["road_markings"][0][field] = "invalid"

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_duplicate_region_ids(
    load_dataset,
    annotation_data,
):
    regions = annotation_data["records"][0]["road_regions"]

    regions.append(regions[0].copy())

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate road region IDs",
    ):
        load_dataset(annotation_data)


def test_duplicate_marking_ids(
    load_dataset,
    annotation_data,
):
    markings = annotation_data["records"][0]["road_markings"]

    markings.append(markings[0].copy())

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate road marking IDs",
    ):
        load_dataset(annotation_data)


def test_invalid_limitations_type(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["limitations"] = "blur"

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Expected a JSON array",
    ):
        load_dataset(annotation_data)


def test_invalid_limitation_value(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["limitations"] = ["invalid"]

    with pytest.raises(RoadAnnotationValidationError):
        load_dataset(annotation_data)


def test_invalid_notes_type(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["image_notes"] = None

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Expected a string",
    ):
        load_dataset(annotation_data)


def test_optional_notes_and_limitations(
    load_dataset,
    annotation_data,
):
    record = annotation_data["records"][0]

    del record["image_notes"]
    del record["limitations"]

    region = record["road_regions"][0]

    del region["notes"]
    del region["limitations"]

    marking = record["road_markings"][0]

    del marking["notes"]
    del marking["limitations"]

    del record["driving_side"]["notes"]

    dataset = load_dataset(annotation_data)

    assert dataset.records[0].image_notes == ""
    assert dataset.records[0].limitations == ()


def test_driving_side_requires_notes(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["driving_side"] = {
        "side": "left",
    }

    with pytest.raises(
        RoadAnnotationValidationError,
        match="explanatory notes",
    ):
        load_dataset(annotation_data)


def test_valid_driving_side(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["driving_side"] = {
        "side": "right",
        "notes": "Visible opposing traffic establishes direction.",
    }

    dataset = load_dataset(annotation_data)

    assert dataset.determinate_driving_side_count == 1


def test_verified_visible_road_requires_regions(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"] = []

    with pytest.raises(
        RoadAnnotationValidationError,
        match="annotated road regions",
    ):
        load_dataset(annotation_data)


def test_verified_visible_markings_require_annotations(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_markings"] = []

    with pytest.raises(
        RoadAnnotationValidationError,
        match="annotated markings",
    ):
        load_dataset(annotation_data)


def test_missing_annotation_file(repository):
    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unable to load annotation file",
    ):
        load_road_annotations(
            repository / "missing.json",
            root=repository,
        )


def test_malformed_json(repository):
    path = repository / "annotations.json"

    path.write_text(
        '{"schema_version":',
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unable to load annotation file",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


def test_duplicate_json_keys(repository):
    path = repository / "annotations.json"

    path.write_text(
        '{"schema_version": 1, "schema_version": 2}',
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate JSON key",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


def test_nested_duplicate_json_keys(repository):
    path = repository / "annotations.json"

    path.write_text(
        '{"records": [{"image_id": "a", "image_id": "b"}]}',
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Duplicate JSON key",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


@pytest.mark.parametrize(
    "constant",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_nonfinite_json_constants(
    repository,
    constant,
):
    path = repository / "annotations.json"

    path.write_text(
        '{"value": ' + constant + "}",
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Invalid JSON numeric constant",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


def test_overflowing_json_coordinate(
    repository,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"][0]["polygon"][0][0] = 12345

    path = repository / "annotations.json"

    raw = json.dumps(annotation_data).replace(
        "12345",
        "1e999",
    )

    path.write_text(
        raw,
        encoding="utf-8",
    )

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Number must be finite",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


def test_invalid_json_encoding(repository):
    path = repository / "annotations.json"

    path.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(
        RoadAnnotationValidationError,
        match="Unable to load annotation file",
    ):
        load_road_annotations(
            path,
            root=repository,
        )


def test_default_repository_root(
    repository,
    annotation_data,
    monkeypatch,
):
    path = repository / "annotations.json"

    path.write_text(
        json.dumps(annotation_data),
        encoding="utf-8",
    )

    monkeypatch.chdir(repository)

    dataset = load_road_annotations(
        Path("annotations.json"),
    )

    assert dataset.sample_count == 1
    assert dataset.source_manifest.is_absolute()


def test_error_contains_record_context(
    load_dataset,
    annotation_data,
):
    annotation_data["records"][0]["road_regions"][0]["polygon"][0][0] = -1

    with pytest.raises(
        RoadAnnotationValidationError,
        match=r"records\[0\]\.road_regions\[0\]",
    ):
        load_dataset(annotation_data)
