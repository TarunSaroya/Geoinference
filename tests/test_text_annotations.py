import json
from pathlib import Path
from typing import Any

import pytest

from src.evaluation.text_annotation_dataset import (
    AnnotationValidationError,
    load_text_annotations,
)


@pytest.fixture
def annotation_data(
    tmp_path: Path,
) -> dict[str, Any]:
    images = tmp_path / "images"
    images.mkdir()

    (images / "a.jpg").touch()
    (images / "b.jpg").touch()

    manifest = tmp_path / "manifest.csv"

    manifest.write_text(
        "image_id,image_path,latitude,longitude,"
        "country,source,source_id,split\n"
        "a,images/a.jpg,28.6,77.2,India,"
        "mapillary,1,development\n"
        "b,images/b.jpg,13.7,100.5,Thailand,"
        "mapillary,2,smoke\n",
        encoding="utf-8",
    )

    return {
        "schema_version": 1,
        "dataset_type": "geographic_text_annotation",
        "source_manifest": "manifest.csv",
        "source_split": "development",
        "path_base": "repository_root",
        "sample_count": 1,
        "records": [
            {
                "image_id": "a",
                "image_path": "images/a.jpg",
                "annotation_status": "review_required",
                "text_regions": [
                    {
                        "transcription": "INDIA",
                        "bbox": [0.1, 0.2, 0.4, 0.3],
                        "legibility": "clear",
                        "role": "government_vehicle",
                        "script": "Latin",
                        "geographic_use": "direct",
                        "referents": [
                            {
                                "text": "INDIA",
                                "entity_type": "country",
                                "name": "India",
                                "country_code": "IN",
                                "relationship": ("institutional_affiliation"),
                            }
                        ],
                        "notes": "",
                    }
                ],
                "image_notes": "",
            }
        ],
    }


def load_data(
    data: dict[str, Any],
    root: Path,
    **kwargs: Any,
):
    path = root / "annotations.json"

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return load_text_annotations(
        annotation_path=path,
        root=root,
        **kwargs,
    )


def test_load_valid_dataset(
    annotation_data,
    tmp_path,
):
    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.schema_version == 1
    assert dataset.sample_count == 1
    assert dataset.region_count == 1
    assert dataset.referent_count == 1
    assert dataset.source_split == "development"


def test_resolved_image_path(
    annotation_data,
    tmp_path,
):
    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.records[0].image_path == (tmp_path / "images/a.jpg").resolve()


def test_annotation_properties(
    annotation_data,
    tmp_path,
):
    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    record = dataset.records[0]
    region = record.text_regions[0]

    assert record.region_count == 1
    assert record.referent_count == 1
    assert record.readable_region_count == 1
    assert record.has_direct_geographic_evidence
    assert region.is_readable
    assert region.has_geographic_referents
    assert region.is_direct_geographic_evidence
    assert not region.is_indirect_geographic_evidence
    assert not region.is_non_geographic_text


def test_bounds_properties(
    annotation_data,
    tmp_path,
):
    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    bounds = dataset.records[0].text_regions[0].bbox

    assert bounds.width == pytest.approx(0.3)
    assert bounds.height == pytest.approx(0.1)
    assert bounds.area == pytest.approx(0.03)

    assert bounds.as_tuple() == (
        0.1,
        0.2,
        0.4,
        0.3,
    )


def test_unicode_transcription(
    annotation_data,
    tmp_path,
):
    region = annotation_data["records"][0]["text_regions"][0]

    region["transcription"] = "भारत सरकार"
    region["script"] = "Devanagari"
    region["referents"][0]["text"] = "भारत"

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.records[0].text_regions[0].transcription == "भारत सरकार"


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1"],
)
def test_invalid_schema_version(
    annotation_data,
    tmp_path,
    version,
):
    annotation_data["schema_version"] = version

    with pytest.raises(AnnotationValidationError):
        load_data(annotation_data, tmp_path)


def test_invalid_dataset_type(
    annotation_data,
    tmp_path,
):
    annotation_data["dataset_type"] = "unknown"

    with pytest.raises(
        AnnotationValidationError,
        match="dataset_type",
    ):
        load_data(annotation_data, tmp_path)


def test_invalid_path_base(
    annotation_data,
    tmp_path,
):
    annotation_data["path_base"] = "unknown"

    with pytest.raises(
        AnnotationValidationError,
        match="path_base",
    ):
        load_data(annotation_data, tmp_path)


def test_invalid_split(
    annotation_data,
    tmp_path,
):
    annotation_data["source_split"] = "unknown"

    with pytest.raises(
        AnnotationValidationError,
        match="source_split",
    ):
        load_data(annotation_data, tmp_path)


def test_sample_count_mismatch(
    annotation_data,
    tmp_path,
):
    annotation_data["sample_count"] = 2

    with pytest.raises(
        AnnotationValidationError,
        match="sample_count",
    ):
        load_data(annotation_data, tmp_path)


def test_empty_dataset_rejected(
    annotation_data,
    tmp_path,
):
    annotation_data["sample_count"] = 0
    annotation_data["records"] = []

    with pytest.raises(
        AnnotationValidationError,
        match="must not be empty",
    ):
        load_data(annotation_data, tmp_path)


def test_duplicate_image_ids(
    annotation_data,
    tmp_path,
):
    annotation_data["records"].append(annotation_data["records"][0].copy())

    annotation_data["sample_count"] = 2

    with pytest.raises(
        AnnotationValidationError,
        match="Duplicate image IDs",
    ):
        load_data(annotation_data, tmp_path)


def test_duplicate_image_paths(
    annotation_data,
    tmp_path,
):
    duplicate = annotation_data["records"][0].copy()
    duplicate["image_id"] = "different"

    annotation_data["records"].append(duplicate)
    annotation_data["sample_count"] = 2

    with pytest.raises(
        AnnotationValidationError,
        match="Duplicate image paths",
    ):
        load_data(annotation_data, tmp_path)


@pytest.mark.parametrize(
    "bbox",
    [
        [],
        [0.1, 0.2, 0.3],
        [-0.1, 0.2, 0.4, 0.5],
        [0.1, 0.2, 1.1, 0.5],
        [0.4, 0.2, 0.1, 0.5],
        [0.1, 0.5, 0.4, 0.2],
        [0.1, 0.2, 0.1, 0.5],
        [0.1, 0.2, 0.4, 0.2],
        [True, 0.2, 0.4, 0.5],
        ["0.1", 0.2, 0.4, 0.5],
        [float("nan"), 0.2, 0.4, 0.5],
        [0.1, 0.2, float("inf"), 0.5],
    ],
)
def test_invalid_bounding_boxes(
    annotation_data,
    tmp_path,
    bbox,
):
    annotation_data["records"][0]["text_regions"][0]["bbox"] = bbox

    with pytest.raises(AnnotationValidationError):
        load_data(annotation_data, tmp_path)


@pytest.mark.parametrize(
    "field",
    [
        "legibility",
        "role",
        "script",
        "geographic_use",
    ],
)
def test_invalid_region_categories(
    annotation_data,
    tmp_path,
    field,
):
    annotation_data["records"][0]["text_regions"][0][field] = "unsupported"

    with pytest.raises(
        AnnotationValidationError,
        match=field,
    ):
        load_data(annotation_data, tmp_path)


def test_clear_text_requires_transcription(
    annotation_data,
    tmp_path,
):
    region = annotation_data["records"][0]["text_regions"][0]
    region["transcription"] = ""

    with pytest.raises(
        AnnotationValidationError,
        match="Clear text requires",
    ):
        load_data(annotation_data, tmp_path)


def test_unreadable_text_rejects_transcription(
    annotation_data,
    tmp_path,
):
    region = annotation_data["records"][0]["text_regions"][0]
    region["legibility"] = "unreadable"

    with pytest.raises(
        AnnotationValidationError,
        match="Unreadable text",
    ):
        load_data(annotation_data, tmp_path)


def test_unreadable_region_allowed(
    annotation_data,
    tmp_path,
):
    region = annotation_data["records"][0]["text_regions"][0]

    region["legibility"] = "unreadable"
    region["transcription"] = ""
    region["geographic_use"] = "uncertain"
    region["referents"] = []

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert not dataset.records[0].text_regions[0].is_readable


def test_partial_empty_transcription_allowed(
    annotation_data,
    tmp_path,
):
    region = annotation_data["records"][0]["text_regions"][0]

    region["legibility"] = "partial"
    region["transcription"] = ""
    region["geographic_use"] = "uncertain"
    region["referents"] = []

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.region_count == 1


def test_direct_evidence_requires_referent(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["text_regions"][0]["referents"] = []

    with pytest.raises(
        AnnotationValidationError,
        match="requires a referent",
    ):
        load_data(annotation_data, tmp_path)


def test_non_geographic_text_rejects_referents(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["text_regions"][0]["geographic_use"] = "none"

    with pytest.raises(
        AnnotationValidationError,
        match="must not contain referents",
    ):
        load_data(annotation_data, tmp_path)


@pytest.mark.parametrize(
    "country_code",
    ["in", "IND", "I", "12", ""],
)
def test_invalid_country_codes(
    annotation_data,
    tmp_path,
    country_code,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["country_code"] = country_code

    with pytest.raises(
        AnnotationValidationError,
        match="country_code",
    ):
        load_data(annotation_data, tmp_path)


def test_invalid_entity_type(
    annotation_data,
    tmp_path,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["entity_type"] = "unknown"

    with pytest.raises(
        AnnotationValidationError,
        match="entity_type",
    ):
        load_data(annotation_data, tmp_path)


def test_invalid_relationship(
    annotation_data,
    tmp_path,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["relationship"] = "unknown_relationship"

    with pytest.raises(
        AnnotationValidationError,
        match="relationship",
    ):
        load_data(annotation_data, tmp_path)


def test_destination_distance(
    annotation_data,
    tmp_path,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["relationship"] = "destination"
    referent["distance_km"] = 25

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    parsed = dataset.records[0].text_regions[0].referents[0]

    assert parsed.distance_km == 25.0
    assert parsed.relationship == "destination"


def test_negative_distance_rejected(
    annotation_data,
    tmp_path,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["distance_km"] = -5

    with pytest.raises(
        AnnotationValidationError,
        match="must not be negative",
    ):
        load_data(annotation_data, tmp_path)


def test_duplicate_referents_rejected(
    annotation_data,
    tmp_path,
):
    referents = annotation_data["records"][0]["text_regions"][0]["referents"]

    referents.append(referents[0].copy())

    with pytest.raises(
        AnnotationValidationError,
        match="Duplicate geographic referents",
    ):
        load_data(annotation_data, tmp_path)


def test_duplicate_regions_rejected(
    annotation_data,
    tmp_path,
):
    regions = annotation_data["records"][0]["text_regions"]

    regions.append(regions[0].copy())

    with pytest.raises(
        AnnotationValidationError,
        match="Duplicate text region",
    ):
        load_data(annotation_data, tmp_path)


def test_pending_record_with_regions_rejected(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["annotation_status"] = "pending"

    with pytest.raises(
        AnnotationValidationError,
        match="Pending records",
    ):
        load_data(annotation_data, tmp_path)


def test_pending_empty_record_allowed(
    annotation_data,
    tmp_path,
):
    record = annotation_data["records"][0]

    record["annotation_status"] = "pending"
    record["text_regions"] = []

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.region_count == 0
    assert not dataset.is_fully_verified


def test_unverified_dataset_properties(
    annotation_data,
    tmp_path,
):
    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    assert dataset.verified_count == 0
    assert dataset.verified_records == ()
    assert not dataset.is_fully_verified

    with pytest.raises(
        ValueError,
        match="unverified",
    ):
        dataset.require_verified_records()


def test_strict_verification_rejects_pilot(
    annotation_data,
    tmp_path,
):
    with pytest.raises(
        AnnotationValidationError,
        match="unverified",
    ):
        load_data(
            annotation_data,
            tmp_path,
            require_verified=True,
        )


def test_verified_dataset_allowed(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["annotation_status"] = "verified"

    dataset = load_data(
        annotation_data,
        tmp_path,
        require_verified=True,
    )

    assert dataset.verified_count == 1
    assert dataset.is_fully_verified

    assert dataset.require_verified_records() == dataset.records


def test_verified_empty_record_requires_notes(
    annotation_data,
    tmp_path,
):
    record = annotation_data["records"][0]

    record["annotation_status"] = "verified"
    record["text_regions"] = []
    record["image_notes"] = ""

    with pytest.raises(
        AnnotationValidationError,
        match="require image notes",
    ):
        load_data(annotation_data, tmp_path)


def test_verified_negative_control_allowed(
    annotation_data,
    tmp_path,
):
    record = annotation_data["records"][0]

    record["annotation_status"] = "verified"
    record["text_regions"] = []
    record["image_notes"] = "Entire image reviewed. No visible text."

    dataset = load_data(
        annotation_data,
        tmp_path,
        require_verified=True,
    )

    assert dataset.is_fully_verified
    assert dataset.region_count == 0


@pytest.mark.parametrize(
    "path",
    [
        "../outside.jpg",
        "/outside.jpg",
        "C:/outside.jpg",
        "C:outside.jpg",
        "images\\a.jpg",
    ],
)
def test_unsafe_annotation_paths_rejected(
    annotation_data,
    tmp_path,
    path,
):
    annotation_data["records"][0]["image_path"] = path

    with pytest.raises(AnnotationValidationError):
        load_data(annotation_data, tmp_path)


def test_missing_image_rejected(
    annotation_data,
    tmp_path,
):
    (tmp_path / "images/a.jpg").unlink()

    with pytest.raises(
        AnnotationValidationError,
        match="Image file does not exist",
    ):
        load_data(annotation_data, tmp_path)


def test_skip_image_check(
    annotation_data,
    tmp_path,
):
    (tmp_path / "images/a.jpg").unlink()

    dataset = load_data(
        annotation_data,
        tmp_path,
        check_images=False,
    )

    assert dataset.sample_count == 1


def test_missing_manifest_rejected(
    annotation_data,
    tmp_path,
):
    (tmp_path / "manifest.csv").unlink()

    with pytest.raises(
        AnnotationValidationError,
        match="Manifest does not exist",
    ):
        load_data(annotation_data, tmp_path)


def test_manifest_image_id_mismatch(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["image_id"] = "missing"

    with pytest.raises(
        AnnotationValidationError,
        match="not found in source manifest",
    ):
        load_data(annotation_data, tmp_path)


def test_manifest_split_mismatch(
    annotation_data,
    tmp_path,
):
    record = annotation_data["records"][0]

    record["image_id"] = "b"
    record["image_path"] = "images/b.jpg"

    with pytest.raises(
        AnnotationValidationError,
        match="different manifest split",
    ):
        load_data(annotation_data, tmp_path)


def test_manifest_path_mismatch(
    annotation_data,
    tmp_path,
):
    annotation_data["records"][0]["image_path"] = "images/b.jpg"

    with pytest.raises(
        AnnotationValidationError,
        match="differs from manifest path",
    ):
        load_data(annotation_data, tmp_path)


def test_foreign_geographic_reference_allowed(
    annotation_data,
    tmp_path,
):
    referent = annotation_data["records"][0]["text_regions"][0]["referents"][0]

    referent["text"] = "Thailand"
    referent["name"] = "Thailand"
    referent["country_code"] = "TH"
    referent["relationship"] = "destination"

    annotation_data["records"][0]["text_regions"][0]["transcription"] = "Thailand"

    dataset = load_data(
        annotation_data,
        tmp_path,
    )

    parsed = dataset.records[0].text_regions[0].referents[0]

    assert parsed.country_code == "TH"


def test_duplicate_json_keys_rejected(
    tmp_path,
):
    path = tmp_path / "annotations.json"

    path.write_text(
        '{"schema_version": 1, "schema_version": 2}',
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationValidationError,
        match="Duplicate JSON key",
    ):
        load_text_annotations(
            path,
            root=tmp_path,
        )


def test_invalid_json_rejected(
    tmp_path,
):
    path = tmp_path / "annotations.json"

    path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationValidationError,
        match="Unable to load",
    ):
        load_text_annotations(
            path,
            root=tmp_path,
        )
