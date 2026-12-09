import json
from pathlib import Path

import pytest

from scripts.prepare_text_annotations import (
    build_queue,
    write_queue,
)


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    images = tmp_path / "images"
    images.mkdir()

    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (images / name).touch()

    path = tmp_path / "manifest.csv"

    path.write_text(
        "image_id,image_path,latitude,longitude,"
        "country,source,source_id,split\n"
        "a,images/a.jpg,28.6,77.2,India,"
        "mapillary,1,development\n"
        "b,images/b.jpg,13.7,100.5,Thailand,"
        "mapillary,2,development\n"
        "c,images/c.jpg,37.5,127.0,South Korea,"
        "mapillary,3,smoke\n",
        encoding="utf-8",
    )

    return path


def test_build_development_queue(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
    )

    assert queue["sample_count"] == 2
    assert queue["schema_version"] == 1
    assert queue["source_split"] == "development"

    assert [record["image_id"] for record in queue["records"]] == ["a", "b"]


def test_split_isolation(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "smoke",
        tmp_path,
    )

    assert queue["sample_count"] == 1
    assert queue["records"][0]["image_id"] == "c"


def test_select_specific_image(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("b",),
    )

    assert queue["sample_count"] == 1
    assert queue["records"][0]["image_id"] == "b"


def test_preserve_requested_order(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("b", "a"),
    )

    assert [record["image_id"] for record in queue["records"]] == ["b", "a"]


def test_missing_image_rejected(
    manifest: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not found"):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("missing",),
        )


def test_other_split_image_rejected(
    manifest: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not found"):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("c",),
        )


def test_duplicate_image_rejected(
    manifest: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("a", "a"),
        )


def test_annotations_initially_pending(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
    )

    for record in queue["records"]:
        assert record["annotation_status"] == "pending"
        assert record["text_regions"] == []
        assert record["image_notes"] == ""


def test_queue_excludes_ground_truth_and_predictions(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
    )

    for record in queue["records"]:
        assert set(record) == {
            "image_id",
            "image_path",
            "annotation_status",
            "text_regions",
            "image_notes",
        }


def test_paths_are_relative(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
    )

    assert queue["source_manifest"] == "manifest.csv"
    assert queue["path_base"] == "repository_root"

    assert queue["records"][0]["image_path"] == "images/a.jpg"


def test_write_queue(
    manifest: Path,
    tmp_path: Path,
) -> None:
    queue = build_queue(
        manifest,
        "development",
        tmp_path,
    )

    output = tmp_path / "annotations" / "pilot.json"

    write_queue(queue, output)

    loaded = json.loads(output.read_text(encoding="utf-8"))

    assert loaded == queue


def test_existing_annotations_not_overwritten(
    tmp_path: Path,
) -> None:
    output = tmp_path / "pilot.json"

    output.write_text(
        "existing annotations",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        write_queue({}, output)

    assert output.read_text(encoding="utf-8") == "existing annotations"


def test_unicode_annotations_preserved(
    tmp_path: Path,
) -> None:
    output = tmp_path / "unicode.json"

    queue = {
        "text": "東京 दिल्ली São Paulo",
    }

    write_queue(queue, output)

    assert json.loads(output.read_text(encoding="utf-8")) == queue
