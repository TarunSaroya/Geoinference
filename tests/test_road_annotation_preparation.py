import json
import sys
from pathlib import Path

import pytest

from scripts.prepare_road_annotations import (
    build_queue,
    write_queue,
)
from scripts.prepare_road_annotations import (
    main as prepare_main,
)
from scripts.validate_road_annotations import (
    main as validate_main,
)
from scripts.validate_road_annotations import (
    print_distribution,
    print_summary,
)
from src.evaluation.road_annotation_dataset import (
    load_road_annotations,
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


@pytest.fixture
def queue(manifest, tmp_path):
    return build_queue(
        manifest,
        "development",
        tmp_path,
    )


@pytest.fixture
def annotation_path(queue, tmp_path):
    path = tmp_path / "annotations" / "pilot.json"

    write_queue(queue, path)

    return path


@pytest.fixture
def pending_dataset(annotation_path, tmp_path):
    return load_road_annotations(
        annotation_path,
        root=tmp_path,
    )


@pytest.fixture
def verified_queue(queue):
    for record in queue["records"]:
        record.update(
            {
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
                        "notes": "Visible road surface.",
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
                        "notes": "Visible center marking.",
                    }
                ],
                "driving_side": {
                    "side": "right",
                    "notes": ("Visible opposing traffic establishes direction."),
                },
                "image_notes": "Synthetic verified example.",
            }
        )

    return queue


@pytest.fixture
def verified_path(verified_queue, tmp_path):
    path = tmp_path / "verified.json"

    write_queue(verified_queue, path)

    return path


@pytest.fixture
def verified_dataset(verified_path, tmp_path):
    return load_road_annotations(
        verified_path,
        root=tmp_path,
        require_verified=True,
    )


def test_build_development_queue(queue):
    assert queue["sample_count"] == 2
    assert queue["schema_version"] == 1
    assert queue["dataset_type"] == "road_annotation"
    assert queue["source_split"] == "development"

    assert [record["image_id"] for record in queue["records"]] == ["a", "b"]


def test_split_isolation(manifest, tmp_path):
    result = build_queue(
        manifest,
        "smoke",
        tmp_path,
    )

    assert result["sample_count"] == 1
    assert result["records"][0]["image_id"] == "c"


def test_select_specific_image(manifest, tmp_path):
    result = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("b",),
    )

    assert result["sample_count"] == 1
    assert result["records"][0]["image_id"] == "b"


def test_preserve_requested_order(manifest, tmp_path):
    result = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("b", "a"),
    )

    assert [record["image_id"] for record in result["records"]] == ["b", "a"]


def test_missing_image_rejected(manifest, tmp_path):
    with pytest.raises(
        ValueError,
        match="not found",
    ):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("missing",),
        )


def test_other_split_image_rejected(
    manifest,
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="not found",
    ):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("c",),
        )


def test_duplicate_image_rejected(manifest, tmp_path):
    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        build_queue(
            manifest,
            "development",
            tmp_path,
            image_ids=("a", "a"),
        )


@pytest.mark.parametrize(
    "split",
    ["invalid", "test", ""],
)
def test_unsupported_split(
    manifest,
    tmp_path,
    split,
):
    with pytest.raises(
        ValueError,
        match="Unsupported preparation split",
    ):
        build_queue(
            manifest,
            split,
            tmp_path,
        )


def test_empty_split_rejected(manifest, tmp_path):
    lines = manifest.read_text(encoding="utf-8").splitlines()

    manifest.write_text(
        "\n".join(lines[:3]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="No samples available",
    ):
        build_queue(
            manifest,
            "smoke",
            tmp_path,
        )


def test_annotations_initially_pending(queue):
    for record in queue["records"]:
        assert record["annotation_status"] == "pending"
        assert record["road_visibility"] == "unknown"
        assert record["marking_visibility"] == "unknown"
        assert record["road_regions"] == []
        assert record["road_markings"] == []
        assert record["limitations"] == []
        assert record["image_notes"] == ""


def test_driving_side_initially_unknown(queue):
    for record in queue["records"]:
        assert record["driving_side"] == {
            "side": "unknown",
            "notes": "",
        }


def test_queue_excludes_ground_truth_and_predictions(
    queue,
):
    for record in queue["records"]:
        assert set(record) == {
            "image_id",
            "image_path",
            "annotation_status",
            "road_visibility",
            "marking_visibility",
            "road_regions",
            "road_markings",
            "driving_side",
            "limitations",
            "image_notes",
        }


def test_queue_metadata_fields(queue):
    assert set(queue) == {
        "schema_version",
        "dataset_type",
        "source_manifest",
        "source_split",
        "path_base",
        "sample_count",
        "records",
    }


def test_paths_are_relative(queue):
    assert queue["source_manifest"] == "manifest.csv"
    assert queue["path_base"] == "repository_root"

    assert queue["records"][0]["image_path"] == "images/a.jpg"


def test_manifest_outside_repository_rejected(
    manifest,
    tmp_path,
):
    root = tmp_path / "other_repository"
    root.mkdir()

    with pytest.raises(
        ValueError,
        match="Manifest must be inside",
    ):
        build_queue(
            manifest,
            "development",
            root,
        )


def test_image_outside_repository_rejected(
    tmp_path,
):
    root = tmp_path / "repository"
    root.mkdir()

    outside = tmp_path / "outside.jpg"
    outside.touch()

    manifest = root / "manifest.csv"

    manifest.write_text(
        "image_id,image_path,latitude,longitude,"
        "country,source,source_id,split\n"
        "a,../outside.jpg,28.6,77.2,India,"
        "mapillary,1,development\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Image path outside repository",
    ):
        build_queue(
            manifest,
            "development",
            root,
        )


def test_write_queue(queue, annotation_path):
    loaded = json.loads(
        annotation_path.read_text(
            encoding="utf-8",
        )
    )

    assert loaded == queue


def test_write_queue_creates_parent_directories(
    queue,
    tmp_path,
):
    output = tmp_path / "annotations" / "nested" / "pilot.json"

    write_queue(queue, output)

    assert output.is_file()


def test_existing_annotations_not_overwritten(
    tmp_path,
):
    output = tmp_path / "pilot.json"

    output.write_text(
        "existing annotations",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        write_queue({}, output)

    assert output.read_text(encoding="utf-8") == "existing annotations"


def test_unicode_annotations_preserved(tmp_path):
    output = tmp_path / "unicode.json"

    data = {
        "notes": "東京 दिल्ली São Paulo",
    }

    write_queue(data, output)

    assert (
        json.loads(
            output.read_text(
                encoding="utf-8",
            )
        )
        == data
    )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_values_rejected(
    tmp_path,
    value,
):
    output = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        write_queue(
            {"value": value},
            output,
        )

    assert not output.exists()


def test_queue_ends_with_newline(annotation_path):
    assert annotation_path.read_text(encoding="utf-8").endswith("\n")


def test_generated_queue_loads_successfully(
    pending_dataset,
):
    assert pending_dataset.sample_count == 2
    assert pending_dataset.verified_count == 0
    assert pending_dataset.region_count == 0
    assert pending_dataset.marking_count == 0
    assert not pending_dataset.is_fully_verified


def test_generated_queue_matches_complete_split(
    annotation_path,
    tmp_path,
):
    dataset = load_road_annotations(
        annotation_path,
        root=tmp_path,
        require_complete_split=True,
    )

    assert dataset.sample_count == 2


def test_selected_queue_loads_successfully(
    manifest,
    tmp_path,
):
    result = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("b",),
    )

    output = tmp_path / "subset.json"

    write_queue(result, output)

    dataset = load_road_annotations(
        output,
        root=tmp_path,
    )

    assert dataset.sample_count == 1
    assert dataset.records[0].image_id == "b"


def test_pending_summary(
    pending_dataset,
    capsys,
):
    print_summary(pending_dataset)

    output = capsys.readouterr().out

    assert "Structural validation: PASSED" in output
    assert "Images: 2" in output
    assert "Road regions: 0" in output
    assert "Road markings: 0" in output
    assert "Verified images: 0" in output
    assert "Unverified images: 2" in output
    assert "Formal evaluation ready: False" in output
    assert "pending: 2" in output
    assert "unknown: 2" in output
    assert "EVALUATION WARNING" in output


def test_verified_summary(
    verified_dataset,
    capsys,
):
    print_summary(verified_dataset)

    output = capsys.readouterr().out

    assert "Structural validation: PASSED" in output
    assert "Road regions: 2" in output
    assert "Road markings: 2" in output
    assert "Marking polylines: 4" in output
    assert "Verified images: 2" in output
    assert "Unverified images: 0" in output
    assert "Formal evaluation ready: True" in output
    assert "Determinate driving-side images: 2" in output
    assert "asphalt: 2" in output
    assert "yellow: 2" in output
    assert "dashed: 2" in output
    assert "center: 2" in output
    assert "right: 2" in output
    assert "EVALUATION WARNING" not in output


def test_verbose_summary(
    verified_dataset,
    capsys,
):
    print_summary(
        verified_dataset,
        verbose=True,
    )

    output = capsys.readouterr().out

    assert "Region road_1" in output
    assert "Marking marking_1" in output
    assert "normalized_area=0.400000" in output
    assert "Visible road surface." in output
    assert "Visible center marking." in output
    assert "Driving-side evidence:" in output
    assert "Synthetic verified example." in output


def test_nonverbose_summary(
    verified_dataset,
    capsys,
):
    print_summary(
        verified_dataset,
        verbose=False,
    )

    output = capsys.readouterr().out

    assert "Region road_1" not in output
    assert "Marking marking_1" not in output
    assert "Driving-side evidence:" not in output


def test_skipped_checks_prevent_readiness(
    verified_dataset,
    capsys,
):
    print_summary(
        verified_dataset,
        checks_complete=False,
    )

    output = capsys.readouterr().out

    assert "Formal evaluation ready: False" in output
    assert "Image or manifest validation was skipped." in output
    assert "EVALUATION WARNING" in output


def test_empty_distribution(capsys):
    from collections import Counter

    print_distribution(
        "TEST DISTRIBUTION",
        Counter(),
    )

    output = capsys.readouterr().out

    assert "TEST DISTRIBUTION" in output
    assert "No entries" in output


def test_distribution_order(capsys):
    from collections import Counter

    print_distribution(
        "TEST DISTRIBUTION",
        Counter(
            {
                "z": 1,
                "b": 2,
                "a": 2,
            }
        ),
    )

    lines = capsys.readouterr().out.strip().splitlines()

    assert lines[1:] == [
        "a: 2",
        "b: 2",
        "z: 1",
    ]


def test_prepare_cli(
    manifest,
    tmp_path,
    monkeypatch,
    capsys,
):
    output = tmp_path / "cli_queue.json"

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_road_annotations",
            "--manifest",
            str(manifest),
            "--split",
            "development",
            "--output",
            str(output),
            "--image-id",
            "b",
        ],
    )

    prepare_main()

    dataset = load_road_annotations(
        output,
        root=tmp_path,
    )

    assert dataset.sample_count == 1
    assert dataset.records[0].image_id == "b"

    printed = capsys.readouterr().out

    assert "Images selected: 1" in printed
    assert "Annotation status: pending" in printed
    assert "Ground truth included: False" in printed
    assert "Model predictions included: False" in printed


def test_prepare_cli_overwrite_protection(
    manifest,
    annotation_path,
    tmp_path,
    monkeypatch,
):
    original = annotation_path.read_bytes()

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_road_annotations",
            "--manifest",
            str(manifest),
            "--output",
            str(annotation_path),
        ],
    )

    with pytest.raises(SystemExit) as error:
        prepare_main()

    assert error.value.code == 2
    assert annotation_path.read_bytes() == original


def test_prepare_cli_invalid_image(
    manifest,
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "invalid.json"

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_road_annotations",
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--image-id",
            "missing",
        ],
    )

    with pytest.raises(SystemExit) as error:
        prepare_main()

    assert error.value.code == 2
    assert not output.exists()


def test_validate_cli_pending(
    annotation_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(annotation_path),
            "--root",
            str(tmp_path),
        ],
    )

    validate_main()

    output = capsys.readouterr().out

    assert "Structural validation: PASSED" in output
    assert "Formal evaluation ready: False" in output


def test_validate_cli_verified_gate(
    annotation_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(annotation_path),
            "--root",
            str(tmp_path),
            "--require-verified",
        ],
    )

    with pytest.raises(SystemExit) as error:
        validate_main()

    assert error.value.code == 1

    assert "Annotation validation failed" in capsys.readouterr().err


def test_validate_cli_verified_success(
    verified_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(verified_path),
            "--root",
            str(tmp_path),
            "--require-verified",
            "--require-complete-split",
            "--verbose",
        ],
    )

    validate_main()

    output = capsys.readouterr().out

    assert "Formal evaluation ready: True" in output
    assert "Complete split required: True" in output
    assert "Region road_1" in output


@pytest.mark.parametrize(
    "flag",
    [
        "--skip-image-check",
        "--skip-manifest-check",
    ],
)
def test_verified_gate_requires_all_checks(
    verified_path,
    tmp_path,
    monkeypatch,
    flag,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(verified_path),
            "--root",
            str(tmp_path),
            "--require-verified",
            flag,
        ],
    )

    with pytest.raises(SystemExit) as error:
        validate_main()

    assert error.value.code == 2


def test_validate_cli_skipped_checks(
    verified_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(verified_path),
            "--root",
            str(tmp_path),
            "--skip-image-check",
            "--skip-manifest-check",
        ],
    )

    validate_main()

    output = capsys.readouterr().out

    assert "Image existence check: False" in output
    assert "Manifest consistency check: False" in output
    assert "Formal evaluation ready: False" in output


def test_validate_cli_incomplete_split(
    manifest,
    tmp_path,
    monkeypatch,
):
    result = build_queue(
        manifest,
        "development",
        tmp_path,
        image_ids=("a",),
    )

    output = tmp_path / "subset.json"

    write_queue(result, output)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(output),
            "--root",
            str(tmp_path),
            "--require-complete-split",
        ],
    )

    with pytest.raises(SystemExit) as error:
        validate_main()

    assert error.value.code == 1


def test_validate_cli_invalid_json(
    tmp_path,
    monkeypatch,
    capsys,
):
    output = tmp_path / "invalid.json"

    output.write_text(
        '{"schema_version":',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_road_annotations",
            "--annotations",
            str(output),
            "--root",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit) as error:
        validate_main()

    assert error.value.code == 1

    assert "Annotation validation failed" in capsys.readouterr().err
