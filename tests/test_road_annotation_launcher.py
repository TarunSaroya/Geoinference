import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.annotate_roads import (
    build_parser,
    main,
    prepare_annotation_workspace,
    resolve_repository_path,
    validate_dataset_identity,
)
from src.evaluation.road_annotation import (
    RoadAnnotationPoint,
)
from src.evaluation.road_annotation_dataset import (
    load_road_annotations,
)
from src.evaluation.road_annotation_writer import (
    save_road_annotations,
)


@pytest.fixture
def repository(tmp_path):
    root = tmp_path

    evaluation = root / "data" / "evaluation"
    images = evaluation / "images"
    annotations = evaluation / "road_annotations"

    images.mkdir(parents=True)
    annotations.mkdir()

    for name in ("a", "b", "c"):
        (images / f"{name}.jpg").write_bytes(b"synthetic image")

    manifest = evaluation / "manifest.csv"

    manifest.write_text(
        "image_id,image_path,split\n"
        "a,images/a.jpg,smoke\n"
        "b,images/b.jpg,smoke\n"
        "c,images/c.jpg,development\n",
        encoding="utf-8",
    )

    records = []

    for name in ("a", "b"):
        records.append(
            {
                "image_id": name,
                "image_path": (f"data/evaluation/images/{name}.jpg"),
                "annotation_status": "pending",
                "road_visibility": "unknown",
                "marking_visibility": "unknown",
                "road_regions": [],
                "road_markings": [],
                "driving_side": {
                    "side": "unknown",
                    "notes": "",
                },
                "limitations": [],
                "image_notes": "",
            }
        )

    payload = {
        "schema_version": 1,
        "dataset_type": "road_annotation",
        "source_manifest": ("data/evaluation/manifest.csv"),
        "source_split": "smoke",
        "path_base": "repository_root",
        "sample_count": 2,
        "records": records,
    }

    input_path = annotations / "pending.json"
    output_path = annotations / "working.json"

    input_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return root, input_path, output_path


@pytest.fixture
def state(repository):
    root, input_path, output_path = repository

    return prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        require_complete_split=True,
    )


@pytest.fixture
def polygon_points():
    return (
        RoadAnnotationPoint(0.1, 0.5),
        RoadAnnotationPoint(0.9, 0.5),
        RoadAnnotationPoint(0.9, 1.0),
        RoadAnnotationPoint(0.1, 1.0),
    )


def verify_absent_image(session):
    session.set_visibility(
        "absent",
        "absent",
    )

    session.set_image_notes(
        "No road or road markings are visible in the unobstructed scene."
    )

    session.set_driving_side("indeterminate")

    session.verify_current()


def test_resolve_relative_path(repository):
    root, input_path, _ = repository

    result = resolve_repository_path(
        input_path.relative_to(root),
        root,
    )

    assert result == input_path


def test_resolve_absolute_path(repository):
    root, input_path, _ = repository

    assert (
        resolve_repository_path(
            input_path,
            root,
        )
        == input_path
    )


def test_reject_outside_repository(repository):
    root, _, _ = repository

    with pytest.raises(
        ValueError,
        match="outside the repository",
    ):
        resolve_repository_path(
            root.parent / "outside.json",
            root,
        )


def test_prepare_workspace(state):
    assert state.session.image_count == 2
    assert state.session.current_index == 0
    assert state.session.verified_count == 0
    assert not state.session.is_dirty
    assert not state.resumed
    assert not state.persistence.has_saved


def test_prepare_does_not_create_output(
    state,
    repository,
):
    _, _, output_path = repository

    assert not output_path.exists()


def test_prepare_relative_paths(repository):
    root, input_path, output_path = repository

    state = prepare_annotation_workspace(
        input_path=input_path.relative_to(root),
        output_path=output_path.relative_to(root),
        root=root,
    )

    assert state.workspace.input_path == input_path
    assert state.workspace.output_path == output_path


def test_invalid_repository_root(repository):
    root, input_path, output_path = repository

    with pytest.raises(
        ValueError,
        match="existing directory",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root / "missing",
        )


def test_missing_input(repository):
    root, _, output_path = repository

    with pytest.raises(ValueError):
        prepare_annotation_workspace(
            input_path=root / "missing.json",
            output_path=output_path,
            root=root,
        )


def test_reject_identical_paths(repository):
    root, input_path, _ = repository

    with pytest.raises(
        ValueError,
        match="must be different",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=input_path,
            root=root,
        )


def test_reject_invalid_output_extension(repository):
    root, input_path, output_path = repository

    with pytest.raises(
        ValueError,
        match="JSON file",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path.with_suffix(".txt"),
            root=root,
        )


def test_reject_output_outside_repository(repository):
    root, input_path, _ = repository

    with pytest.raises(
        ValueError,
        match="outside the repository",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=root.parent / "working.json",
            root=root,
        )


def test_reject_output_directory(repository):
    root, input_path, output_path = repository

    output_path.mkdir()

    with pytest.raises(
        ValueError,
        match="regular file",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
        )


def test_reject_hard_link_to_original(repository):
    root, input_path, output_path = repository

    try:
        os.link(
            input_path,
            output_path,
        )

    except OSError:
        pytest.skip("Hard links are unavailable on this filesystem")

    with pytest.raises(
        ValueError,
        match="original annotation file",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
            resume=True,
        )


def test_existing_output_requires_resume(repository):
    root, input_path, output_path = repository

    output_path.write_bytes(input_path.read_bytes())

    with pytest.raises(
        FileExistsError,
        match="--resume",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
        )


def test_resume_requires_existing_output(repository):
    root, input_path, output_path = repository

    with pytest.raises(
        FileNotFoundError,
        match="does not exist",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
            resume=True,
        )


def test_resume_existing_output(repository):
    root, input_path, output_path = repository

    output_path.write_bytes(input_path.read_bytes())

    state = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        resume=True,
    )

    assert state.resumed
    assert state.persistence.has_saved
    assert not state.session.is_dirty


def test_identity_accepts_annotation_changes(
    state,
    polygon_points,
):
    state.session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    validate_dataset_identity(
        state.workspace.original_dataset,
        state.session.dataset,
    )


def test_identity_rejects_reordered_images(state):
    original = state.workspace.original_dataset

    reordered = replace(
        original,
        records=tuple(reversed(original.records)),
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        validate_dataset_identity(
            original,
            reordered,
        )


def test_identity_rejects_missing_images(state):
    original = state.workspace.original_dataset

    subset = replace(
        original,
        records=original.records[:1],
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        validate_dataset_identity(
            original,
            subset,
        )


def test_identity_rejects_different_split(state):
    original = state.workspace.original_dataset

    changed = replace(
        original,
        source_split="development",
    )

    with pytest.raises(
        ValueError,
        match="metadata differs",
    ):
        validate_dataset_identity(
            original,
            changed,
        )


def test_identity_rejects_changed_image_id(state):
    original = state.workspace.original_dataset

    changed_record = replace(
        original.records[0],
        image_id="different",
    )

    changed = replace(
        original,
        records=(
            changed_record,
            original.records[1],
        ),
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        validate_dataset_identity(
            original,
            changed,
        )


def test_identity_rejects_changed_image_path(state):
    original = state.workspace.original_dataset

    changed_record = replace(
        original.records[0],
        image_path=Path("different.jpg"),
    )

    changed = replace(
        original,
        records=(
            changed_record,
            original.records[1],
        ),
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        validate_dataset_identity(
            original,
            changed,
        )


def test_identity_rejects_different_manifest(state):
    original = state.workspace.original_dataset

    changed = replace(
        original,
        source_manifest=Path("different.csv"),
    )

    with pytest.raises(
        ValueError,
        match="metadata differs",
    ):
        validate_dataset_identity(
            original,
            changed,
        )


def test_first_save_creates_working_file(
    state,
    repository,
):
    root, _, output_path = repository

    result = state.persistence(state.session.dataset)

    assert result == output_path
    assert output_path.is_file()
    assert state.persistence.has_saved

    loaded = load_road_annotations(
        output_path,
        root=root,
        require_complete_split=True,
    )

    assert loaded == state.session.dataset


def test_save_preserves_original_queue(
    state,
    repository,
    polygon_points,
):
    _, input_path, _ = repository

    original_bytes = input_path.read_bytes()

    state.session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    state.persistence(state.session.dataset)

    assert input_path.read_bytes() == original_bytes


def test_second_save_updates_working_file(
    state,
    repository,
):
    root, _, output_path = repository

    state.persistence(state.session.dataset)

    state.session.set_image_notes("Updated assessment.")

    state.persistence(state.session.dataset)

    loaded = load_road_annotations(
        output_path,
        root=root,
    )

    assert loaded.records[0].image_notes == ("Updated assessment.")


def test_persistence_does_not_mark_session_saved(
    state,
):
    state.session.set_image_notes("Unsaved assessment.")

    state.persistence(state.session.dataset)

    assert state.session.is_dirty

    state.session.mark_saved()

    assert not state.session.is_dirty


def test_first_save_refuses_unexpected_existing_file(
    state,
    repository,
):
    _, _, output_path = repository

    output_path.write_text(
        "unexpected file",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        state.persistence(state.session.dataset)

    assert not state.persistence.has_saved

    assert output_path.read_text(encoding="utf-8") == "unexpected file"


def test_failed_save_preserves_dirty_state(
    state,
    repository,
):
    _, _, output_path = repository

    state.session.set_image_notes("Unsaved annotation.")

    output_path.write_text(
        "unexpected file",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        state.persistence(state.session.dataset)

    assert state.session.is_dirty
    assert not state.persistence.has_saved


def test_save_rejects_different_dataset(state):
    original = state.workspace.original_dataset

    changed = replace(
        original,
        records=original.records[:1],
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        state.persistence(changed)

    assert not state.persistence.has_saved


def test_resume_restores_geometry(
    state,
    repository,
    polygon_points,
):
    root, input_path, output_path = repository

    state.session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    state.persistence(state.session.dataset)

    resumed = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        resume=True,
    )

    assert resumed.session.dataset == (state.session.dataset)

    assert resumed.session.current_record.region_count == 1
    assert not resumed.session.is_dirty


def test_resume_selects_first_unverified(
    state,
    repository,
):
    root, input_path, output_path = repository

    verify_absent_image(state.session)

    state.persistence(state.session.dataset)

    resumed = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        resume=True,
    )

    assert resumed.session.current_index == 1
    assert resumed.session.verified_count == 1


def test_resume_fully_verified_dataset(
    state,
    repository,
):
    root, input_path, output_path = repository

    verify_absent_image(state.session)

    state.session.next_image()

    verify_absent_image(state.session)

    state.persistence(state.session.dataset)

    resumed = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        resume=True,
    )

    assert resumed.session.current_index == 0
    assert resumed.session.verified_count == 2


def test_resume_allows_subsequent_save(
    state,
    repository,
):
    root, input_path, output_path = repository

    state.persistence(state.session.dataset)

    resumed = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
        resume=True,
    )

    resumed.session.set_image_notes("Resumed session.")

    resumed.persistence(resumed.session.dataset)

    loaded = load_road_annotations(
        output_path,
        root=root,
    )

    assert loaded.records[0].image_notes == ("Resumed session.")


def test_resume_rejects_reordered_dataset(
    state,
    repository,
):
    root, input_path, output_path = repository

    reordered = replace(
        state.session.dataset,
        records=tuple(reversed(state.session.dataset.records)),
    )

    save_road_annotations(
        reordered,
        output_path,
        root=root,
    )

    with pytest.raises(
        ValueError,
        match="images differ",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
            resume=True,
        )


def test_complete_split_rejects_partial_queue(
    repository,
):
    root, input_path, output_path = repository

    payload = json.loads(input_path.read_text(encoding="utf-8"))

    payload["records"] = payload["records"][:1]
    payload["sample_count"] = 1

    input_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="complete split",
    ):
        prepare_annotation_workspace(
            input_path=input_path,
            output_path=output_path,
            root=root,
            require_complete_split=True,
        )


def test_partial_queue_allowed_by_default(
    repository,
):
    root, input_path, output_path = repository

    payload = json.loads(input_path.read_text(encoding="utf-8"))

    payload["records"] = payload["records"][:1]
    payload["sample_count"] = 1

    input_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    state = prepare_annotation_workspace(
        input_path=input_path,
        output_path=output_path,
        root=root,
    )

    assert state.session.image_count == 1


def test_parser_defaults():
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "--input",
            "pending.json",
            "--output",
            "working.json",
        ]
    )

    assert arguments.input == Path("pending.json")

    assert arguments.output == Path("working.json")

    assert not arguments.resume
    assert not arguments.check_only
    assert not arguments.require_complete_split


def test_check_only(
    repository,
    capsys,
):
    root, input_path, output_path = repository

    result = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--root",
            str(root),
            "--require-complete-split",
            "--check-only",
        ]
    )

    assert result == 0

    output = capsys.readouterr().out

    assert "Workspace validation: PASSED" in output
    assert "Images: 2" in output
    assert "GUI launch skipped." in output
    assert not output_path.exists()


def test_cli_validation_failure(
    repository,
    capsys,
):
    root, input_path, _ = repository

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--input",
                str(input_path),
                "--output",
                str(input_path),
                "--root",
                str(root),
                "--check-only",
            ]
        )

    assert error.value.code == 1

    output = capsys.readouterr().err

    assert "Workspace validation failed" in output


def test_cli_launch_integration(
    repository,
    monkeypatch,
):
    root, input_path, output_path = repository

    received = []

    def fake_launch(state):
        received.append(state)

    monkeypatch.setattr(
        "scripts.annotate_roads.launch_gui",
        fake_launch,
    )

    result = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--root",
            str(root),
        ]
    )

    assert result == 0
    assert len(received) == 1

    assert received[0].session.image_count == 2

    assert received[0].workspace.output_path == (output_path)


def test_check_only_does_not_launch_gui(
    repository,
    monkeypatch,
):
    root, input_path, output_path = repository

    def unexpected_launch(state):
        pytest.fail("GUI must not launch in check-only mode")

    monkeypatch.setattr(
        "scripts.annotate_roads.launch_gui",
        unexpected_launch,
    )

    assert (
        main(
            [
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--root",
                str(root),
                "--check-only",
            ]
        )
        == 0
    )
