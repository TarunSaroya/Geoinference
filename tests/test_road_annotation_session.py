import json
from pathlib import Path

import pytest

from src.evaluation.road_annotation import (
    RoadAnnotationPoint,
    RoadAnnotationPolyline,
)
from src.evaluation.road_annotation_dataset import (
    RoadAnnotationValidationError,
    load_road_annotations,
)
from src.evaluation.road_annotation_session import (
    RoadAnnotationSession,
)
from src.evaluation.road_annotation_writer import (
    save_road_annotations,
    serialize_road_annotations,
)


@pytest.fixture
def repository(tmp_path):
    root = tmp_path

    evaluation_dir = root / "data" / "evaluation"
    image_dir = evaluation_dir / "images"

    image_dir.mkdir(parents=True)

    for name in ("a", "b", "c"):
        (image_dir / f"{name}.jpg").write_bytes(b"synthetic image")

    manifest = evaluation_dir / "manifest.csv"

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

    queue = {
        "schema_version": 1,
        "dataset_type": "road_annotation",
        "source_manifest": ("data/evaluation/manifest.csv"),
        "source_split": "smoke",
        "path_base": "repository_root",
        "sample_count": 2,
        "records": records,
    }

    annotation_path = evaluation_dir / "pending.json"

    annotation_path.write_text(
        json.dumps(queue),
        encoding="utf-8",
    )

    return root, annotation_path


@pytest.fixture
def dataset(repository):
    root, annotation_path = repository

    return load_road_annotations(
        annotation_path,
        root=root,
        require_complete_split=True,
    )


@pytest.fixture
def session(dataset):
    return RoadAnnotationSession(dataset)


@pytest.fixture
def polygon_points():
    return (
        RoadAnnotationPoint(0.1, 0.5),
        RoadAnnotationPoint(0.9, 0.5),
        RoadAnnotationPoint(0.9, 1.0),
        RoadAnnotationPoint(0.1, 1.0),
    )


@pytest.fixture
def line_points():
    return (
        RoadAnnotationPoint(0.5, 0.6),
        RoadAnnotationPoint(0.5, 0.7),
    )


@pytest.fixture
def second_line_points():
    return (
        RoadAnnotationPoint(0.5, 0.8),
        RoadAnnotationPoint(0.5, 0.9),
    )


@pytest.fixture
def region_session(
    session,
    polygon_points,
):
    session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    return session


@pytest.fixture
def marking_session(
    region_session,
    line_points,
):
    region_session.add_road_marking(
        (
            RoadAnnotationPolyline(
                points=line_points,
            ),
        ),
        color="yellow",
        pattern="dashed",
        role="center",
    )

    return region_session


@pytest.fixture
def verified_session(marking_session):
    marking_session.set_driving_side("indeterminate")

    marking_session.verify_current()

    return marking_session


def verify_absent_image(
    session: RoadAnnotationSession,
) -> None:
    session.set_visibility(
        "absent",
        "absent",
    )

    session.set_driving_side("indeterminate")

    session.set_image_notes("No road is visible in the unobstructed scene.")

    session.verify_current()


# Session initialization and navigation


def test_initial_session(session):
    assert session.current_index == 0
    assert session.current_record.image_id == "a"
    assert session.image_count == 2
    assert session.verified_count == 0

    assert not session.is_dirty
    assert not session.can_undo
    assert not session.can_redo

    assert not session.has_previous
    assert session.has_next


def test_invalid_session_dataset():
    with pytest.raises(ValueError):
        RoadAnnotationSession(None)


def test_select_image(session):
    record = session.select_image(1)

    assert record.image_id == "b"
    assert session.current_index == 1

    assert session.has_previous
    assert not session.has_next
    assert not session.is_dirty


@pytest.mark.parametrize(
    "index",
    [-1, 2, True, False, 0.5, "0"],
)
def test_invalid_image_index(
    session,
    index,
):
    with pytest.raises(ValueError):
        session.select_image(index)

    assert session.current_index == 0


def test_select_image_by_id(session):
    record = session.select_image_by_id("b")

    assert record.image_id == "b"
    assert session.current_index == 1


def test_unknown_image_id(session):
    with pytest.raises(
        ValueError,
        match="Unknown image ID",
    ):
        session.select_image_by_id("missing")


def test_next_and_previous_image(session):
    assert session.next_image().image_id == "b"
    assert session.previous_image().image_id == "a"


def test_navigation_boundaries(session):
    with pytest.raises(ValueError):
        session.previous_image()

    session.next_image()

    with pytest.raises(ValueError):
        session.next_image()


def test_next_unverified_image(session):
    verify_absent_image(session)

    result = session.next_unverified_image()

    assert result is not None
    assert result.image_id == "b"


def test_unverified_navigation_wraps(session):
    session.select_image(1)

    result = session.next_unverified_image()

    assert result is not None
    assert result.image_id == "a"


def test_only_current_image_unverified(session):
    session.select_image(1)
    verify_absent_image(session)
    session.select_image(0)

    result = session.next_unverified_image()

    assert result is not None
    assert result.image_id == "a"


def test_all_images_verified_navigation(session):
    verify_absent_image(session)

    session.next_image()
    verify_absent_image(session)

    assert session.next_unverified_image() is None
    assert session.verified_count == 2


# Image attributes


def test_first_edit_changes_status(session):
    session.set_road_visibility("visible")

    assert session.current_record.annotation_status == "review_required"

    assert session.is_dirty
    assert session.can_undo


def test_set_visibility(session):
    session.set_visibility(
        "visible",
        "absent",
    )

    assert session.current_record.road_visibility == "visible"

    assert session.current_record.marking_visibility == "absent"


def test_set_marking_visibility(session):
    session.set_marking_visibility("uncertain")

    assert session.current_record.marking_visibility == "uncertain"


def test_invalid_visibility_preserves_state(session):
    original = session.dataset

    with pytest.raises(ValueError):
        session.set_road_visibility("invalid")

    assert session.dataset == original
    assert not session.can_undo


def test_image_notes(session):
    session.set_image_notes("Road partly obscured.")

    assert session.current_record.image_notes == "Road partly obscured."


def test_image_limitations(session):
    session.set_image_limitations(("blur", "occlusion"))

    assert session.current_record.limitations == (
        "blur",
        "occlusion",
    )


def test_invalid_limitations(session):
    with pytest.raises(ValueError):
        session.set_image_limitations(("invalid",))

    assert not session.is_dirty


def test_duplicate_limitations(session):
    with pytest.raises(ValueError):
        session.set_image_limitations(("blur", "blur"))


def test_set_driving_side(region_session):
    region_session.set_driving_side(
        "right",
        "Observable opposing traffic.",
    )

    assert region_session.current_record.driving_side.side == "right"


def test_driving_side_requires_notes(region_session):
    original = region_session.dataset

    with pytest.raises(ValueError):
        region_session.set_driving_side("left")

    assert region_session.dataset == original


def test_noop_edit_does_not_change_status(session):
    session.set_road_visibility("unknown")

    assert session.current_record.annotation_status == "pending"

    assert not session.is_dirty
    assert not session.can_undo


# Road regions


def test_add_road_region(
    session,
    polygon_points,
):
    region = session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    assert region.region_id == "road_1"
    assert region.material == "asphalt"

    assert session.current_record.region_count == 1

    assert session.current_record.road_visibility == "visible"


def test_multiple_region_ids(
    region_session,
    polygon_points,
):
    region = region_session.add_road_region(
        polygon_points,
        material="gravel",
    )

    assert region.region_id == "road_2"

    assert region_session.current_record.region_count == 2


def test_invalid_polygon_preserves_state(session):
    original = session.dataset

    with pytest.raises(ValueError):
        session.add_road_region(
            (
                RoadAnnotationPoint(0.1, 0.1),
                RoadAnnotationPoint(0.2, 0.2),
            )
        )

    assert session.dataset == original
    assert not session.can_undo


def test_region_preserves_uncertain_visibility(
    session,
    polygon_points,
):
    session.set_road_visibility("uncertain")

    session.add_road_region(
        polygon_points,
        material="asphalt",
    )

    assert session.current_record.road_visibility == "uncertain"


def test_get_road_region(region_session):
    region = region_session.get_road_region("road_1")

    assert region.material == "asphalt"


def test_unknown_region(region_session):
    with pytest.raises(ValueError):
        region_session.get_road_region("missing")


def test_update_region_attributes(region_session):
    region = region_session.update_road_region(
        "road_1",
        material="concrete",
        limitations=("shadow",),
        notes="Visible concrete surface.",
    )

    assert region.material == "concrete"
    assert region.limitations == ("shadow",)

    assert region_session.current_record.road_regions[0] == region


def test_invalid_material_preserves_region(
    region_session,
):
    original = region_session.dataset

    with pytest.raises(ValueError):
        region_session.update_road_region(
            "road_1",
            material="invalid",
        )

    assert region_session.dataset == original


def test_replace_road_polygon(region_session):
    points = (
        RoadAnnotationPoint(0.2, 0.6),
        RoadAnnotationPoint(0.8, 0.6),
        RoadAnnotationPoint(0.5, 0.9),
    )

    updated = region_session.replace_road_polygon(
        "road_1",
        points,
    )

    assert updated.polygon.points == points
    assert updated.material == "asphalt"
    assert updated.region_id == "road_1"


def test_delete_region(region_session):
    region_session.delete_road_region("road_1")

    assert region_session.current_record.region_count == 0

    assert region_session.current_record.road_visibility == "visible"


def test_delete_unknown_region(region_session):
    with pytest.raises(ValueError):
        region_session.delete_road_region("missing")


def test_visibility_conflict_preserves_region(
    region_session,
):
    original = region_session.dataset

    with pytest.raises(ValueError):
        region_session.set_road_visibility("absent")

    assert region_session.dataset == original


# Road markings


def test_add_road_marking(
    session,
    line_points,
):
    marking = session.add_road_marking(
        (
            RoadAnnotationPolyline(
                points=line_points,
            ),
        ),
        color="white",
        pattern="solid",
        role="edge",
    )

    assert marking.marking_id == "marking_1"
    assert marking.color == "white"
    assert marking.polyline_count == 1

    assert session.current_record.road_visibility == "visible"

    assert session.current_record.marking_visibility == "visible"


def test_multiple_marking_ids(
    marking_session,
    second_line_points,
):
    marking = marking_session.add_road_marking(
        (
            RoadAnnotationPolyline(
                points=second_line_points,
            ),
        ),
    )

    assert marking.marking_id == "marking_2"

    assert marking_session.current_record.marking_count == 2


def test_empty_marking_rejected(session):
    with pytest.raises(ValueError):
        session.add_road_marking(())

    assert not session.is_dirty


def test_get_marking(marking_session):
    marking = marking_session.get_road_marking("marking_1")

    assert marking.pattern == "dashed"


def test_unknown_marking(marking_session):
    with pytest.raises(ValueError):
        marking_session.get_road_marking("missing")


def test_update_marking_attributes(
    marking_session,
):
    updated = marking_session.update_road_marking(
        "marking_1",
        color="white",
        pattern="solid",
        role="edge",
        limitations=("distance",),
        notes="Visible white edge marking.",
    )

    assert updated.color == "white"
    assert updated.pattern == "solid"
    assert updated.role == "edge"
    assert updated.limitations == ("distance",)


def test_invalid_marking_attributes(
    marking_session,
):
    original = marking_session.dataset

    with pytest.raises(ValueError):
        marking_session.update_road_marking(
            "marking_1",
            color="invalid",
            pattern="solid",
            role="edge",
        )

    assert marking_session.dataset == original


def test_append_marking_segment(
    marking_session,
    second_line_points,
):
    updated = marking_session.append_marking_polyline(
        "marking_1",
        second_line_points,
    )

    assert updated.polyline_count == 2

    assert updated.polylines[1].points == second_line_points

    assert marking_session.current_record.marking_count == 1


def test_duplicate_marking_segment(
    marking_session,
    line_points,
):
    original = marking_session.dataset

    with pytest.raises(ValueError):
        marking_session.append_marking_polyline(
            "marking_1",
            line_points,
        )

    assert marking_session.dataset == original


def test_replace_marking_segment(
    marking_session,
    second_line_points,
):
    updated = marking_session.replace_marking_polyline(
        "marking_1",
        0,
        second_line_points,
    )

    assert updated.polyline_count == 1

    assert updated.polylines[0].points == second_line_points


@pytest.mark.parametrize(
    "index",
    [-1, 1, True, 0.5],
)
def test_invalid_segment_index(
    marking_session,
    second_line_points,
    index,
):
    with pytest.raises(ValueError):
        marking_session.replace_marking_polyline(
            "marking_1",
            index,
            second_line_points,
        )


def test_delete_marking_segment(
    marking_session,
    second_line_points,
):
    marking_session.append_marking_polyline(
        "marking_1",
        second_line_points,
    )

    updated = marking_session.delete_marking_polyline(
        "marking_1",
        0,
    )

    assert updated.polyline_count == 1

    assert updated.polylines[0].points == second_line_points


def test_delete_final_segment_rejected(
    marking_session,
):
    with pytest.raises(
        ValueError,
        match="final polyline",
    ):
        marking_session.delete_marking_polyline(
            "marking_1",
            0,
        )


def test_delete_marking(marking_session):
    marking_session.delete_road_marking("marking_1")

    assert marking_session.current_record.marking_count == 0

    assert marking_session.current_record.marking_visibility == "visible"


def test_marking_visibility_conflict(
    marking_session,
):
    original = marking_session.dataset

    with pytest.raises(ValueError):
        marking_session.set_marking_visibility("absent")

    assert marking_session.dataset == original


# Verification and reset


def test_pending_verification_rejected(session):
    original = session.dataset

    with pytest.raises(ValueError):
        session.verify_current()

    assert session.dataset == original
    assert not session.can_undo


def test_verify_visible_annotation(
    verified_session,
):
    assert verified_session.current_record.is_verified
    assert verified_session.verified_count == 1


def test_verify_absent_annotation(session):
    verify_absent_image(session)

    assert session.current_record.is_verified


def test_uncertain_requires_notes(session):
    session.set_visibility(
        "uncertain",
        "uncertain",
    )

    session.set_driving_side("indeterminate")

    with pytest.raises(
        ValueError,
        match="notes",
    ):
        session.verify_current()

    session.set_image_notes("Heavy blur obscures road features.")

    session.verify_current()

    assert session.current_record.is_verified


def test_unknown_material_requires_notes(
    region_session,
):
    region_session.update_road_region(
        "road_1",
        material="unknown",
    )

    region_session.set_marking_visibility("absent")

    region_session.set_driving_side("indeterminate")

    region_session.set_image_notes("No markings on the visible road.")

    with pytest.raises(
        ValueError,
        match="unknown material",
    ):
        region_session.verify_current()

    region_session.update_road_region(
        "road_1",
        material="unknown",
        notes="Surface texture obscured by shadow.",
    )

    region_session.verify_current()

    assert region_session.current_record.is_verified


def test_edit_verified_record(
    verified_session,
):
    verified_session.set_image_notes("Additional visual review.")

    assert not verified_session.current_record.is_verified

    assert verified_session.current_record.annotation_status == "review_required"


def test_noop_verified_edit(
    verified_session,
):
    verified_session.mark_saved()

    verified_session.set_road_visibility("visible")

    assert verified_session.current_record.is_verified
    assert not verified_session.is_dirty


def test_mark_review_required(
    verified_session,
):
    verified_session.mark_review_required()

    assert verified_session.current_record.annotation_status == "review_required"


def test_reset_annotation(
    verified_session,
):
    verified_session.reset_current()

    record = verified_session.current_record

    assert record.image_id == "a"
    assert record.annotation_status == "pending"
    assert record.road_visibility == "unknown"
    assert record.marking_visibility == "unknown"
    assert record.region_count == 0
    assert record.marking_count == 0
    assert record.driving_side.side == "unknown"


# Undo, redo and dirty state


def test_undo_edit(session):
    session.set_image_notes("First edit")

    session.undo()

    assert session.current_record.image_notes == ""
    assert not session.is_dirty
    assert session.can_redo


def test_redo_edit(session):
    session.set_image_notes("First edit")

    session.undo()
    session.redo()

    assert session.current_record.image_notes == "First edit"

    assert session.is_dirty


def test_empty_undo(session):
    with pytest.raises(ValueError):
        session.undo()


def test_empty_redo(session):
    with pytest.raises(ValueError):
        session.redo()


def test_new_edit_clears_redo(session):
    session.set_image_notes("First edit")

    session.undo()

    session.set_image_notes("Second edit")

    assert not session.can_redo


def test_undo_across_images(session):
    session.set_image_notes("Image A")

    session.next_image()
    session.set_image_notes("Image B")

    session.undo()

    assert session.current_record.image_id == "b"
    assert session.current_record.image_notes == ""

    session.undo()

    assert session.current_record.image_id == "a"
    assert session.current_record.image_notes == ""


def test_redo_across_images(session):
    session.set_image_notes("Image A")

    session.next_image()
    session.set_image_notes("Image B")

    session.undo()
    session.undo()

    session.redo()

    assert session.current_record.image_id == "a"

    session.redo()

    assert session.current_record.image_id == "b"

    assert session.current_record.image_notes == "Image B"


def test_undo_verification(
    verified_session,
):
    verified_session.undo()

    assert verified_session.current_record.annotation_status == "review_required"


def test_undo_reset(
    verified_session,
):
    original = verified_session.dataset

    verified_session.reset_current()
    verified_session.undo()

    assert verified_session.dataset == original


def test_mark_saved(session):
    session.set_image_notes("Saved annotation")

    assert session.is_dirty

    session.mark_saved()

    assert not session.is_dirty


def test_undo_to_saved_state(session):
    session.set_image_notes("Saved annotation")
    session.mark_saved()

    session.set_image_notes("Unsaved annotation")

    assert session.is_dirty

    session.undo()

    assert not session.is_dirty


def test_undo_before_saved_state(session):
    session.set_image_notes("Saved annotation")
    session.mark_saved()

    session.undo()

    assert session.is_dirty


def test_invalid_edit_preserves_redo(session):
    session.set_image_notes("First edit")
    session.undo()

    with pytest.raises(ValueError):
        session.set_road_visibility("invalid")

    assert session.can_redo
    assert not session.is_dirty


# Serialization


def test_serialize_pending_dataset(
    dataset,
    repository,
):
    root, _ = repository

    payload = serialize_road_annotations(
        dataset,
        root,
    )

    assert payload["schema_version"] == 1
    assert payload["dataset_type"] == "road_annotation"
    assert payload["sample_count"] == 2

    assert payload["source_manifest"] == "data/evaluation/manifest.csv"

    assert payload["records"][0]["image_path"] == "data/evaluation/images/a.jpg"

    assert payload["records"][0]["annotation_status"] == "pending"


def test_serialize_geometry(
    marking_session,
    repository,
):
    root, _ = repository

    payload = serialize_road_annotations(
        marking_session.dataset,
        root,
    )

    record = payload["records"][0]

    assert record["road_regions"][0]["polygon"] == [
        [0.1, 0.5],
        [0.9, 0.5],
        [0.9, 1.0],
        [0.1, 1.0],
    ]

    assert record["road_markings"][0]["polylines"] == [
        [
            [0.5, 0.6],
            [0.5, 0.7],
        ]
    ]


def test_serialize_multiple_polylines(
    marking_session,
    second_line_points,
    repository,
):
    root, _ = repository

    marking_session.append_marking_polyline(
        "marking_1",
        second_line_points,
    )

    payload = serialize_road_annotations(
        marking_session.dataset,
        root,
    )

    polylines = payload["records"][0]["road_markings"][0]["polylines"]

    assert len(polylines) == 2


def test_serialize_invalid_dataset(repository):
    root, _ = repository

    with pytest.raises(ValueError):
        serialize_road_annotations(
            None,
            root,
        )


# Persistence


def test_save_and_reload_pending(
    dataset,
    repository,
):
    root, _ = repository

    destination = save_road_annotations(
        dataset,
        Path("annotations/pending.json"),
        root=root,
        require_complete_split=True,
    )

    assert destination.is_file()

    loaded = load_road_annotations(
        destination,
        root=root,
        require_complete_split=True,
    )

    assert loaded == dataset


def test_save_and_reload_edited(
    marking_session,
    repository,
):
    root, _ = repository

    destination = save_road_annotations(
        marking_session.dataset,
        Path("annotations/working.json"),
        root=root,
    )

    loaded = load_road_annotations(
        destination,
        root=root,
    )

    assert loaded == marking_session.dataset


def test_save_and_reload_verified(
    verified_session,
    repository,
):
    root, _ = repository

    verified_session.next_image()
    verify_absent_image(verified_session)

    destination = save_road_annotations(
        verified_session.dataset,
        Path("annotations/verified.json"),
        root=root,
        require_verified=True,
        require_complete_split=True,
    )

    loaded = load_road_annotations(
        destination,
        root=root,
        require_verified=True,
        require_complete_split=True,
    )

    assert loaded == verified_session.dataset
    assert loaded.is_fully_verified


def test_save_refuses_overwrite(
    dataset,
    repository,
):
    root, original = repository

    before = original.read_bytes()

    with pytest.raises(FileExistsError):
        save_road_annotations(
            dataset,
            original,
            root=root,
        )

    assert original.read_bytes() == before


def test_explicit_overwrite(
    session,
    repository,
):
    root, original = repository

    session.set_image_notes("Updated annotation")

    save_road_annotations(
        session.dataset,
        original,
        root=root,
        overwrite=True,
    )

    loaded = load_road_annotations(
        original,
        root=root,
    )

    assert loaded == session.dataset


def test_failed_validation_preserves_existing_file(
    dataset,
    repository,
):
    root, original = repository

    before = original.read_bytes()

    with pytest.raises(RoadAnnotationValidationError):
        save_road_annotations(
            dataset,
            original,
            root=root,
            overwrite=True,
            require_verified=True,
        )

    assert original.read_bytes() == before


def test_failed_validation_does_not_publish(
    dataset,
    repository,
):
    root, _ = repository

    destination = root / "invalid.json"

    with pytest.raises(RoadAnnotationValidationError):
        save_road_annotations(
            dataset,
            destination,
            root=root,
            require_verified=True,
        )

    assert not destination.exists()


def test_temporary_file_cleanup(
    dataset,
    repository,
):
    root, _ = repository

    destination = root / "invalid.json"

    with pytest.raises(RoadAnnotationValidationError):
        save_road_annotations(
            dataset,
            destination,
            root=root,
            require_verified=True,
        )

    assert not tuple(root.glob(".invalid_*.tmp"))


def test_successful_save_cleans_temporary_file(
    dataset,
    repository,
):
    root, _ = repository

    save_road_annotations(
        dataset,
        Path("working.json"),
        root=root,
    )

    assert not tuple(root.glob(".working_*.tmp"))


def test_destination_outside_repository(
    dataset,
    repository,
):
    root, _ = repository

    with pytest.raises(
        ValueError,
        match="inside repository",
    ):
        save_road_annotations(
            dataset,
            root.parent / "outside.json",
            root=root,
        )


def test_invalid_destination_extension(
    dataset,
    repository,
):
    root, _ = repository

    with pytest.raises(
        ValueError,
        match="JSON",
    ):
        save_road_annotations(
            dataset,
            Path("annotations.txt"),
            root=root,
        )


def test_missing_image_prevents_save(
    dataset,
    repository,
):
    root, _ = repository

    dataset.records[0].image_path.unlink()

    with pytest.raises(RoadAnnotationValidationError):
        save_road_annotations(
            dataset,
            Path("working.json"),
            root=root,
        )

    assert not (root / "working.json").exists()


def test_missing_manifest_prevents_save(
    dataset,
    repository,
):
    root, _ = repository

    dataset.source_manifest.unlink()

    with pytest.raises(RoadAnnotationValidationError):
        save_road_annotations(
            dataset,
            Path("working.json"),
            root=root,
        )


def test_unicode_notes_roundtrip(
    session,
    repository,
):
    root, _ = repository

    notes = "सड़क की सतह अस्पष्ट है।"

    session.set_image_notes(notes)

    destination = save_road_annotations(
        session.dataset,
        Path("working.json"),
        root=root,
    )

    assert notes in destination.read_text(encoding="utf-8")

    loaded = load_road_annotations(
        destination,
        root=root,
    )

    assert loaded.records[0].image_notes == notes


def test_saved_file_has_final_newline(
    dataset,
    repository,
):
    root, _ = repository

    destination = save_road_annotations(
        dataset,
        Path("working.json"),
        root=root,
    )

    assert destination.read_bytes().endswith(b"\n")


def test_save_does_not_mark_session_saved(
    session,
    repository,
):
    root, _ = repository

    session.set_image_notes("Edited")

    save_road_annotations(
        session.dataset,
        Path("working.json"),
        root=root,
    )

    assert session.is_dirty

    session.mark_saved()

    assert not session.is_dirty


def test_resume_saved_session(
    marking_session,
    repository,
):
    root, _ = repository

    destination = save_road_annotations(
        marking_session.dataset,
        Path("working.json"),
        root=root,
    )

    loaded = load_road_annotations(
        destination,
        root=root,
    )

    resumed = RoadAnnotationSession(loaded)

    assert resumed.dataset == marking_session.dataset
    assert not resumed.is_dirty
    assert not resumed.can_undo

    assert resumed.current_record.region_count == 1
    assert resumed.current_record.marking_count == 1
