import pytest

from tests.test_road_annotation_session import (
    dataset as dataset,
)
from tests.test_road_annotation_session import (
    line_points as line_points,
)
from tests.test_road_annotation_session import (
    marking_session as marking_session,
)
from tests.test_road_annotation_session import (
    polygon_points as polygon_points,
)
from tests.test_road_annotation_session import (
    region_session as region_session,
)
from tests.test_road_annotation_session import (
    repository as repository,
)
from tests.test_road_annotation_session import (
    session as session,
)
from tests.test_road_annotation_session import (
    verified_session as verified_session,
)


def apply_assessment(session):
    return session.set_image_assessment(
        road_visibility="visible",
        marking_visibility="uncertain",
        image_notes="Markings partly obscured by shadow.",
        limitations=("shadow", "distance"),
    )


def test_atomic_assessment_updates_all_fields(session):
    record = apply_assessment(session)

    assert record.road_visibility == "visible"
    assert record.marking_visibility == "uncertain"

    assert record.image_notes == ("Markings partly obscured by shadow.")

    assert record.limitations == (
        "shadow",
        "distance",
    )

    assert record == session.current_record


def test_atomic_assessment_changes_pending_status(session):
    apply_assessment(session)

    assert session.current_record.annotation_status == ("review_required")

    assert session.is_dirty
    assert session.can_undo
    assert not session.can_redo


def test_atomic_assessment_preserves_identity(session):
    original = session.current_record

    updated = apply_assessment(session)

    assert updated.image_id == original.image_id
    assert updated.image_path == original.image_path


def test_atomic_assessment_preserves_other_images(session):
    original = session.dataset.records[1]

    apply_assessment(session)

    assert session.dataset.records[1] == original


def test_atomic_assessment_single_undo(session):
    original = session.dataset

    apply_assessment(session)

    session.undo()

    assert session.dataset == original
    assert not session.can_undo
    assert session.can_redo
    assert not session.is_dirty


def test_atomic_assessment_single_redo(session):
    apply_assessment(session)

    updated = session.dataset

    session.undo()
    session.redo()

    assert session.dataset == updated
    assert session.can_undo
    assert not session.can_redo
    assert session.is_dirty


def test_atomic_assessment_multiple_edits(session):
    original = session.dataset

    apply_assessment(session)

    first = session.dataset

    session.set_image_assessment(
        road_visibility="visible",
        marking_visibility="absent",
        image_notes="No markings on the visible road.",
        limitations=(),
    )

    second = session.dataset

    session.undo()

    assert session.dataset == first

    session.undo()

    assert session.dataset == original

    session.redo()

    assert session.dataset == first

    session.redo()

    assert session.dataset == second


@pytest.mark.parametrize(
    "changes",
    [
        {"road_visibility": "invalid"},
        {"marking_visibility": "invalid"},
        {"image_notes": None},
        {"image_notes": 42},
        {"limitations": ("invalid",)},
        {"limitations": ("blur", "blur")},
        {
            "road_visibility": "absent",
            "marking_visibility": "visible",
        },
        {
            "road_visibility": "not_visible",
            "marking_visibility": "visible",
        },
    ],
)
def test_invalid_assessment_preserves_state(
    session,
    changes,
):
    original = session.dataset

    arguments = {
        "road_visibility": "visible",
        "marking_visibility": "uncertain",
        "image_notes": "Partial visibility.",
        "limitations": ("shadow",),
    }

    arguments.update(changes)

    with pytest.raises(ValueError):
        session.set_image_assessment(**arguments)

    assert session.dataset == original
    assert session.current_index == 0
    assert not session.is_dirty
    assert not session.can_undo
    assert not session.can_redo


def test_invalid_assessment_preserves_existing_undo(
    session,
):
    original = session.dataset

    apply_assessment(session)

    updated = session.dataset

    with pytest.raises(ValueError):
        session.set_image_assessment(
            road_visibility="visible",
            marking_visibility="absent",
            image_notes="Changed assessment.",
            limitations=("invalid",),
        )

    assert session.dataset == updated
    assert session.can_undo

    session.undo()

    assert session.dataset == original
    assert not session.can_undo


def test_invalid_assessment_preserves_redo(session):
    original = session.dataset

    apply_assessment(session)

    updated = session.dataset

    session.undo()

    with pytest.raises(ValueError):
        session.set_image_assessment(
            road_visibility="invalid",
            marking_visibility="absent",
            image_notes="Invalid assessment.",
            limitations=(),
        )

    assert session.dataset == original
    assert not session.can_undo
    assert session.can_redo

    session.redo()

    assert session.dataset == updated


def test_invalid_assessment_preserves_both_histories(
    session,
):
    apply_assessment(session)

    first = session.dataset

    session.set_image_notes("Second edit.")

    second = session.dataset

    session.undo()

    assert session.can_undo
    assert session.can_redo

    with pytest.raises(ValueError):
        session.set_image_assessment(
            road_visibility="visible",
            marking_visibility="invalid",
            image_notes="Invalid assessment.",
            limitations=(),
        )

    assert session.dataset == first
    assert session.can_undo
    assert session.can_redo

    session.redo()

    assert session.dataset == second

    session.undo()

    assert session.dataset == first


def test_successful_assessment_clears_redo(session):
    apply_assessment(session)

    session.undo()

    assert session.can_redo

    session.set_image_assessment(
        road_visibility="absent",
        marking_visibility="absent",
        image_notes="No road in the observable scene.",
        limitations=(),
    )

    assert not session.can_redo
    assert session.can_undo


def test_noop_pending_assessment(session):
    original = session.dataset

    record = session.set_image_assessment(
        road_visibility="unknown",
        marking_visibility="unknown",
        image_notes="",
        limitations=(),
    )

    assert session.dataset == original
    assert record.annotation_status == "pending"

    assert not session.is_dirty
    assert not session.can_undo
    assert not session.can_redo


def test_noop_assessment_creates_no_extra_history(
    session,
):
    original = session.dataset

    apply_assessment(session)

    updated = session.dataset

    apply_assessment(session)

    assert session.dataset == updated

    session.undo()

    assert session.dataset == original
    assert not session.can_undo


def test_noop_assessment_preserves_redo(session):
    apply_assessment(session)

    updated = session.dataset

    session.undo()

    session.set_image_assessment(
        road_visibility="unknown",
        marking_visibility="unknown",
        image_notes="",
        limitations=(),
    )

    assert session.can_redo
    assert not session.can_undo

    session.redo()

    assert session.dataset == updated


def test_assessment_preserves_road_regions(
    region_session,
):
    original = region_session.current_record.road_regions

    apply_assessment(region_session)

    assert region_session.current_record.road_regions == original


def test_assessment_preserves_road_markings(
    marking_session,
):
    original = marking_session.current_record.road_markings

    apply_assessment(marking_session)

    assert marking_session.current_record.road_markings == original


def test_assessment_preserves_driving_side(
    region_session,
):
    region_session.set_driving_side(
        "right",
        "Observable traffic direction.",
    )

    original = region_session.current_record.driving_side

    apply_assessment(region_session)

    assert region_session.current_record.driving_side == original


def test_assessment_rejects_conflicting_road_visibility(
    region_session,
):
    original = region_session.dataset

    with pytest.raises(ValueError):
        region_session.set_image_assessment(
            road_visibility="absent",
            marking_visibility="absent",
            image_notes="Conflicting road assessment.",
            limitations=("shadow",),
        )

    assert region_session.dataset == original


def test_assessment_rejects_conflicting_marking_visibility(
    marking_session,
):
    original = marking_session.dataset

    with pytest.raises(ValueError):
        marking_session.set_image_assessment(
            road_visibility="visible",
            marking_visibility="absent",
            image_notes="Conflicting marking assessment.",
            limitations=(),
        )

    assert marking_session.dataset == original


def test_assessment_rejects_conflicting_driving_side(
    session,
):
    session.set_road_visibility("visible")

    session.set_driving_side(
        "right",
        "Observable traffic direction.",
    )

    original = session.dataset

    with pytest.raises(ValueError):
        session.set_image_assessment(
            road_visibility="not_visible",
            marking_visibility="not_visible",
            image_notes="Road obscured.",
            limitations=("occlusion",),
        )

    assert session.dataset == original


def test_changed_verified_assessment_requires_review(
    verified_session,
):
    assert verified_session.current_record.is_verified

    verified_session.set_image_assessment(
        road_visibility="visible",
        marking_visibility="visible",
        image_notes="Additional review of visible markings.",
        limitations=("shadow",),
    )

    assert not verified_session.current_record.is_verified

    assert verified_session.current_record.annotation_status == "review_required"

    assert verified_session.verified_count == 0


def test_noop_verified_assessment_preserves_status(
    verified_session,
):
    original = verified_session.current_record

    verified_session.mark_saved()

    verified_session.set_image_assessment(
        road_visibility=original.road_visibility,
        marking_visibility=original.marking_visibility,
        image_notes=original.image_notes,
        limitations=original.limitations,
    )

    assert verified_session.current_record == original
    assert verified_session.current_record.is_verified
    assert verified_session.verified_count == 1
    assert not verified_session.is_dirty


def test_invalid_verified_assessment_preserves_status(
    verified_session,
):
    verified_session.mark_saved()

    original = verified_session.dataset

    with pytest.raises(ValueError):
        verified_session.set_image_assessment(
            road_visibility="absent",
            marking_visibility="absent",
            image_notes="Invalid conflicting assessment.",
            limitations=(),
        )

    assert verified_session.dataset == original
    assert verified_session.current_record.is_verified
    assert not verified_session.is_dirty


def test_undo_assessment_restores_verified_status(
    verified_session,
):
    original = verified_session.dataset

    verified_session.mark_saved()

    apply_assessment(verified_session)

    assert not verified_session.current_record.is_verified

    verified_session.undo()

    assert verified_session.dataset == original
    assert verified_session.current_record.is_verified
    assert not verified_session.is_dirty


def test_redo_assessment_restores_review_status(
    verified_session,
):
    apply_assessment(verified_session)

    updated = verified_session.dataset

    verified_session.undo()

    assert verified_session.current_record.is_verified

    verified_session.redo()

    assert verified_session.dataset == updated

    assert verified_session.current_record.annotation_status == "review_required"


def test_assessment_can_be_verified(session):
    session.set_image_assessment(
        road_visibility="absent",
        marking_visibility="absent",
        image_notes="No road in the unobstructed scene.",
        limitations=(),
    )

    session.set_driving_side("indeterminate")

    session.verify_current()

    assert session.current_record.is_verified


def test_assessment_does_not_bypass_verification(
    session,
):
    session.set_image_assessment(
        road_visibility="uncertain",
        marking_visibility="uncertain",
        image_notes="",
        limitations=("blur",),
    )

    session.set_driving_side("indeterminate")

    original = session.dataset

    with pytest.raises(ValueError):
        session.verify_current()

    assert session.dataset == original

    assert session.current_record.annotation_status == ("review_required")


def test_assessment_undo_across_images(session):
    original = session.dataset

    apply_assessment(session)

    first = session.dataset

    session.next_image()

    session.set_image_assessment(
        road_visibility="absent",
        marking_visibility="absent",
        image_notes="No visible road.",
        limitations=(),
    )

    second = session.dataset

    session.undo()

    assert session.current_index == 1
    assert session.dataset == first

    session.undo()

    assert session.current_index == 0
    assert session.dataset == original

    session.redo()

    assert session.current_index == 0
    assert session.dataset == first

    session.redo()

    assert session.current_index == 1
    assert session.dataset == second


def test_assessment_undo_restores_saved_state(session):
    session.mark_saved()

    apply_assessment(session)

    assert session.is_dirty

    session.undo()

    assert not session.is_dirty

    session.redo()

    assert session.is_dirty


def test_assessment_save_snapshot(session):
    apply_assessment(session)

    session.mark_saved()

    assert not session.is_dirty

    session.undo()

    assert session.is_dirty

    session.redo()

    assert not session.is_dirty


def test_assessment_can_clear_notes_and_limitations(
    session,
):
    apply_assessment(session)

    session.set_image_assessment(
        road_visibility="visible",
        marking_visibility="visible",
        image_notes="",
        limitations=(),
    )

    assert session.current_record.image_notes == ""
    assert session.current_record.limitations == ()


def test_assessment_supports_unicode_notes(session):
    notes = "सड़क की सतह अस्पष्ट है।"

    session.set_image_assessment(
        road_visibility="uncertain",
        marking_visibility="uncertain",
        image_notes=notes,
        limitations=("blur",),
    )

    assert session.current_record.image_notes == notes
