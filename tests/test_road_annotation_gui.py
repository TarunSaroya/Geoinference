from pathlib import Path

import pytest

from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadAnnotationDataset,
    RoadAnnotationPoint,
)
from src.evaluation.road_annotation_gui import (
    annotation_entries,
    canvas_coordinates,
    commit_marking,
    commit_region,
    preview_marking,
    preview_polygon,
    validate_visibility_edit,
)
from src.evaluation.road_annotation_session import (
    RoadAnnotationSession,
)
from src.evaluation.road_annotation_viewport import (
    ImageViewport,
    RoadDrawingState,
)


@pytest.fixture
def session():
    dataset = RoadAnnotationDataset(
        schema_version=1,
        dataset_type="road_annotation",
        source_manifest=Path("data/evaluation/manifest.csv"),
        source_split="smoke",
        path_base="repository_root",
        records=(
            ImageRoadAnnotation(
                image_id="image_1",
                image_path=Path("image_1.jpg"),
                annotation_status="pending",
            ),
            ImageRoadAnnotation(
                image_id="image_2",
                image_path=Path("image_2.jpg"),
                annotation_status="pending",
            ),
        ),
    )

    return RoadAnnotationSession(dataset)


@pytest.fixture
def viewport():
    return ImageViewport(
        image_width=1600,
        image_height=800,
        canvas_width=800,
        canvas_height=600,
    )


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
def polygon_drawing(polygon_points):
    drawing = RoadDrawingState()

    drawing.start_polygon()

    for point in polygon_points:
        drawing.add_point(point)

    return drawing


@pytest.fixture
def marking_drawing(line_points):
    drawing = RoadDrawingState()

    drawing.start_polyline()

    for point in line_points:
        drawing.add_point(point)

    return drawing


@pytest.fixture
def region_attributes():
    return {
        "material": "asphalt",
        "limitations": (),
        "notes": "Synthetic road region.",
    }


@pytest.fixture
def marking_attributes():
    return {
        "color": "yellow",
        "pattern": "dashed",
        "role": "center",
        "limitations": (),
        "notes": "Synthetic road marking.",
    }


# Coordinate rendering


def test_canvas_coordinates(viewport):
    points = (
        RoadAnnotationPoint(0, 0),
        RoadAnnotationPoint(0.5, 0.5),
        RoadAnnotationPoint(1, 1),
    )

    result = canvas_coordinates(
        points,
        viewport,
    )

    assert result == pytest.approx(
        (
            0,
            100,
            400,
            300,
            800,
            500,
        )
    )


def test_empty_canvas_coordinates(viewport):
    assert (
        canvas_coordinates(
            (),
            viewport,
        )
        == ()
    )


def test_single_canvas_point(viewport):
    result = canvas_coordinates(
        (RoadAnnotationPoint(0.25, 0.75),),
        viewport,
    )

    assert result == pytest.approx((200, 400))


def test_coordinates_after_resize(viewport):
    points = (RoadAnnotationPoint(0.5, 0.5),)

    resized = viewport.resized(
        1000,
        1000,
    )

    result = canvas_coordinates(
        points,
        resized,
    )

    assert result == pytest.approx((500, 500))


# Polygon preview


def test_preview_polygon(
    polygon_drawing,
    polygon_points,
):
    polygon = preview_polygon(polygon_drawing)

    assert polygon.points == polygon_points

    assert polygon.area == pytest.approx(0.4)


def test_preview_polygon_preserves_draft(
    polygon_drawing,
    polygon_points,
):
    preview_polygon(polygon_drawing)

    assert polygon_drawing.is_active

    assert polygon_drawing.points == (polygon_points)


def test_polygon_preview_wrong_mode(
    marking_drawing,
):
    with pytest.raises(ValueError):
        preview_polygon(marking_drawing)


def test_polygon_preview_inactive():
    drawing = RoadDrawingState()

    with pytest.raises(ValueError):
        preview_polygon(drawing)


def test_incomplete_polygon_preview(
    polygon_drawing,
):
    polygon_drawing.remove_last_point()
    polygon_drawing.remove_last_point()

    original = polygon_drawing.points

    with pytest.raises(ValueError):
        preview_polygon(polygon_drawing)

    assert polygon_drawing.points == original


# Marking preview


def test_preview_marking(
    marking_drawing,
    line_points,
):
    segments = preview_marking(marking_drawing)

    assert len(segments) == 1

    assert segments[0].points == line_points


def test_marking_preview_preserves_draft(
    marking_drawing,
    line_points,
):
    preview_marking(marking_drawing)

    assert marking_drawing.is_active

    assert marking_drawing.points == line_points

    assert marking_drawing.segments == ()


def test_preview_completed_segment(
    marking_drawing,
    line_points,
):
    marking_drawing.finish_segment()

    segments = preview_marking(marking_drawing)

    assert len(segments) == 1

    assert segments[0].points == line_points

    assert marking_drawing.segment_count == 1


def test_preview_disconnected_segments(
    marking_drawing,
    line_points,
    second_line_points,
):
    marking_drawing.finish_segment()

    for point in second_line_points:
        marking_drawing.add_point(point)

    segments = preview_marking(marking_drawing)

    assert len(segments) == 2

    assert segments[0].points == line_points

    assert segments[1].points == (second_line_points)

    assert marking_drawing.segment_count == 1

    assert marking_drawing.point_count == 2


def test_marking_preview_wrong_mode(
    polygon_drawing,
):
    with pytest.raises(ValueError):
        preview_marking(polygon_drawing)


def test_empty_marking_preview():
    drawing = RoadDrawingState()

    drawing.start_polyline()

    with pytest.raises(ValueError):
        preview_marking(drawing)

    assert drawing.is_active


def test_incomplete_marking_preview(
    marking_drawing,
):
    marking_drawing.remove_last_point()

    original = marking_drawing.points

    with pytest.raises(ValueError):
        preview_marking(marking_drawing)

    assert marking_drawing.points == original


def test_duplicate_marking_preview(
    marking_drawing,
    line_points,
):
    marking_drawing.finish_segment()

    for point in line_points:
        marking_drawing.add_point(point)

    with pytest.raises(
        ValueError,
        match="Duplicate marking segment",
    ):
        preview_marking(marking_drawing)

    assert marking_drawing.segment_count == 1

    assert marking_drawing.point_count == 2


# Region commits


def test_commit_region(
    session,
    polygon_drawing,
    region_attributes,
    polygon_points,
):
    region = commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    assert region.region_id == "road_1"

    assert region.material == "asphalt"

    assert region.polygon.points == (polygon_points)

    assert session.current_record.region_count == 1

    assert session.current_record.road_visibility == ("visible")

    assert session.is_dirty

    assert not polygon_drawing.is_active


def test_failed_region_commit_preserves_draft(
    session,
    polygon_drawing,
    region_attributes,
):
    original = polygon_drawing.points

    region_attributes["material"] = "invalid"

    with pytest.raises(ValueError):
        commit_region(
            session,
            polygon_drawing,
            region_attributes,
        )

    assert polygon_drawing.points == original

    assert polygon_drawing.is_active

    assert session.current_record.region_count == 0

    assert not session.is_dirty


def test_region_commit_undo(
    session,
    polygon_drawing,
    region_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    session.undo()

    assert session.current_record.region_count == 0

    assert not session.is_dirty


def test_region_commit_redo(
    session,
    polygon_drawing,
    region_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    session.undo()
    session.redo()

    assert session.current_record.region_count == 1


# Marking commits


def test_commit_marking(
    session,
    marking_drawing,
    marking_attributes,
    line_points,
):
    marking = commit_marking(
        session,
        marking_drawing,
        marking_attributes,
    )

    assert marking.marking_id == "marking_1"

    assert marking.color == "yellow"

    assert marking.pattern == "dashed"

    assert marking.role == "center"

    assert marking.polylines[0].points == (line_points)

    assert session.current_record.marking_count == 1

    assert session.current_record.marking_visibility == ("visible")

    assert session.current_record.road_visibility == ("visible")

    assert not marking_drawing.is_active


def test_commit_multiple_segments(
    session,
    marking_drawing,
    marking_attributes,
    second_line_points,
):
    marking_drawing.finish_segment()

    for point in second_line_points:
        marking_drawing.add_point(point)

    marking = commit_marking(
        session,
        marking_drawing,
        marking_attributes,
    )

    assert marking.polyline_count == 2

    assert not marking_drawing.is_active


@pytest.mark.parametrize(
    "attribute",
    [
        "color",
        "pattern",
        "role",
    ],
)
def test_failed_marking_commit_preserves_draft(
    session,
    marking_drawing,
    marking_attributes,
    attribute,
):
    original = marking_drawing.points

    marking_attributes[attribute] = "invalid"

    with pytest.raises(ValueError):
        commit_marking(
            session,
            marking_drawing,
            marking_attributes,
        )

    assert marking_drawing.points == original

    assert marking_drawing.is_active

    assert session.current_record.marking_count == 0

    assert not session.is_dirty


def test_marking_commit_undo(
    session,
    marking_drawing,
    marking_attributes,
):
    commit_marking(
        session,
        marking_drawing,
        marking_attributes,
    )

    session.undo()

    assert session.current_record.marking_count == 0

    assert not session.is_dirty


def test_commit_only_current_image(
    session,
    polygon_drawing,
    region_attributes,
):
    session.next_image()

    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    assert session.dataset.records[0].region_count == 0

    assert session.dataset.records[1].region_count == 1


# Visibility prevalidation


def test_validate_visibility_edit(session):
    original = session.current_record

    updated = validate_visibility_edit(
        original,
        {
            "road_visibility": "absent",
            "marking_visibility": "absent",
            "image_notes": "No visible road.",
            "limitations": (),
        },
    )

    assert updated.road_visibility == "absent"

    assert updated.marking_visibility == "absent"

    assert updated.annotation_status == ("review_required")

    assert session.current_record == original

    assert not session.is_dirty


def test_invalid_visibility_edit_preserves_record(
    session,
):
    original = session.current_record

    with pytest.raises(ValueError):
        validate_visibility_edit(
            original,
            {
                "road_visibility": "absent",
                "marking_visibility": "visible",
                "image_notes": "",
                "limitations": (),
            },
        )

    assert session.current_record == original

    assert not session.is_dirty


def test_visibility_conflicts_with_existing_region(
    session,
    polygon_drawing,
    region_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    original = session.current_record

    with pytest.raises(ValueError):
        validate_visibility_edit(
            original,
            {
                "road_visibility": "absent",
                "marking_visibility": "absent",
                "image_notes": "",
                "limitations": (),
            },
        )

    assert session.current_record == original


def test_invalid_visibility_limitation(session):
    with pytest.raises(ValueError):
        validate_visibility_edit(
            session.current_record,
            {
                "road_visibility": "uncertain",
                "marking_visibility": "uncertain",
                "image_notes": "",
                "limitations": ("invalid",),
            },
        )


# Annotation list


def test_empty_annotation_entries(session):
    assert annotation_entries(session.current_record) == ()


def test_region_annotation_entry(
    session,
    polygon_drawing,
    region_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    entries = annotation_entries(session.current_record)

    assert entries == (
        (
            "region",
            "road_1",
            "road_1 | asphalt",
        ),
    )


def test_marking_annotation_entry(
    session,
    marking_drawing,
    marking_attributes,
):
    commit_marking(
        session,
        marking_drawing,
        marking_attributes,
    )

    entries = annotation_entries(session.current_record)

    assert entries == (
        (
            "marking",
            "marking_1",
            "marking_1 | yellow | dashed",
        ),
    )


def test_combined_annotation_entries(
    session,
    polygon_drawing,
    marking_drawing,
    region_attributes,
    marking_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    commit_marking(
        session,
        marking_drawing,
        marking_attributes,
    )

    entries = annotation_entries(session.current_record)

    assert len(entries) == 2

    assert entries[0][:2] == (
        "region",
        "road_1",
    )

    assert entries[1][:2] == (
        "marking",
        "marking_1",
    )


def test_annotation_entries_after_delete(
    session,
    polygon_drawing,
    region_attributes,
):
    commit_region(
        session,
        polygon_drawing,
        region_attributes,
    )

    session.delete_road_region("road_1")

    assert annotation_entries(session.current_record) == ()
