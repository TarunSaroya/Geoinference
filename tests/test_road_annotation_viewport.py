from dataclasses import FrozenInstanceError

import pytest

from src.evaluation.road_annotation import (
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
)
from src.evaluation.road_annotation_viewport import (
    CanvasPoint,
    ImageViewport,
    RoadDrawingState,
)


@pytest.fixture
def viewport():
    return ImageViewport(
        image_width=1600,
        image_height=800,
        canvas_width=800,
        canvas_height=600,
    )


@pytest.fixture
def drawing():
    return RoadDrawingState()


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


def add_points(drawing, points):
    for point in points:
        drawing.add_point(point)


# Canvas points


def test_canvas_point():
    point = CanvasPoint(10, 20)

    assert point.x == 10
    assert point.y == 20
    assert point.as_tuple() == (10, 20)


def test_canvas_point_fractional_coordinates():
    point = CanvasPoint(10.5, 20.25)

    assert point.as_tuple() == (
        10.5,
        20.25,
    )


def test_canvas_point_negative_coordinates():
    point = CanvasPoint(-10, -20)

    assert point.as_tuple() == (
        -10,
        -20,
    )


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        "10",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_canvas_x(value):
    with pytest.raises(ValueError):
        CanvasPoint(value, 0)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        None,
        "10",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_canvas_y(value):
    with pytest.raises(ValueError):
        CanvasPoint(0, value)


def test_canvas_point_immutable():
    point = CanvasPoint(1, 2)

    with pytest.raises(FrozenInstanceError):
        point.x = 3


# Viewport validation


@pytest.mark.parametrize(
    "field",
    [
        "image_width",
        "image_height",
        "canvas_width",
        "canvas_height",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        False,
        10.5,
        "100",
        None,
    ],
)
def test_invalid_viewport_dimensions(
    field,
    value,
):
    dimensions = {
        "image_width": 1600,
        "image_height": 800,
        "canvas_width": 800,
        "canvas_height": 600,
    }

    dimensions[field] = value

    with pytest.raises(ValueError):
        ImageViewport(**dimensions)


def test_viewport_immutable(viewport):
    with pytest.raises(FrozenInstanceError):
        viewport.canvas_width = 100


# Image placement


def test_landscape_image(viewport):
    assert viewport.scale == pytest.approx(0.5)

    assert viewport.display_size == (
        800,
        400,
    )

    assert viewport.offset_x == 0
    assert viewport.offset_y == 100

    assert viewport.bounds == (
        0,
        100,
        800,
        500,
    )


def test_portrait_image():
    viewport = ImageViewport(
        image_width=800,
        image_height=1600,
        canvas_width=600,
        canvas_height=800,
    )

    assert viewport.display_size == (
        400,
        800,
    )

    assert viewport.offset_x == 100
    assert viewport.offset_y == 0


def test_square_image():
    viewport = ImageViewport(
        image_width=1000,
        image_height=1000,
        canvas_width=800,
        canvas_height=600,
    )

    assert viewport.display_size == (
        600,
        600,
    )

    assert viewport.offset_x == 100
    assert viewport.offset_y == 0


def test_matching_aspect_ratio():
    viewport = ImageViewport(
        image_width=1600,
        image_height=800,
        canvas_width=800,
        canvas_height=400,
    )

    assert viewport.bounds == (
        0,
        0,
        800,
        400,
    )


def test_image_upscaling():
    viewport = ImageViewport(
        image_width=100,
        image_height=50,
        canvas_width=800,
        canvas_height=600,
    )

    assert viewport.scale == 8

    assert viewport.display_size == (
        800,
        400,
    )


def test_odd_canvas_dimensions():
    viewport = ImageViewport(
        image_width=100,
        image_height=100,
        canvas_width=101,
        canvas_height=100,
    )

    assert viewport.display_size == (
        100,
        100,
    )

    assert viewport.offset_x == 0


def test_minimum_display_dimension():
    viewport = ImageViewport(
        image_width=100000,
        image_height=1,
        canvas_width=100,
        canvas_height=100,
    )

    assert viewport.display_size == (
        100,
        1,
    )


@pytest.mark.parametrize(
    "image_width,image_height,canvas_width,canvas_height",
    [
        (1920, 1080, 1000, 700),
        (1080, 1920, 1000, 700),
        (4000, 3000, 801, 601),
        (3000, 4000, 801, 601),
        (1, 1, 1, 1),
        (10000, 1, 1, 1),
    ],
)
def test_display_fits_canvas(
    image_width,
    image_height,
    canvas_width,
    canvas_height,
):
    viewport = ImageViewport(
        image_width=image_width,
        image_height=image_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
    )

    assert viewport.left >= 0
    assert viewport.top >= 0

    assert viewport.right <= canvas_width
    assert viewport.bottom <= canvas_height

    assert viewport.display_width >= 1
    assert viewport.display_height >= 1


# Canvas boundary checks


@pytest.mark.parametrize(
    "x,y",
    [
        (0, 100),
        (800, 100),
        (0, 500),
        (800, 500),
        (400, 300),
    ],
)
def test_contains_image_points(
    viewport,
    x,
    y,
):
    assert viewport.contains(CanvasPoint(x, y))


@pytest.mark.parametrize(
    "x,y",
    [
        (400, 99),
        (400, 501),
        (-1, 300),
        (801, 300),
        (0, 0),
        (800, 600),
    ],
)
def test_rejects_outside_points(
    viewport,
    x,
    y,
):
    assert not viewport.contains(CanvasPoint(x, y))


def test_portrait_letterbox():
    viewport = ImageViewport(
        image_width=800,
        image_height=1600,
        canvas_width=600,
        canvas_height=800,
    )

    assert not viewport.contains(CanvasPoint(99, 400))

    assert not viewport.contains(CanvasPoint(501, 400))

    assert viewport.contains(CanvasPoint(100, 400))


# Coordinate transformations


def test_canvas_center_to_normalized(
    viewport,
):
    point = viewport.canvas_to_normalized(CanvasPoint(400, 300))

    assert point == RoadAnnotationPoint(
        0.5,
        0.5,
    )


@pytest.mark.parametrize(
    "x,y,expected_x,expected_y",
    [
        (0, 100, 0, 0),
        (800, 100, 1, 0),
        (0, 500, 0, 1),
        (800, 500, 1, 1),
        (200, 200, 0.25, 0.25),
        (600, 400, 0.75, 0.75),
    ],
)
def test_canvas_to_normalized(
    viewport,
    x,
    y,
    expected_x,
    expected_y,
):
    point = viewport.canvas_to_normalized(CanvasPoint(x, y))

    assert point.x == pytest.approx(expected_x)

    assert point.y == pytest.approx(expected_y)


@pytest.mark.parametrize(
    "x,y",
    [
        (400, 50),
        (400, 550),
        (-1, 300),
        (801, 300),
    ],
)
def test_outside_conversion_rejected(
    viewport,
    x,
    y,
):
    with pytest.raises(
        ValueError,
        match="outside displayed image",
    ):
        viewport.canvas_to_normalized(CanvasPoint(x, y))


def test_normalized_center_to_canvas(
    viewport,
):
    point = viewport.normalized_to_canvas(RoadAnnotationPoint(0.5, 0.5))

    assert point == CanvasPoint(
        400,
        300,
    )


@pytest.mark.parametrize(
    "x,y",
    [
        (0, 0),
        (1, 1),
        (0, 1),
        (1, 0),
        (0.25, 0.75),
        (0.123456, 0.987654),
    ],
)
def test_normalized_roundtrip(
    viewport,
    x,
    y,
):
    original = RoadAnnotationPoint(x, y)

    canvas = viewport.normalized_to_canvas(original)

    restored = viewport.canvas_to_normalized(canvas)

    assert restored.x == pytest.approx(original.x)

    assert restored.y == pytest.approx(original.y)


def test_canvas_roundtrip(viewport):
    original = CanvasPoint(
        123.45,
        234.56,
    )

    normalized = viewport.canvas_to_normalized(original)

    restored = viewport.normalized_to_canvas(normalized)

    assert restored.x == pytest.approx(original.x)

    assert restored.y == pytest.approx(original.y)


def test_normalized_to_original_image(
    viewport,
):
    point = viewport.normalized_to_image(RoadAnnotationPoint(0.5, 0.75))

    assert point == CanvasPoint(
        800,
        600,
    )


def test_original_image_to_normalized(
    viewport,
):
    point = viewport.image_to_normalized(CanvasPoint(400, 600))

    assert point == RoadAnnotationPoint(
        0.25,
        0.75,
    )


def test_original_image_boundary(viewport):
    point = viewport.image_to_normalized(CanvasPoint(1600, 800))

    assert point == RoadAnnotationPoint(
        1,
        1,
    )


@pytest.mark.parametrize(
    "x,y",
    [
        (-1, 400),
        (1601, 400),
        (800, -1),
        (800, 801),
    ],
)
def test_outside_original_image(
    viewport,
    x,
    y,
):
    with pytest.raises(ValueError):
        viewport.image_to_normalized(CanvasPoint(x, y))


# Resizing


def test_resize_viewport(viewport):
    resized = viewport.resized(
        1000,
        1000,
    )

    assert resized.image_width == 1600
    assert resized.image_height == 800

    assert resized.display_size == (
        1000,
        500,
    )

    assert resized.offset_y == 250

    assert viewport.canvas_width == 800
    assert viewport.canvas_height == 600


def test_resize_preserves_normalized_point(
    viewport,
):
    original = RoadAnnotationPoint(
        0.25,
        0.75,
    )

    resized = viewport.resized(
        1200,
        900,
    )

    canvas = resized.normalized_to_canvas(original)

    restored = resized.canvas_to_normalized(canvas)

    assert restored.x == pytest.approx(original.x)

    assert restored.y == pytest.approx(original.y)


def test_invalid_resize(viewport):
    with pytest.raises(ValueError):
        viewport.resized(0, 100)


# Drawing initialization


def test_initial_drawing_state(drawing):
    assert drawing.mode is None
    assert not drawing.is_active
    assert not drawing.has_geometry

    assert drawing.points == ()
    assert drawing.segments == ()

    assert drawing.point_count == 0
    assert drawing.segment_count == 0

    assert not drawing.can_remove_point
    assert not drawing.can_finish_polygon
    assert not drawing.can_finish_segment
    assert not drawing.can_finish_marking


def test_start_polygon(drawing):
    drawing.start_polygon()

    assert drawing.is_active
    assert drawing.mode == "polygon"
    assert not drawing.has_geometry


def test_start_polyline(drawing):
    drawing.start_polyline()

    assert drawing.is_active
    assert drawing.mode == "polyline"


@pytest.mark.parametrize(
    "mode",
    [
        "invalid",
        "point",
        "",
        None,
    ],
)
def test_invalid_drawing_mode(
    drawing,
    mode,
):
    with pytest.raises(ValueError):
        drawing.start(mode)

    assert not drawing.is_active


def test_cannot_replace_active_mode(drawing):
    drawing.start_polygon()

    with pytest.raises(
        ValueError,
        match="active drawing",
    ):
        drawing.start_polyline()

    assert drawing.mode == "polygon"


# Draft point management


def test_add_point(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    result = drawing.add_point(polygon_points[0])

    assert result == polygon_points[0]

    assert drawing.points == (polygon_points[0],)

    assert drawing.point_count == 1
    assert drawing.has_geometry
    assert drawing.can_remove_point


def test_add_point_without_active_drawing(
    drawing,
):
    with pytest.raises(ValueError):
        drawing.add_point(RoadAnnotationPoint(0.5, 0.5))


def test_invalid_point_type(drawing):
    drawing.start_polygon()

    with pytest.raises(ValueError):
        drawing.add_point(CanvasPoint(10, 20))

    assert drawing.point_count == 0


def test_add_canvas_point(
    drawing,
    viewport,
):
    drawing.start_polygon()

    point = drawing.add_canvas_point(
        CanvasPoint(400, 300),
        viewport,
    )

    assert point == RoadAnnotationPoint(
        0.5,
        0.5,
    )


def test_outside_canvas_click_preserves_draft(
    drawing,
    viewport,
):
    drawing.start_polygon()

    drawing.add_canvas_point(
        CanvasPoint(400, 300),
        viewport,
    )

    original = drawing.points

    with pytest.raises(ValueError):
        drawing.add_canvas_point(
            CanvasPoint(400, 50),
            viewport,
        )

    assert drawing.points == original


@pytest.mark.parametrize(
    "mode",
    [
        "polygon",
        "polyline",
    ],
)
def test_consecutive_duplicate_rejected(
    drawing,
    mode,
):
    drawing.start(mode)

    point = RoadAnnotationPoint(
        0.5,
        0.5,
    )

    drawing.add_point(point)

    with pytest.raises(ValueError):
        drawing.add_point(point)

    assert drawing.point_count == 1


def test_polygon_duplicate_vertex(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    with pytest.raises(
        ValueError,
        match="duplicate",
    ):
        drawing.add_point(polygon_points[0])

    assert drawing.point_count == 4


def test_remove_last_point(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    removed = drawing.remove_last_point()

    assert removed == polygon_points[-1]

    assert drawing.points == (polygon_points[:-1])


def test_remove_point_empty_drawing(
    drawing,
):
    drawing.start_polygon()

    with pytest.raises(ValueError):
        drawing.remove_last_point()


def test_remove_point_inactive(drawing):
    with pytest.raises(ValueError):
        drawing.remove_last_point()


def test_clear_points(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    drawing.clear_current_points()

    assert drawing.is_active
    assert drawing.points == ()
    assert not drawing.has_geometry


def test_clear_inactive_drawing(drawing):
    with pytest.raises(ValueError):
        drawing.clear_current_points()


# Polygon drawing


def test_polygon_not_ready_with_two_points(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points[:2],
    )

    assert not drawing.can_finish_polygon


def test_valid_polygon_ready(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    assert drawing.can_finish_polygon


def test_finish_polygon(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    polygon = drawing.finish_polygon()

    assert isinstance(
        polygon,
        RoadAnnotationPolygon,
    )

    assert polygon.points == polygon_points

    assert polygon.area == pytest.approx(0.4)

    assert not drawing.is_active
    assert not drawing.has_geometry


def test_invalid_polygon_preserves_draft(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points[:2],
    )

    original = drawing.points

    with pytest.raises(ValueError):
        drawing.finish_polygon()

    assert drawing.points == original
    assert drawing.is_active


def test_self_intersecting_polygon(drawing):
    drawing.start_polygon()

    points = (
        RoadAnnotationPoint(0.1, 0.1),
        RoadAnnotationPoint(0.9, 0.9),
        RoadAnnotationPoint(0.1, 0.9),
        RoadAnnotationPoint(0.9, 0.1),
    )

    add_points(drawing, points)

    assert not drawing.can_finish_polygon

    with pytest.raises(ValueError):
        drawing.finish_polygon()

    assert drawing.points == points


def test_collinear_polygon(drawing):
    drawing.start_polygon()

    points = (
        RoadAnnotationPoint(0.1, 0.5),
        RoadAnnotationPoint(0.5, 0.5),
        RoadAnnotationPoint(0.9, 0.5),
    )

    add_points(drawing, points)

    assert not drawing.can_finish_polygon


def test_finish_polygon_wrong_mode(
    drawing,
):
    drawing.start_polyline()

    with pytest.raises(ValueError):
        drawing.finish_polygon()


# Polyline drawing


def test_single_point_segment_not_ready(
    drawing,
    line_points,
):
    drawing.start_polyline()

    drawing.add_point(line_points[0])

    assert not drawing.can_finish_segment
    assert not drawing.can_finish_marking


def test_valid_segment_ready(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)

    assert drawing.can_finish_segment
    assert drawing.can_finish_marking


def test_finish_segment(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)

    segment = drawing.finish_segment()

    assert isinstance(
        segment,
        RoadAnnotationPolyline,
    )

    assert segment.points == line_points

    assert drawing.segment_count == 1
    assert drawing.point_count == 0

    assert drawing.is_active
    assert drawing.has_geometry

    assert drawing.can_finish_marking
    assert not drawing.can_finish_segment


def test_finish_segment_wrong_mode(
    drawing,
):
    drawing.start_polygon()

    with pytest.raises(ValueError):
        drawing.finish_segment()


def test_invalid_segment_preserves_draft(
    drawing,
    line_points,
):
    drawing.start_polyline()

    drawing.add_point(line_points[0])

    original = drawing.points

    with pytest.raises(ValueError):
        drawing.finish_segment()

    assert drawing.points == original
    assert drawing.segment_count == 0


def test_multiple_disconnected_segments(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(
        drawing,
        second_line_points,
    )

    drawing.finish_segment()

    assert drawing.segment_count == 2

    assert drawing.segments[0].points == line_points

    assert drawing.segments[1].points == second_line_points


def test_duplicate_segment_rejected(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(drawing, line_points)

    assert not drawing.can_finish_segment

    with pytest.raises(
        ValueError,
        match="Duplicate marking segment",
    ):
        drawing.finish_segment()

    assert drawing.segment_count == 1
    assert drawing.points == line_points


def test_clear_points_preserves_segments(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(
        drawing,
        second_line_points,
    )

    drawing.clear_current_points()

    assert drawing.point_count == 0
    assert drawing.segment_count == 1


# Reopening and deleting segments


def test_reopen_last_segment(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    segment = drawing.reopen_last_segment()

    assert segment.points == line_points
    assert drawing.points == line_points

    assert drawing.segment_count == 0
    assert drawing.point_count == 2


def test_reopen_preserves_previous_segments(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(
        drawing,
        second_line_points,
    )

    drawing.finish_segment()
    drawing.reopen_last_segment()

    assert drawing.segment_count == 1

    assert drawing.segments[0].points == line_points

    assert drawing.points == second_line_points


def test_reopen_with_active_points_rejected(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    drawing.add_point(second_line_points[0])

    with pytest.raises(ValueError):
        drawing.reopen_last_segment()

    assert drawing.segment_count == 1
    assert drawing.point_count == 1


def test_reopen_without_segments(drawing):
    drawing.start_polyline()

    with pytest.raises(ValueError):
        drawing.reopen_last_segment()


def test_remove_last_segment(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    removed = drawing.remove_last_segment()

    assert removed.points == line_points

    assert drawing.segment_count == 0
    assert not drawing.has_geometry
    assert drawing.is_active


def test_remove_segment_with_active_points(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    drawing.add_point(second_line_points[0])

    with pytest.raises(ValueError):
        drawing.remove_last_segment()

    assert drawing.segment_count == 1
    assert drawing.point_count == 1


def test_remove_missing_segment(drawing):
    drawing.start_polyline()

    with pytest.raises(ValueError):
        drawing.remove_last_segment()


# Completing markings


def test_finish_single_segment_marking(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)

    segments = drawing.finish_marking()

    assert len(segments) == 1

    assert segments[0].points == line_points

    assert not drawing.is_active
    assert not drawing.has_geometry


def test_finish_completed_segments(
    drawing,
    line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    segments = drawing.finish_marking()

    assert len(segments) == 1

    assert segments[0].points == line_points


def test_finish_marking_with_active_segment(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(
        drawing,
        second_line_points,
    )

    segments = drawing.finish_marking()

    assert len(segments) == 2

    assert segments[0].points == line_points

    assert segments[1].points == second_line_points

    assert not drawing.is_active


def test_empty_marking_rejected(drawing):
    drawing.start_polyline()

    with pytest.raises(
        ValueError,
        match="at least one segment",
    ):
        drawing.finish_marking()

    assert drawing.is_active


def test_incomplete_final_segment_rejected(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    drawing.add_point(second_line_points[0])

    assert not drawing.can_finish_marking

    with pytest.raises(ValueError):
        drawing.finish_marking()

    assert drawing.segment_count == 1
    assert drawing.point_count == 1
    assert drawing.is_active


def test_finish_marking_wrong_mode(
    drawing,
):
    drawing.start_polygon()

    with pytest.raises(ValueError):
        drawing.finish_marking()


# Cancellation and reuse


def test_cancel_polygon(
    drawing,
    polygon_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    drawing.cancel()

    assert drawing.mode is None
    assert drawing.points == ()
    assert not drawing.has_geometry


def test_cancel_marking(
    drawing,
    line_points,
    second_line_points,
):
    drawing.start_polyline()

    add_points(drawing, line_points)
    drawing.finish_segment()

    add_points(
        drawing,
        second_line_points,
    )

    drawing.cancel()

    assert drawing.mode is None
    assert drawing.points == ()
    assert drawing.segments == ()


def test_cancel_inactive_drawing(drawing):
    drawing.cancel()

    assert not drawing.is_active


def test_reuse_after_cancel(
    drawing,
    polygon_points,
    line_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    drawing.cancel()

    drawing.start_polyline()

    add_points(drawing, line_points)

    segments = drawing.finish_marking()

    assert len(segments) == 1


def test_reuse_after_polygon_completion(
    drawing,
    polygon_points,
    line_points,
):
    drawing.start_polygon()

    add_points(
        drawing,
        polygon_points,
    )

    drawing.finish_polygon()

    drawing.start_polyline()

    add_points(drawing, line_points)

    assert drawing.can_finish_marking


def test_draft_survives_viewport_resize(
    drawing,
    viewport,
):
    drawing.start_polygon()

    drawing.add_canvas_point(
        CanvasPoint(200, 200),
        viewport,
    )

    original = drawing.points

    resized = viewport.resized(
        1200,
        900,
    )

    canvas_point = resized.normalized_to_canvas(original[0])

    restored = resized.canvas_to_normalized(canvas_point)

    assert restored.x == pytest.approx(original[0].x)

    assert restored.y == pytest.approx(original[0].y)

    assert drawing.points == original
