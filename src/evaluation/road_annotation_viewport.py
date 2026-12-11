from dataclasses import dataclass
from math import isfinite
from typing import Literal

from src.evaluation.road_annotation import (
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
)

DrawingMode = Literal[
    "polygon",
    "polyline",
]

DRAWING_MODES = (
    "polygon",
    "polyline",
)


def _validate_dimension(
    value: int,
    name: str,
) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_coordinate(
    value: float,
    name: str,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True, slots=True)
class CanvasPoint:
    """A point in canvas coordinates."""

    x: float
    y: float

    def __post_init__(self) -> None:
        _validate_coordinate(self.x, "x")
        _validate_coordinate(self.y, "y")

    def as_tuple(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class ImageViewport:
    """Aspect-ratio-preserving image placement."""

    image_width: int
    image_height: int
    canvas_width: int
    canvas_height: int

    def __post_init__(self) -> None:
        _validate_dimension(
            self.image_width,
            "Image width",
        )

        _validate_dimension(
            self.image_height,
            "Image height",
        )

        _validate_dimension(
            self.canvas_width,
            "Canvas width",
        )

        _validate_dimension(
            self.canvas_height,
            "Canvas height",
        )

    @property
    def scale(self) -> float:
        return min(
            self.canvas_width / self.image_width,
            self.canvas_height / self.image_height,
        )

    @property
    def display_width(self) -> int:
        return max(
            1,
            min(
                self.canvas_width,
                round(self.image_width * self.scale),
            ),
        )

    @property
    def display_height(self) -> int:
        return max(
            1,
            min(
                self.canvas_height,
                round(self.image_height * self.scale),
            ),
        )

    @property
    def offset_x(self) -> int:
        return (self.canvas_width - self.display_width) // 2

    @property
    def offset_y(self) -> int:
        return (self.canvas_height - self.display_height) // 2

    @property
    def left(self) -> int:
        return self.offset_x

    @property
    def top(self) -> int:
        return self.offset_y

    @property
    def right(self) -> int:
        return self.offset_x + self.display_width

    @property
    def bottom(self) -> int:
        return self.offset_y + self.display_height

    @property
    def display_size(self) -> tuple[int, int]:
        return (
            self.display_width,
            self.display_height,
        )

    @property
    def bounds(
        self,
    ) -> tuple[int, int, int, int]:
        return (
            self.left,
            self.top,
            self.right,
            self.bottom,
        )

    def contains(
        self,
        point: CanvasPoint,
    ) -> bool:
        return self.left <= point.x <= self.right and self.top <= point.y <= self.bottom

    def canvas_to_normalized(
        self,
        point: CanvasPoint,
    ) -> RoadAnnotationPoint:
        if not self.contains(point):
            raise ValueError("Canvas point is outside displayed image")

        x = (point.x - self.offset_x) / self.display_width

        y = (point.y - self.offset_y) / self.display_height

        return RoadAnnotationPoint(
            x=min(1.0, max(0.0, x)),
            y=min(1.0, max(0.0, y)),
        )

    def normalized_to_canvas(
        self,
        point: RoadAnnotationPoint,
    ) -> CanvasPoint:
        return CanvasPoint(
            x=(self.offset_x + point.x * self.display_width),
            y=(self.offset_y + point.y * self.display_height),
        )

    def normalized_to_image(
        self,
        point: RoadAnnotationPoint,
    ) -> CanvasPoint:
        """Return continuous original-image coordinates."""

        return CanvasPoint(
            x=point.x * self.image_width,
            y=point.y * self.image_height,
        )

    def image_to_normalized(
        self,
        point: CanvasPoint,
    ) -> RoadAnnotationPoint:
        if not (0 <= point.x <= self.image_width and 0 <= point.y <= self.image_height):
            raise ValueError("Point is outside original image")

        return RoadAnnotationPoint(
            x=point.x / self.image_width,
            y=point.y / self.image_height,
        )

    def resized(
        self,
        canvas_width: int,
        canvas_height: int,
    ) -> "ImageViewport":
        return ImageViewport(
            image_width=self.image_width,
            image_height=self.image_height,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )


class RoadDrawingState:
    """Manage unfinished annotation geometry."""

    def __init__(self) -> None:
        self._mode: DrawingMode | None = None

        self._points: list[RoadAnnotationPoint] = []

        self._segments: list[RoadAnnotationPolyline] = []

    @property
    def mode(self) -> DrawingMode | None:
        return self._mode

    @property
    def is_active(self) -> bool:
        return self._mode is not None

    @property
    def points(
        self,
    ) -> tuple[RoadAnnotationPoint, ...]:
        return tuple(self._points)

    @property
    def segments(
        self,
    ) -> tuple[RoadAnnotationPolyline, ...]:
        return tuple(self._segments)

    @property
    def point_count(self) -> int:
        return len(self._points)

    @property
    def segment_count(self) -> int:
        return len(self._segments)

    @property
    def has_geometry(self) -> bool:
        return bool(self._points or self._segments)

    @property
    def can_remove_point(self) -> bool:
        return bool(self._points)

    @property
    def can_finish_polygon(self) -> bool:
        if self._mode != "polygon" or self.point_count < 3:
            return False

        try:
            RoadAnnotationPolygon(
                points=self.points,
            )
        except ValueError:
            return False

        return True

    @property
    def can_finish_segment(self) -> bool:
        if self._mode != "polyline" or self.point_count < 2:
            return False

        try:
            segment = RoadAnnotationPolyline(
                points=self.points,
            )
        except ValueError:
            return False

        return segment not in self._segments

    @property
    def can_finish_marking(self) -> bool:
        if self._mode != "polyline":
            return False

        if self._points:
            return self.can_finish_segment

        return bool(self._segments)

    def start(
        self,
        mode: DrawingMode,
    ) -> None:
        if mode not in DRAWING_MODES:
            raise ValueError(f"Unsupported drawing mode: {mode}")

        if self.is_active:
            raise ValueError("Finish or cancel the active drawing first")

        self._mode = mode

    def start_polygon(self) -> None:
        self.start("polygon")

    def start_polyline(self) -> None:
        self.start("polyline")

    def _require_active(self) -> None:
        if not self.is_active:
            raise ValueError("No active drawing")

    def _require_mode(
        self,
        mode: DrawingMode,
    ) -> None:
        if self._mode != mode:
            raise ValueError(f"Drawing mode must be {mode}")

    def add_point(
        self,
        point: RoadAnnotationPoint,
    ) -> RoadAnnotationPoint:
        self._require_active()

        if not isinstance(
            point,
            RoadAnnotationPoint,
        ):
            raise ValueError("Expected RoadAnnotationPoint")

        if self._points and self._points[-1] == point:
            raise ValueError("Consecutive duplicate drawing point")

        if self._mode == "polygon" and point in self._points:
            raise ValueError("Polygon contains a duplicate point")

        self._points.append(point)

        return point

    def add_canvas_point(
        self,
        point: CanvasPoint,
        viewport: ImageViewport,
    ) -> RoadAnnotationPoint:
        self._require_active()

        normalized = viewport.canvas_to_normalized(point)

        return self.add_point(normalized)

    def remove_last_point(
        self,
    ) -> RoadAnnotationPoint:
        self._require_active()

        if not self._points:
            raise ValueError("No drawing points to remove")

        return self._points.pop()

    def clear_current_points(self) -> None:
        self._require_active()

        self._points.clear()

    def finish_polygon(
        self,
    ) -> RoadAnnotationPolygon:
        self._require_mode("polygon")

        polygon = RoadAnnotationPolygon(
            points=self.points,
        )

        self.cancel()

        return polygon

    def _build_current_segment(
        self,
    ) -> RoadAnnotationPolyline:
        self._require_mode("polyline")

        segment = RoadAnnotationPolyline(
            points=self.points,
        )

        if segment in self._segments:
            raise ValueError("Duplicate marking segment")

        return segment

    def finish_segment(
        self,
    ) -> RoadAnnotationPolyline:
        """Complete one segment and keep drawing active."""

        segment = self._build_current_segment()

        self._segments.append(segment)
        self._points.clear()

        return segment

    def reopen_last_segment(
        self,
    ) -> RoadAnnotationPolyline:
        self._require_mode("polyline")

        if self._points:
            raise ValueError("Finish or clear current points first")

        if not self._segments:
            raise ValueError("No completed segments to reopen")

        segment = self._segments.pop()

        self._points.extend(segment.points)

        return segment

    def remove_last_segment(
        self,
    ) -> RoadAnnotationPolyline:
        self._require_mode("polyline")

        if self._points:
            raise ValueError("Finish or clear current points first")

        if not self._segments:
            raise ValueError("No completed segments to remove")

        return self._segments.pop()

    def finish_marking(
        self,
    ) -> tuple[RoadAnnotationPolyline, ...]:
        """Complete all segments as one logical marking."""

        self._require_mode("polyline")

        segments = self.segments

        if self._points:
            segment = self._build_current_segment()

            segments = (
                *segments,
                segment,
            )

        if not segments:
            raise ValueError("Marking requires at least one segment")

        self.cancel()

        return segments

    def cancel(self) -> None:
        self._mode = None
        self._points.clear()
        self._segments.clear()
