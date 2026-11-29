from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True, slots=True)
class TextBounds:
    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        coordinates = (
            self.left,
            self.top,
            self.right,
            self.bottom,
        )

        if not all(isfinite(value) for value in coordinates):
            raise ValueError("Text bounds must be finite")

        if self.right <= self.left:
            raise ValueError("Text bounds must have positive width")

        if self.bottom <= self.top:
            raise ValueError("Text bounds must have positive height")

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2

    @classmethod
    def from_location(
        cls,
        location: dict[str, Any] | None,
    ) -> "TextBounds | None":
        if not location:
            return None

        points = location.get("bounding_box")

        if points is None:
            return None

        try:
            if len(points) != 4:
                return None

            if any(len(point) != 2 for point in points):
                return None

            x = [float(point[0]) for point in points]
            y = [float(point[1]) for point in points]

            if not all(isfinite(value) for value in x + y):
                return None

            return cls(
                left=min(x),
                top=min(y),
                right=max(x),
                bottom=max(y),
            )

        except (TypeError, ValueError, IndexError, OverflowError):
            return None

    def vertical_overlap(self, other: "TextBounds") -> float:
        overlap = max(
            0.0,
            min(self.bottom, other.bottom) - max(self.top, other.top),
        )

        return overlap / min(self.height, other.height)

    def horizontal_gap(self, other: "TextBounds") -> float:
        return max(
            0.0,
            other.left - self.right,
            self.left - other.right,
        )

    def height_ratio(self, other: "TextBounds") -> float:
        return min(self.height, other.height) / max(
            self.height,
            other.height,
        )

    def union(self, other: "TextBounds") -> "TextBounds":
        return TextBounds(
            left=min(self.left, other.left),
            top=min(self.top, other.top),
            right=max(self.right, other.right),
            bottom=max(self.bottom, other.bottom),
        )
