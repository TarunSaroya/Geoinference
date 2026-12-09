from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from src.analysis.text_geometry import TextBounds
from src.core.evidence import Evidence


@dataclass(frozen=True, slots=True)
class TextFragment:
    evidence_index: int
    text: str
    confidence: float
    bounds: TextBounds | None


@dataclass(frozen=True, slots=True)
class TextGroup:
    fragments: tuple[TextFragment, ...]

    @property
    def text(self) -> str:
        return " ".join(fragment.text.strip() for fragment in self.fragments)

    @property
    def evidence_indices(self) -> tuple[int, ...]:
        return tuple(fragment.evidence_index for fragment in self.fragments)

    @property
    def confidence(self) -> float:
        return min(fragment.confidence for fragment in self.fragments)

    @property
    def is_reconstructed(self) -> bool:
        return len(self.fragments) > 1

    @property
    def bounds(self) -> TextBounds | None:
        bounds = None

        for fragment in self.fragments:
            if fragment.bounds is None:
                continue

            if bounds is None:
                bounds = fragment.bounds
            else:
                bounds = bounds.union(fragment.bounds)

        return bounds


class TextGrouper:
    def __init__(
        self,
        min_vertical_overlap: float = 0.60,
        min_height_ratio: float = 0.50,
        max_normalized_gap: float = 0.80,
        max_center_offset: float = 0.35,
        max_fragments: int = 5,
        enable_vertical_grouping: bool = True,
        min_horizontal_overlap: float = 0.75,
        max_vertical_gap: float = 0.45,
        max_vertical_center_offset: float = 0.25,
    ) -> None:
        if not 0 < min_vertical_overlap <= 1:
            raise ValueError("Invalid vertical overlap threshold")

        if not 0 < min_height_ratio <= 1:
            raise ValueError("Invalid height ratio threshold")

        if not isfinite(max_normalized_gap) or max_normalized_gap < 0:
            raise ValueError("Invalid normalized gap threshold")

        if not isfinite(max_center_offset) or max_center_offset < 0:
            raise ValueError("Invalid center offset threshold")

        if max_fragments < 1:
            raise ValueError("max_fragments must be positive")

        if not 0 < min_horizontal_overlap <= 1:
            raise ValueError("Invalid horizontal overlap threshold")

        if not isfinite(max_vertical_gap) or max_vertical_gap < 0:
            raise ValueError("Invalid vertical gap threshold")

        if not isfinite(max_vertical_center_offset) or max_vertical_center_offset < 0:
            raise ValueError("Invalid vertical center offset")

        self._min_vertical_overlap = min_vertical_overlap

        self._min_height_ratio = min_height_ratio

        self._max_normalized_gap = max_normalized_gap

        self._max_center_offset = max_center_offset
        self._max_fragments = max_fragments

        self._enable_vertical_grouping = enable_vertical_grouping

        self._min_horizontal_overlap = min_horizontal_overlap

        self._max_vertical_gap = max_vertical_gap

        self._max_vertical_center_offset = max_vertical_center_offset

    def _compatible(
        self,
        first: TextBounds,
        second: TextBounds,
    ) -> bool:
        if second.left < first.left:
            return False

        reference_height = (first.height + second.height) / 2

        if reference_height <= 0:
            return False

        horizontal_overlap = max(
            0.0,
            first.right - second.left,
        )

        if horizontal_overlap > 0.20 * min(
            first.width,
            second.width,
        ):
            return False

        if first.vertical_overlap(second) < self._min_vertical_overlap:
            return False

        if first.height_ratio(second) < self._min_height_ratio:
            return False

        if first.horizontal_gap(second) / reference_height > self._max_normalized_gap:
            return False

        if (
            abs(first.center_y - second.center_y) / reference_height
            > self._max_center_offset
        ):
            return False

        return True

    def _vertical_compatible(
        self,
        first: TextBounds,
        second: TextBounds,
    ) -> bool:
        if second.center_y <= first.center_y:
            return False

        reference_height = (first.height + second.height) / 2

        reference_width = (first.width + second.width) / 2

        minimum_width = min(
            first.width,
            second.width,
        )

        if reference_height <= 0 or reference_width <= 0 or minimum_width <= 0:
            return False

        overlap = max(
            0.0,
            min(first.right, second.right) - max(first.left, second.left),
        )

        if overlap / minimum_width < self._min_horizontal_overlap:
            return False

        vertical_overlap = max(
            0.0,
            first.bottom - second.top,
        )

        if vertical_overlap > 0.25 * min(
            first.height,
            second.height,
        ):
            return False

        gap = max(
            0.0,
            second.top - first.bottom,
        )

        if gap / reference_height > self._max_vertical_gap:
            return False

        if first.height_ratio(second) < self._min_height_ratio:
            return False

        if (
            abs(first.center_x - second.center_x) / reference_width
            > self._max_vertical_center_offset
        ):
            return False

        return True

    def _group_horizontal(
        self,
        fragments: list[TextFragment],
    ) -> list[TextGroup]:
        positioned = sorted(
            (fragment for fragment in fragments if fragment.bounds is not None),
            key=lambda fragment: (
                fragment.bounds.left,
                fragment.bounds.top,
                fragment.evidence_index,
            ),
        )

        groups: list[TextGroup] = []
        used: set[int] = set()

        for fragment in positioned:
            if fragment.evidence_index in used:
                continue

            members = [fragment]

            used.add(fragment.evidence_index)

            while len(members) < self._max_fragments:
                previous = members[-1]

                if previous.bounds is None:
                    break

                candidates = []

                for candidate in positioned:
                    if candidate.evidence_index in used:
                        continue

                    if candidate.bounds is None:
                        continue

                    if not self._compatible(
                        previous.bounds,
                        candidate.bounds,
                    ):
                        continue

                    if fragment.bounds is None:
                        continue

                    if (
                        fragment.bounds.vertical_overlap(candidate.bounds)
                        < self._min_vertical_overlap
                    ):
                        continue

                    candidates.append(candidate)

                if not candidates:
                    break

                selected = min(
                    candidates,
                    key=lambda candidate: (
                        previous.bounds.horizontal_gap(candidate.bounds),
                        abs(previous.bounds.center_y - candidate.bounds.center_y),
                        candidate.evidence_index,
                    ),
                )

                members.append(selected)

                used.add(selected.evidence_index)

            groups.append(TextGroup(fragments=tuple(members)))

        for fragment in fragments:
            if fragment.evidence_index not in used:
                groups.append(TextGroup(fragments=(fragment,)))

        return groups

    def _group_vertical(
        self,
        groups: list[TextGroup],
    ) -> list[TextGroup]:
        positioned = sorted(
            (group for group in groups if group.bounds is not None),
            key=lambda group: (
                group.bounds.top,
                group.bounds.left,
                min(group.evidence_indices),
            ),
        )

        used: set[int] = set()
        results = []

        for index, first in enumerate(positioned):
            if index in used:
                continue

            used.add(index)

            members = list(first.fragments)
            previous = first

            while len(members) < self._max_fragments:
                previous_bounds = previous.bounds
                first_bounds = first.bounds

                if previous_bounds is None or first_bounds is None:
                    break

                candidates = []

                for candidate_index, candidate in enumerate(positioned):
                    if candidate_index in used:
                        continue

                    candidate_bounds = candidate.bounds

                    if candidate_bounds is None:
                        continue

                    if len(members) + len(candidate.fragments) > self._max_fragments:
                        continue

                    if not self._vertical_compatible(
                        previous_bounds,
                        candidate_bounds,
                    ):
                        continue

                    center_difference = abs(
                        first_bounds.center_x - candidate_bounds.center_x
                    )

                    if (
                        center_difference / first_bounds.width
                        > self._max_vertical_center_offset
                    ):
                        continue

                    gap = max(
                        0.0,
                        candidate_bounds.top - previous_bounds.bottom,
                    )

                    candidates.append(
                        (
                            gap,
                            center_difference,
                            candidate_index,
                            candidate,
                        )
                    )

                if not candidates:
                    break

                _, _, selected_index, selected = min(
                    candidates,
                    key=lambda item: item[:3],
                )

                used.add(selected_index)

                members.extend(selected.fragments)
                previous = selected

            results.append(TextGroup(fragments=tuple(members)))

        results.extend(group for group in groups if group.bounds is None)

        return results

    def group(
        self,
        evidence_items: Iterable[tuple[int, Evidence]],
    ) -> tuple[TextGroup, ...]:
        fragments = []

        for index, evidence in evidence_items:
            text = str(evidence.value).strip()

            if not text:
                continue

            fragments.append(
                TextFragment(
                    evidence_index=index,
                    text=text,
                    confidence=evidence.confidence,
                    bounds=TextBounds.from_location(evidence.location),
                )
            )

        groups = self._group_horizontal(fragments)

        if self._enable_vertical_grouping:
            groups = self._group_vertical(groups)

        return tuple(
            sorted(
                groups,
                key=lambda group: min(group.evidence_indices),
            )
        )
