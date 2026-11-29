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

        self._min_vertical_overlap = min_vertical_overlap
        self._min_height_ratio = min_height_ratio
        self._max_normalized_gap = max_normalized_gap
        self._max_center_offset = max_center_offset
        self._max_fragments = max_fragments

    def _compatible(
        self,
        first: TextBounds,
        second: TextBounds,
    ) -> bool:
        if second.left < first.left:
            return False

        reference_height = (first.height + second.height) / 2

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

        return tuple(
            sorted(
                groups,
                key=lambda group: min(group.evidence_indices),
            )
        )
