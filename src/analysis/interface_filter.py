import re
from collections.abc import Sequence
from math import isfinite

from src.analysis.text_geometry import TextBounds
from src.core.evidence import Evidence


class InterfaceFilter:
    """
    Identifies probable screenshot interface regions.

    Spatial filtering is enabled only when recognizable
    GeoGuessr interface anchors are present.
    """

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text.casefold()).strip()

    @staticmethod
    def _relative_center(
        evidence: Evidence,
    ) -> tuple[float, float] | None:
        bounds = TextBounds.from_location(evidence.location)

        if bounds is None or not evidence.location:
            return None

        try:
            width = float(evidence.location["image_width"])
            height = float(evidence.location["image_height"])

            if not isfinite(width) or not isfinite(height):
                return None

            if width <= 0 or height <= 0:
                return None

            x = bounds.center_x / width
            y = bounds.center_y / height

            if not 0 <= x <= 1 or not 0 <= y <= 1:
                return None

            return x, y

        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def identify(
        self,
        evidence_items: Sequence[Evidence],
    ) -> dict[int, str]:
        detections = []

        for index, evidence in enumerate(evidence_items):
            if evidence.source != "ocr":
                continue

            if evidence.evidence_type != "text":
                continue

            position = self._relative_center(evidence)

            if position is None:
                continue

            detections.append(
                (
                    index,
                    self._normalize(str(evidence.value)),
                    position,
                    evidence.confidence,
                )
            )

        has_logo = any(
            text == "geoguessr" and confidence >= 0.60 and x <= 0.25 and y <= 0.15
            for _, text, (x, y), confidence in detections
        )

        if not has_logo:
            return {}

        has_round_panel = any(
            re.fullmatch(r"round(?:\s*\d+)?", text)
            and x >= 0.60
            and y <= 0.20
            and confidence >= 0.50
            for _, text, (x, y), confidence in detections
        )

        has_map_attribution = any(
            text.startswith("map data")
            and x >= 0.70
            and y >= 0.75
            and confidence >= 0.50
            for _, text, (x, y), confidence in detections
        )

        has_pin_prompt = any(
            text.startswith("place your pin")
            and x >= 0.70
            and y >= 0.80
            and confidence >= 0.10
            for _, text, (x, y), confidence in detections
        )

        excluded = {}

        for index, _, (x, y), _ in detections:
            if has_round_panel and y <= 0.10:
                excluded[index] = "Probable GeoGuessr header region"

            elif has_round_panel and x >= 0.65 and y <= 0.20:
                excluded[index] = "Probable GeoGuessr score panel"

            elif has_map_attribution and has_pin_prompt and x >= 0.78 and y >= 0.75:
                excluded[index] = "Probable GeoGuessr minimap region"

        return excluded
