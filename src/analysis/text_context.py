import re
from math import isfinite

from src.analysis.text_geometry import TextBounds
from src.core.evidence import Evidence
from src.knowledge.geographic_text_evidence import GeographicTextMatch
from src.knowledge.text_normalizer import normalize_place_name


class TextContextAnalyzer:
    """
    Conservative contextual analysis of OCR text.

    Contextual exclusions are based on combinations of textual
    and spatial signals rather than individual geographic words.

    Suppressed geographic interpretations do not remove the
    original OCR evidence from the application.
    """

    CAMERA_BRANDS = frozenset(
        {
            "ddpai",
            "blackvue",
            "viofo",
            "thinkware",
            "nextbase",
            "70mai",
        }
    )

    CAMERA_DIRECTIONS = frozenset(
        {
            "front",
            "rear",
        }
    )

    CAMERA_RESOLUTIONS = frozenset(
        {
            "uhd",
            "fhd",
            "hdr",
            "4k",
            "2k",
            "1080p",
            "1440p",
            "2160p",
        }
    )

    MODEL_QUALIFIERS = frozenset(
        {
            "pro",
            "plus",
            "max",
        }
    )

    GENERIC_PHRASE_PATTERNS = (
        r"(?:since|est|established)\s+\d{4}",
        r"(?:shared|school|loading|pedestrian)\s+zone",
        r"no\s+(?:parking|entry|stopping)",
        r"private\s+property",
        r"keep\s+(?:left|right|clear)",
        r"opening\s+hours",
        r"terms\s+and\s+conditions",
    )

    GEOGRAPHIC_PREFIXES = (
        "welcome to",
        "city of",
        "town of",
        "village of",
        "district of",
        "province of",
        "direction to",
        "towards",
        "toward",
    )

    COMMERCIAL_SUFFIXES = (
        "fashion store",
        "clothing store",
        "jewelry store",
        "jewellery store",
        "gift shop",
        "coffee shop",
        "furniture store",
        "beauty salon",
        "travel agency",
        "car rental",
        "real estate agency",
        "insurance agency",
    )

    SPEED_OVERLAY_PATTERN = re.compile(
        r"\d{1,3}(?:[.,]\d{1,2})?\s*"
        r"(?:km\s*/?\s*h|kmph|kph|mph|km\s*l\s*h)",
        flags=re.IGNORECASE,
    )

    @staticmethod
    def edge_band(evidence: Evidence) -> str | None:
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

            if y <= 0.15:
                return "top"

            if y >= 0.85:
                return "bottom"

        except (KeyError, TypeError, ValueError, OverflowError):
            return None

        return None

    @staticmethod
    def _looks_like_model_identifier(token: str) -> bool:
        if not re.fullmatch(r"[a-z0-9]{2,}", token):
            return False

        return any(character.isalpha() for character in token) and any(
            character.isdigit() for character in token
        )

    def exclusion_reason(
        self,
        text: str,
        edge_band: str | None = None,
    ) -> str | None:
        normalized = normalize_place_name(text)

        if not normalized:
            return None

        if edge_band in {"top", "bottom"}:
            if self.SPEED_OVERLAY_PATTERN.fullmatch(text.strip()):
                return "Probable camera speed overlay."

            camera_reason = self._camera_overlay_reason(normalized)

            if camera_reason is not None:
                return camera_reason

        if any(
            re.fullmatch(pattern, normalized)
            for pattern in self.GENERIC_PHRASE_PATTERNS
        ):
            return "Text matches a generic non-location phrase."

        return None

    def _camera_overlay_reason(
        self,
        normalized: str,
    ) -> str | None:
        tokens = set(normalized.split())

        if re.fullmatch(
            r"(?:mic|microphone)\s+(?:on|off)"
            r"(?:\s+\S{1,4}){0,2}",
            normalized,
        ):
            return "Probable camera microphone-status overlay."

        has_brand = bool(tokens & self.CAMERA_BRANDS)
        has_direction = bool(tokens & self.CAMERA_DIRECTIONS)
        has_resolution = bool(tokens & self.CAMERA_RESOLUTIONS)
        has_qualifier = bool(tokens & self.MODEL_QUALIFIERS)

        has_model = any(
            self._looks_like_model_identifier(token)
            for token in tokens - self.CAMERA_RESOLUTIONS
        )

        if has_brand and (has_model or has_direction or has_resolution):
            return "Probable camera brand and device overlay."

        if has_model and has_direction and has_qualifier:
            return "Probable camera model and direction overlay."

        if has_model and has_resolution:
            return "Probable camera model and resolution overlay."

        return None

    def _has_geographic_prefix(
        self,
        text: str,
        phrase: str,
    ) -> bool:
        text_tokens = normalize_place_name(text).split()
        phrase_tokens = phrase.split()

        for prefix in self.GEOGRAPHIC_PREFIXES:
            pattern = prefix.split() + phrase_tokens
            length = len(pattern)

            for start in range(len(text_tokens) - length + 1):
                if text_tokens[start : start + length] == pattern:
                    return True

        return False

    def _has_commercial_context(
        self,
        context: str,
        phrase: str,
    ) -> bool:
        if not phrase or context == phrase:
            return False

        return any(
            context == f"{phrase} {suffix}" for suffix in self.COMMERCIAL_SUFFIXES
        )

    def alias_suppression_reason(
        self,
        context_text: str,
        match: GeographicTextMatch,
    ) -> str | None:
        """
        Suppress unsupported locality interpretations.

        Preserve explicit geographic references, geographic-name
        interpretations and truncated searches.

        Commercial-context suppression is intentionally limited
        to complete phrases with specific commercial suffixes.
        """

        phrase = normalize_place_name(match.matched_text)
        context = normalize_place_name(context_text)

        if not phrase or not context:
            return None

        if not match.places:
            return None

        if match.geographic_names:
            return None

        if match.truncated:
            return None

        if self._has_geographic_prefix(context, phrase):
            return None

        if self._has_commercial_context(context, phrase):
            return (
                "Locality name occurs within a probable "
                "commercial name without explicit geographic context."
            )

        if len(phrase.split()) != 1:
            return None

        if context == phrase:
            return None

        has_primary_name = any(
            phrase
            in {
                normalize_place_name(place.name),
                normalize_place_name(place.ascii_name),
            }
            for place in match.places
        )

        if has_primary_name:
            return None

        return (
            "Embedded single-word locality match has only "
            "alternate-name interpretations and no explicit "
            "geographic context."
        )
