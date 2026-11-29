import re
from difflib import SequenceMatcher

from src.core.evidence import Evidence


class TextAnalyzer:
    """
    Classifies OCR detections into UI, noise, or geographic candidates.
    """

    UI_TERMS = {
        "geoguessr",
        "round",
        "score",
        "world",
        "total",
        "google",
    }

    UI_PATTERNS = (
        r"^round\s*\d+$",
        r"^\d+/\d+$",
        r"^\d[\d,.]*$",
        r"^map\s+data\b",
        r"^terms?\b.*\buse$",
        r"^termi\b.*\buse$",
        r"^place\s+your\s+pin\b",
        r"^[0o]l\s+use$",
        r"^[©(c)\s\d]*\d{4,5}\s+google\b",
        r"^google\s+\d{4,5}$",
    )

    def analyze(self, evidence: Evidence) -> Evidence:
        if evidence.source != "ocr":
            return evidence

        text = str(evidence.value).strip()
        normalized = re.sub(r"\s+", " ", text.casefold())

        if not normalized:
            return self._classify(
                evidence,
                "noise",
                "none",
                "OCR returned empty text.",
            )

        if self.looks_like_ui(normalized):
            return self._classify(
                evidence,
                "ui_text",
                "none",
                "Text matches known interface or copyright text.",
            )

        if evidence.confidence < 0.10:
            return self._classify(
                evidence,
                "low_confidence",
                "low",
                "OCR confidence is too low for reliable geographic use.",
            )

        if self._looks_like_noise(normalized, evidence.confidence):
            return self._classify(
                evidence,
                "noise",
                "none",
                "OCR output appears too noisy for geographic use.",
            )

        return self._classify(
            evidence,
            "possible_location_text",
            "potential",
            "Text may contain geographic or linguistic information.",
        )

    @classmethod
    def looks_like_ui(cls, text: str) -> bool:
        text = re.sub(r"\s+", " ", text.casefold()).strip()

        if text in cls.UI_TERMS:
            return True

        if any(re.match(pattern, text) for pattern in cls.UI_PATTERNS):
            return True

        if len(text) <= 8:
            for term in cls.UI_TERMS:
                similarity = SequenceMatcher(
                    None,
                    text,
                    term,
                ).ratio()

                if similarity >= 0.80:
                    return True

        return False

    @staticmethod
    def _looks_like_noise(text: str, confidence: float) -> bool:
        letters = [character for character in text if character.isalpha()]

        digits = [character for character in text if character.isdigit()]

        if not letters:
            return True

        if len(letters) <= 3 and confidence < 0.65:
            return True

        if letters and digits and confidence < 0.40:
            return True

        punctuation_count = sum(
            not character.isalnum() and not character.isspace() for character in text
        )

        if punctuation_count >= 2 and confidence < 0.50:
            return True

        return False

    @staticmethod
    def _classify(
        evidence: Evidence,
        classification: str,
        strength: str,
        reason: str,
    ) -> Evidence:
        evidence.geographic_relevance = strength
        evidence.metadata["classification"] = classification
        evidence.metadata["reason"] = reason

        return evidence
