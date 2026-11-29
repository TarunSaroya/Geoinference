from dataclasses import dataclass
from math import isfinite

from src.reasoning.compatibility import TextMatchCompatibility


@dataclass(frozen=True, slots=True)
class EvidenceContribution:
    evidence_type: str
    evidence_indices: tuple[int, ...]
    matched_text: str
    compatibility: TextMatchCompatibility
    applied: bool
    score_delta: float
    reason: str

    def __post_init__(self) -> None:
        if not self.evidence_indices:
            raise ValueError("Evidence indices must not be empty")

        if not isfinite(self.score_delta):
            raise ValueError("Score delta must be finite")

        if self.score_delta < 0:
            raise ValueError("Score delta must be nonnegative")

        if not self.applied and self.score_delta != 0:
            raise ValueError("Excluded contributions must have zero score delta")
