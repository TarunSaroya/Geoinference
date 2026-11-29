from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class CompatibilityResult:
    candidate_rank: int
    evidence_indices: tuple[int, ...]
    matched_text: str

    entity_type: str
    entity_id: str
    entity_name: str
    entity_country_code: str

    compatibility: float
    reliability: float
    weight: float

    reason: str

    distance_km: float | None = None
    country_matches: bool | None = None
    administrative_matches: bool | None = None

    def __post_init__(self) -> None:
        if self.candidate_rank < 1:
            raise ValueError("Candidate rank must be positive")

        if not self.evidence_indices:
            raise ValueError("Evidence indices must not be empty")

        if any(index < 0 for index in self.evidence_indices):
            raise ValueError("Evidence indices must be nonnegative")

        if not self.entity_id:
            raise ValueError("Entity identifier must not be empty")

        for name, value in (
            ("compatibility", self.compatibility),
            ("reliability", self.reliability),
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError("Weight must be finite and nonnegative")

        if self.distance_km is not None:
            if not isfinite(self.distance_km) or self.distance_km < 0:
                raise ValueError("Distance must be finite and nonnegative")

    @property
    def weighted_support(self) -> float:
        return self.compatibility * self.reliability * self.weight


@dataclass(frozen=True, slots=True)
class TextMatchCompatibility:
    candidate_rank: int
    evidence_indices: tuple[int, ...]
    matched_text: str
    alternatives: tuple[CompatibilityResult, ...]
    truncated: bool = False

    @property
    def best_alternative(
        self,
    ) -> CompatibilityResult | None:
        if not self.alternatives:
            return None

        return max(
            self.alternatives,
            key=lambda item: item.weighted_support,
        )

    @property
    def weighted_support(self) -> float:
        best = self.best_alternative

        if best is None:
            return 0.0

        return best.weighted_support
