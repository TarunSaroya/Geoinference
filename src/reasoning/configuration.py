from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ReasoningConfiguration:
    locality_decay_km: float = 100.0

    locality_weight: float = 4.0
    country_weight: float = 1.5
    administrative_weight: float = 2.0

    primary_name_factor: float = 1.0
    alternate_name_factor: float = 0.35
    single_word_factor: float = 0.50

    ambiguity_exponent: float = 0.50
    truncated_match_factor: float = 0.25

    minimum_reliability: float = 0.05
    score_epsilon: float = 1e-12

    country_single_word_factor: float = 1.0
    administrative_single_word_factor: float = 0.75

    enable_entity_aware_reliability: bool = True

    enable_geographic_text: bool = True
    enable_scripts: bool = True
    enable_identifiers: bool = True

    def __post_init__(self) -> None:
        positive_parameters = {
            "locality_decay_km": self.locality_decay_km,
            "score_epsilon": self.score_epsilon,
        }

        for name, value in positive_parameters.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        nonnegative_parameters = {
            "locality_weight": self.locality_weight,
            "country_weight": self.country_weight,
            "administrative_weight": self.administrative_weight,
            "ambiguity_exponent": self.ambiguity_exponent,
        }

        for name, value in nonnegative_parameters.items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

        bounded_parameters = {
            "primary_name_factor": self.primary_name_factor,
            "alternate_name_factor": self.alternate_name_factor,
            "single_word_factor": self.single_word_factor,
            "truncated_match_factor": self.truncated_match_factor,
            "minimum_reliability": self.minimum_reliability,
            "country_single_word_factor": (self.country_single_word_factor),
            "administrative_single_word_factor": (
                self.administrative_single_word_factor
            ),
        }

        for name, value in bounded_parameters.items():
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

        if self.score_epsilon >= 1:
            raise ValueError("score_epsilon must be less than 1")

        for name in (
            "enable_entity_aware_reliability",
            "enable_geographic_text",
            "enable_scripts",
            "enable_identifiers",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
