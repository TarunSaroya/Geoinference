from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

from src.utils.json_values import to_json_value

ConfidenceStatus = Literal[
    "model_reported",
    "heuristic",
    "not_calibrated",
    "unknown",
]

ObservationStatus = Literal[
    "unassessed",
    "unsupported",
    "eligible",
    "rejected",
]


@dataclass(frozen=True, slots=True)
class ObservationProvenance:
    source: str
    extractor_result_index: int
    evidence_indices: tuple[int, ...] = ()
    meta_indices: tuple[int, ...] = ()
    correlation_id: str = ""

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("Observation source is required")

        if self.extractor_result_index < 0:
            raise ValueError("Extractor result index must be nonnegative")

        for name, indices in (
            ("Evidence", self.evidence_indices),
            ("Meta", self.meta_indices),
        ):
            if any(index < 0 for index in indices):
                raise ValueError(f"{name} indices must be nonnegative")

            if len(indices) != len(set(indices)):
                raise ValueError(f"Duplicate {name.lower()} indices")

        if not self.evidence_indices and not self.meta_indices:
            raise ValueError("Observation requires evidence or meta provenance")

        if not self.correlation_id.strip():
            raise ValueError("Correlation identifier is required")


@dataclass(frozen=True, slots=True)
class GeographicObservation:
    observation_id: str
    family: str
    feature_type: str
    value: Any

    provenance: ObservationProvenance

    detection_confidence: float | None
    confidence_status: ConfidenceStatus

    geographic_reliability: float | None = None
    status: ObservationStatus = "unassessed"

    reason: str = "Geographic reliability has not been assessed."

    limitations: tuple[str, ...] = ()

    spatial: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("Observation identifier", self.observation_id),
            ("Feature family", self.family),
            ("Feature type", self.feature_type),
            ("Reason", self.reason),
        ):
            if not value.strip():
                raise ValueError(f"{name} is required")

        if self.confidence_status not in {
            "model_reported",
            "heuristic",
            "not_calibrated",
            "unknown",
        }:
            raise ValueError("Invalid confidence status")

        if self.status not in {
            "unassessed",
            "unsupported",
            "eligible",
            "rejected",
        }:
            raise ValueError("Invalid observation status")

        for name, value in (
            (
                "Detection confidence",
                self.detection_confidence,
            ),
            (
                "Geographic reliability",
                self.geographic_reliability,
            ),
        ):
            if value is not None:
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{name} must be between 0 and 1")

        if self.confidence_status in {
            "not_calibrated",
            "unknown",
        }:
            if self.detection_confidence is not None:
                raise ValueError("Unknown confidence must be represented by None")

        elif self.detection_confidence is None:
            raise ValueError("Reported confidence requires a numeric value")

        if self.status == "eligible":
            if self.geographic_reliability is None or self.geographic_reliability <= 0:
                raise ValueError("Eligible observations require positive reliability")

        if self.status in {
            "unassessed",
            "unsupported",
        }:
            if self.geographic_reliability is not None:
                raise ValueError(
                    "Unassessed or unsupported observations "
                    "must not have geographic reliability"
                )

        normalized_value = to_json_value(self.value)

        normalized_spatial = to_json_value(self.spatial)

        if normalized_spatial is not None and not isinstance(normalized_spatial, dict):
            raise ValueError("Spatial information must be a dictionary or None")

        object.__setattr__(
            self,
            "value",
            normalized_value,
        )

        object.__setattr__(
            self,
            "spatial",
            normalized_spatial,
        )

        if self.detection_confidence is not None:
            object.__setattr__(
                self,
                "detection_confidence",
                float(self.detection_confidence),
            )

        if self.geographic_reliability is not None:
            object.__setattr__(
                self,
                "geographic_reliability",
                float(self.geographic_reliability),
            )

    @property
    def eligible_for_scoring(self) -> bool:
        return self.status == "eligible"

    @property
    def has_detection_confidence(self) -> bool:
        return self.detection_confidence is not None

    @property
    def has_geographic_reliability(self) -> bool:
        return self.geographic_reliability is not None


@dataclass(frozen=True, slots=True)
class GeographicObservationSet:
    observations: tuple[GeographicObservation, ...] = ()

    def __post_init__(self) -> None:
        identifiers = [observation.observation_id for observation in self.observations]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate geographic observation identifiers")

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def eligible_observations(
        self,
    ) -> tuple[GeographicObservation, ...]:
        return tuple(
            observation
            for observation in self.observations
            if observation.eligible_for_scoring
        )

    @property
    def eligible_count(self) -> int:
        return len(self.eligible_observations)

    @property
    def unassessed_count(self) -> int:
        return sum(
            observation.status == "unassessed" for observation in self.observations
        )

    @property
    def unsupported_count(self) -> int:
        return sum(
            observation.status == "unsupported" for observation in self.observations
        )

    @property
    def correlation_group_count(self) -> int:
        return len(
            {observation.provenance.correlation_id for observation in self.observations}
        )

    @property
    def family_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}

        for observation in self.observations:
            family = observation.family

            counts[family] = counts.get(family, 0) + 1

        return counts

    def get_family(
        self,
        family: str,
    ) -> tuple[GeographicObservation, ...]:
        return tuple(
            observation
            for observation in self.observations
            if observation.family == family
        )
