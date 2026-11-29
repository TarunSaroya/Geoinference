from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class KnowledgeSource:
    name: str
    url: str
    version: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Source name is required")

        if not self.url.strip():
            raise ValueError("Source URL is required")


@dataclass(frozen=True, slots=True)
class GeographicAttribute:
    name: str
    value: Any
    source: KnowledgeSource
    geographic_scope: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Attribute name is required")

        if not self.geographic_scope.strip():
            raise ValueError("Geographic scope is required")


@dataclass(frozen=True, slots=True)
class GeographicLocation:
    latitude: float
    longitude: float
    country_code: str | None = None
    country_name: str | None = None
    region_name: str | None = None
    source: KnowledgeSource | None = None

    def __post_init__(self) -> None:
        if not -90 <= self.latitude <= 90:
            raise ValueError("Invalid latitude")

        if not -180 <= self.longitude <= 180:
            raise ValueError("Invalid longitude")

    @property
    def is_resolved(self) -> bool:
        return self.country_code is not None


@dataclass(frozen=True, slots=True)
class GeographicProfile:
    location: GeographicLocation
    attributes: tuple[GeographicAttribute, ...] = field(default_factory=tuple)

    def get_attribute(
        self,
        name: str,
    ) -> GeographicAttribute | None:
        return next(
            (attribute for attribute in self.attributes if attribute.name == name),
            None,
        )
