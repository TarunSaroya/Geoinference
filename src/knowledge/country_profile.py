from dataclasses import dataclass, field

from src.knowledge.geographic_profile import (
    GeographicAttribute,
)


@dataclass(frozen=True, slots=True)
class CountryProfile:
    country_code: str
    country_name: str
    attributes: tuple[GeographicAttribute, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if (
            len(self.country_code) != 2
            or not self.country_code.isalpha()
            or self.country_code != self.country_code.upper()
        ):
            raise ValueError("Country code must be a two-letter uppercase code")

        if not self.country_name.strip():
            raise ValueError("Country name is required")

        names = [attribute.name for attribute in self.attributes]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate geographic attributes")

    def get_attribute(
        self,
        name: str,
    ) -> GeographicAttribute | None:
        return next(
            (attribute for attribute in self.attributes if attribute.name == name),
            None,
        )
