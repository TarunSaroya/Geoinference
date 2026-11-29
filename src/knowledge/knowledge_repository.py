import json
from pathlib import Path

from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    GeographicLocation,
    GeographicProfile,
    KnowledgeSource,
)


class KnowledgeRepository:
    def __init__(self) -> None:
        self._countries: dict[
            str,
            CountryProfile,
        ] = {}

    def add_country(
        self,
        profile: CountryProfile,
    ) -> None:
        if profile.country_code in self._countries:
            raise ValueError(f"Duplicate country: {profile.country_code}")

        self._countries[profile.country_code] = profile

    def get_country(
        self,
        country_code: str,
    ) -> CountryProfile | None:
        return self._countries.get(country_code.strip().upper())

    @property
    def countries(self) -> tuple[CountryProfile, ...]:
        return tuple(self._countries.values())

    @property
    def country_count(self) -> int:
        return len(self._countries)

    def get_profile(
        self,
        location: GeographicLocation,
    ) -> GeographicProfile:
        if location.country_code is None:
            return GeographicProfile(location=location)

        country = self.get_country(location.country_code)

        if country is None:
            return GeographicProfile(location=location)

        return GeographicProfile(
            location=location,
            attributes=country.attributes,
        )

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
    ) -> "KnowledgeRepository":
        directory = Path(directory)

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        repository = cls()

        for path in sorted(directory.glob("*.json")):
            with path.open(encoding="utf-8") as file:
                payload = json.load(file)

            attributes = []

            for item in payload.get(
                "attributes",
                [],
            ):
                source_data = item["source"]

                source = KnowledgeSource(
                    name=source_data["name"],
                    url=source_data["url"],
                    version=source_data.get("version"),
                )

                attributes.append(
                    GeographicAttribute(
                        name=item["name"],
                        value=item["value"],
                        source=source,
                        geographic_scope=item["geographic_scope"],
                    )
                )

            repository.add_country(
                CountryProfile(
                    country_code=payload["country_code"],
                    country_name=payload["country_name"],
                    attributes=tuple(attributes),
                )
            )

        return repository
