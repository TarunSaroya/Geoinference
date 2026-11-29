from collections import defaultdict
from collections.abc import Iterable

from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_text_evidence import GeographicName
from src.knowledge.text_normalizer import normalize_place_name


class GeographicNameIndex:
    def __init__(
        self,
        countries: Iterable[CountryProfile] = (),
        regions: Iterable[AdministrativeRegion] = (),
    ) -> None:
        self._index: dict[
            str,
            dict[tuple[str, str, str], GeographicName],
        ] = defaultdict(dict)

        for country in countries:
            self._add_country(country)

        for region in regions:
            self._add_region(region)

    def _add(
        self,
        alias: str,
        entity: GeographicName,
    ) -> None:
        normalized = normalize_place_name(alias)

        if len(normalized.replace(" ", "")) < 3:
            return

        if not any(character.isalpha() for character in normalized):
            return

        key = (
            entity.entity_type,
            entity.country_code,
            entity.entity_id,
        )

        self._index[normalized][key] = entity

    def _add_country(
        self,
        country: CountryProfile,
    ) -> None:
        entity = GeographicName(
            name=country.country_name,
            entity_type="country",
            country_code=country.country_code,
            entity_id=country.country_code,
            source="country_knowledge",
        )

        aliases = {country.country_name}

        attribute = country.get_attribute("country_names")

        if attribute is not None:
            if isinstance(attribute.value, list):
                aliases.update(
                    name for name in attribute.value if isinstance(name, str)
                )

        alpha3 = country.get_attribute("country_code_alpha3")

        excluded = {country.country_code.casefold()}

        if alpha3 is not None:
            excluded.add(str(alpha3.value).casefold())

        for alias in aliases:
            if alias.strip().casefold() in excluded:
                continue

            self._add(alias, entity)

    def _add_region(
        self,
        region: AdministrativeRegion,
    ) -> None:
        entity = GeographicName(
            name=region.display_name,
            entity_type="administrative_region",
            country_code=region.country_code,
            entity_id=region.region_id,
            administrative_code=(region.geonames_admin_code),
            source=region.source.name,
        )

        aliases = {
            region.name,
            region.display_name,
            *region.alternate_names,
        }

        for alias in aliases:
            self._add(alias, entity)

    @property
    def indexed_name_count(self) -> int:
        return len(self._index)

    def search(
        self,
        name: str,
    ) -> tuple[GeographicName, ...]:
        normalized = normalize_place_name(name)

        entities = self._index.get(
            normalized,
            {},
        )

        return tuple(
            sorted(
                entities.values(),
                key=lambda entity: (
                    entity.entity_type,
                    entity.country_code,
                    entity.entity_id,
                ),
            )
        )
