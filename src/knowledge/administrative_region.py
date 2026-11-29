from dataclasses import dataclass

from src.knowledge.geographic_profile import KnowledgeSource


@dataclass(frozen=True, slots=True)
class AdministrativeRegion:
    region_id: str
    country_code: str
    name: str
    source: KnowledgeSource
    english_name: str | None = None
    region_type: str | None = None
    iso_code: str | None = None
    geonames_id: int | None = None
    geonames_admin_code: str | None = None
    wikidata_id: str | None = None
    alternate_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.region_id.strip():
            raise ValueError("Region ID cannot be empty")

        if (
            len(self.country_code) != 2
            or not self.country_code.isascii()
            or not self.country_code.isalpha()
            or not self.country_code.isupper()
        ):
            raise ValueError("Invalid country code")

        if not self.name.strip():
            raise ValueError("Region name cannot be empty")

        if self.geonames_id is not None:
            if self.geonames_id <= 0:
                raise ValueError("Invalid GeoNames ID")

    @property
    def display_name(self) -> str:
        return self.english_name or self.name
