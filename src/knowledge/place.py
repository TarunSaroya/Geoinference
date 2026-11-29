import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GeographicPlace:
    geonames_id: int
    name: str
    ascii_name: str
    latitude: float
    longitude: float
    country_code: str
    feature_class: str
    feature_code: str
    population: int = 0
    admin1_code: str | None = None
    admin2_code: str | None = None
    alternate_names: tuple[str, ...] = ()
    timezone: str | None = None

    def __post_init__(self) -> None:
        if self.geonames_id <= 0:
            raise ValueError("Invalid GeoNames ID")

        if not self.name.strip():
            raise ValueError("Place name cannot be empty")

        if not math.isfinite(self.latitude):
            raise ValueError("Invalid latitude")

        if not math.isfinite(self.longitude):
            raise ValueError("Invalid longitude")

        if not -90 <= self.latitude <= 90:
            raise ValueError("Latitude out of range")

        if not -180 <= self.longitude <= 180:
            raise ValueError("Longitude out of range")

        if (
            len(self.country_code) != 2
            or not self.country_code.isascii()
            or not self.country_code.isalpha()
            or not self.country_code.isupper()
        ):
            raise ValueError("Invalid country code")

        if self.population < 0:
            raise ValueError("Population cannot be negative")

    @property
    def administrative_key(self) -> str | None:
        if not self.admin1_code:
            return None

        return f"{self.country_code}.{self.admin1_code}"

    @property
    def source_url(self) -> str:
        return f"https://www.geonames.org/{self.geonames_id}/"


@dataclass(frozen=True, slots=True)
class GazetteerAdministrativeRegion:
    code: str
    name: str
    ascii_name: str
    geonames_id: int
