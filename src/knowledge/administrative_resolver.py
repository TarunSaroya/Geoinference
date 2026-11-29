import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import shapefile
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.geographic_profile import (
    GeographicLocation,
    KnowledgeSource,
)


@dataclass(frozen=True, slots=True)
class AdministrativeBoundary:
    region: AdministrativeRegion
    geometry: BaseGeometry


class AdministrativeResolver:
    def __init__(
        self,
        boundaries: list[AdministrativeBoundary],
    ) -> None:
        if not boundaries:
            raise ValueError("Administrative boundaries cannot be empty")

        self._boundaries = tuple(boundaries)

        self._index = STRtree([boundary.geometry for boundary in self._boundaries])

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()

        if text in {"", "-99", "-99.0"}:
            return None

        return text

    @staticmethod
    def _optional_id(value: Any) -> int | None:
        try:
            identifier = int(value)
        except (ValueError, TypeError, OverflowError):
            return None

        return identifier if identifier > 0 else None

    @classmethod
    def _alternate_names(
        cls,
        record: dict[str, Any],
    ) -> tuple[str, ...]:
        names = set()

        for field, value in record.items():
            if field.startswith("name_"):
                text = cls._optional_text(value)

                if text:
                    names.add(text)

        primary_name = cls._optional_text(record.get("name"))

        if primary_name:
            names.discard(primary_name)

        return tuple(sorted(names))

    @classmethod
    def from_shapefile(
        cls,
        path: str | Path,
    ) -> "AdministrativeResolver":
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()

        source = KnowledgeSource(
            name="Natural Earth Admin 1",
            url="https://www.naturalearthdata.com/",
            version=f"sha256:{fingerprint}",
        )

        boundaries = []

        with shapefile.Reader(str(path)) as reader:
            for item in reader.iterShapeRecords():
                record = item.record.as_dict()

                region_id = cls._optional_text(record.get("adm1_code"))

                country_code = cls._optional_text(record.get("iso_a2"))

                name = cls._optional_text(record.get("name"))

                if not region_id or not name:
                    continue

                if (
                    not country_code
                    or len(country_code) != 2
                    or not country_code.isascii()
                    or not country_code.isalpha()
                    or not country_code.isupper()
                ):
                    continue

                geometry = shape(item.shape.__geo_interface__)

                if not geometry.is_valid:
                    geometry = make_valid(geometry)

                if geometry.is_empty:
                    continue

                if geometry.area <= 0:
                    continue

                region = AdministrativeRegion(
                    region_id=region_id,
                    country_code=country_code,
                    name=name,
                    english_name=cls._optional_text(record.get("name_en")),
                    region_type=cls._optional_text(record.get("type_en")),
                    iso_code=cls._optional_text(record.get("iso_3166_2")),
                    geonames_id=cls._optional_id(record.get("gn_id")),
                    geonames_admin_code=cls._optional_text(record.get("gn_a1_code")),
                    wikidata_id=cls._optional_text(record.get("wikidataid")),
                    alternate_names=cls._alternate_names(record),
                    source=source,
                )

                boundaries.append(
                    AdministrativeBoundary(
                        region=region,
                        geometry=geometry,
                    )
                )

        return cls(boundaries)

    @property
    def boundary_count(self) -> int:
        return len(self._boundaries)

    @property
    def regions(self) -> tuple[AdministrativeRegion, ...]:
        regions = {
            (
                boundary.region.country_code,
                boundary.region.region_id,
            ): boundary.region
            for boundary in self._boundaries
        }

        return tuple(regions.values())

    def resolve(
        self,
        latitude: float,
        longitude: float,
        country_code: str | None = None,
    ) -> AdministrativeRegion | None:
        GeographicLocation(
            latitude=latitude,
            longitude=longitude,
        )

        point = Point(longitude, latitude)

        indices = self._index.query(
            point,
            predicate="covered_by",
        )

        matches = {}

        for index in indices:
            region = self._boundaries[int(index)].region

            if country_code is not None and region.country_code != country_code:
                continue

            matches[(region.country_code, region.region_id)] = region

        if len(matches) != 1:
            return None

        return next(iter(matches.values()))
