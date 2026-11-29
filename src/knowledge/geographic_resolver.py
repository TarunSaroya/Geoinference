from dataclasses import dataclass
from pathlib import Path

import shapefile
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from src.knowledge.geographic_profile import (
    GeographicLocation,
    KnowledgeSource,
)

NATURAL_EARTH_SOURCE = KnowledgeSource(
    name="Natural Earth",
    url="https://www.naturalearthdata.com/",
    version="1:10m Admin 0 Countries",
)


@dataclass(frozen=True, slots=True)
class CountryBoundary:
    country_code: str
    country_name: str
    geometry: BaseGeometry


class GeographicResolver:
    def __init__(
        self,
        boundaries: list[CountryBoundary],
        source: KnowledgeSource = NATURAL_EARTH_SOURCE,
    ) -> None:
        if not boundaries:
            raise ValueError("At least one country boundary is required")

        self._boundaries = tuple(boundaries)
        self._source = source

        self._index = STRtree([boundary.geometry for boundary in self._boundaries])

    @classmethod
    def from_shapefile(
        cls,
        path: str | Path,
    ) -> "GeographicResolver":
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        boundaries = []

        with shapefile.Reader(str(path)) as reader:
            for record in reader.iterShapeRecords():
                attributes = record.record.as_dict()

                country_code = str(attributes.get("ISO_A2", "")).strip()

                if country_code in ("", "-99"):
                    country_code = str(attributes.get("ISO_A2_EH", "")).strip()

                if country_code in ("", "-99"):
                    continue

                country_name = str(attributes.get("ADMIN", "")).strip()

                if not country_name:
                    continue

                geometry = shape(record.shape.__geo_interface__)

                if not geometry.is_valid:
                    geometry = make_valid(geometry)

                if geometry.is_empty:
                    continue

                boundaries.append(
                    CountryBoundary(
                        country_code=country_code,
                        country_name=country_name,
                        geometry=geometry,
                    )
                )

        return cls(boundaries)

    @property
    def boundary_count(self) -> int:
        return len(self._boundaries)

    def resolve(
        self,
        latitude: float,
        longitude: float,
    ) -> GeographicLocation:
        location = GeographicLocation(
            latitude=latitude,
            longitude=longitude,
        )

        point = Point(longitude, latitude)

        indices = self._index.query(
            point,
            predicate="covered_by",
        )

        if len(indices) != 1:
            return location

        boundary = self._boundaries[int(indices[0])]

        return GeographicLocation(
            latitude=latitude,
            longitude=longitude,
            country_code=boundary.country_code,
            country_name=boundary.country_name,
            source=self._source,
        )
