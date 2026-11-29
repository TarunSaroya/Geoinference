import hashlib
import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

from src.knowledge.place import (
    GazetteerAdministrativeRegion,
    GeographicPlace,
)


class GeoNamesImporter:
    SOURCE_NAME = "GeoNames"
    SOURCE_URL = "https://download.geonames.org/export/dump/"

    def __init__(
        self,
        cities_path: str | Path,
        administrative_path: str | Path,
    ) -> None:
        self.cities_path = Path(cities_path)
        self.administrative_path = Path(administrative_path)

        for path in (
            self.cities_path,
            self.administrative_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

    @staticmethod
    def fingerprint(path: Path) -> str:
        with path.open("rb") as file:
            return hashlib.file_digest(
                file,
                "sha256",
            ).hexdigest()

    @property
    def source_metadata(self) -> dict[str, str]:
        return {
            "source": self.SOURCE_NAME,
            "source_url": self.SOURCE_URL,
            "cities_sha256": self.fingerprint(self.cities_path),
            "administrative_sha256": self.fingerprint(self.administrative_path),
        }

    @staticmethod
    def parse_place(line: str) -> GeographicPlace:
        fields = line.rstrip("\r\n").split("\t")

        if len(fields) != 19:
            raise ValueError(f"Expected 19 fields, got {len(fields)}")

        alternate_names = tuple(
            name.strip() for name in fields[3].split(",") if name.strip()
        )

        return GeographicPlace(
            geonames_id=int(fields[0]),
            name=fields[1],
            ascii_name=fields[2],
            alternate_names=alternate_names,
            latitude=float(fields[4]),
            longitude=float(fields[5]),
            feature_class=fields[6],
            feature_code=fields[7],
            country_code=fields[8],
            admin1_code=fields[10] or None,
            admin2_code=fields[11] or None,
            population=int(fields[14] or 0),
            timezone=fields[17] or None,
        )

    def iter_places(
        self,
    ) -> Iterator[GeographicPlace]:
        with zipfile.ZipFile(self.cities_path) as archive:
            with archive.open("cities500.txt") as raw:
                with io.TextIOWrapper(
                    raw,
                    encoding="utf-8",
                ) as file:
                    for number, line in enumerate(
                        file,
                        start=1,
                    ):
                        if not line.strip():
                            continue

                        try:
                            place = self.parse_place(line)
                        except ValueError as error:
                            raise ValueError(
                                f"GeoNames line {number}: {error}"
                            ) from error

                        yield place

    def iter_administrative_regions(
        self,
    ) -> Iterator[GazetteerAdministrativeRegion]:
        with self.administrative_path.open(encoding="utf-8") as file:
            for number, line in enumerate(
                file,
                start=1,
            ):
                if not line.strip():
                    continue

                fields = line.rstrip("\r\n").split("\t")

                if len(fields) != 4:
                    raise ValueError(
                        f"Administrative line {number}: expected four fields"
                    )

                yield GazetteerAdministrativeRegion(
                    code=fields[0],
                    name=fields[1],
                    ascii_name=fields[2],
                    geonames_id=int(fields[3]),
                )
