import json
import sqlite3
from pathlib import Path

from src.knowledge.geonames_importer import GeoNamesImporter
from src.knowledge.place import (
    GazetteerAdministrativeRegion,
    GeographicPlace,
)
from src.knowledge.text_normalizer import normalize_place_name


class Gazetteer:
    SCHEMA_VERSION = "1"

    def __init__(
        self,
        database_path: str | Path,
    ) -> None:
        self.database_path = Path(database_path).resolve()

        if not self.database_path.is_file():
            raise FileNotFoundError(self.database_path)

        self._connection = sqlite3.connect(
            self.database_path.as_uri() + "?mode=ro",
            uri=True,
        )

        self._connection.row_factory = sqlite3.Row

        try:
            if self.metadata.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("Unsupported gazetteer schema")
        except Exception:
            self._connection.close()
            raise

    @classmethod
    def build(
        cls,
        importer: GeoNamesImporter,
        database_path: str | Path,
    ) -> dict[str, int]:
        path = Path(database_path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = path.with_suffix(".building")

        if temporary.exists():
            raise FileExistsError(f"Build file already exists: {temporary}")

        connection = sqlite3.connect(temporary)

        place_count = 0
        name_count = 0
        administrative_count = 0

        try:
            connection.executescript(
                """
                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE places (
                    geonames_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    ascii_name TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    country_code TEXT NOT NULL,
                    feature_class TEXT NOT NULL,
                    feature_code TEXT NOT NULL,
                    population INTEGER NOT NULL,
                    admin1_code TEXT,
                    admin2_code TEXT,
                    alternate_names TEXT NOT NULL,
                    timezone TEXT
                );

                CREATE TABLE place_names (
                    normalized_name TEXT NOT NULL,
                    geonames_id INTEGER NOT NULL,
                    PRIMARY KEY (
                        normalized_name,
                        geonames_id
                    ),
                    FOREIGN KEY (geonames_id)
                        REFERENCES places(geonames_id)
                );

                CREATE TABLE administrative_regions (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    ascii_name TEXT NOT NULL,
                    geonames_id INTEGER NOT NULL
                );
                """
            )

            metadata = importer.source_metadata
            metadata["schema_version"] = cls.SCHEMA_VERSION

            connection.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                metadata.items(),
            )

            for place in importer.iter_places():
                connection.execute(
                    """
                    INSERT INTO places VALUES (
                        ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        place.geonames_id,
                        place.name,
                        place.ascii_name,
                        place.latitude,
                        place.longitude,
                        place.country_code,
                        place.feature_class,
                        place.feature_code,
                        place.population,
                        place.admin1_code,
                        place.admin2_code,
                        json.dumps(
                            place.alternate_names,
                            ensure_ascii=False,
                        ),
                        place.timezone,
                    ),
                )

                names = {
                    normalize_place_name(name)
                    for name in (
                        place.name,
                        place.ascii_name,
                        *place.alternate_names,
                    )
                }

                names.discard("")

                connection.executemany(
                    """
                    INSERT INTO place_names
                    VALUES (?, ?)
                    """,
                    ((name, place.geonames_id) for name in names),
                )

                place_count += 1
                name_count += len(names)

                if place_count % 25000 == 0:
                    print(f"Imported {place_count:,} places")

            if place_count == 0:
                raise ValueError("Gazetteer contains no places")

            for region in importer.iter_administrative_regions():
                connection.execute(
                    """
                    INSERT INTO administrative_regions
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        region.code,
                        region.name,
                        region.ascii_name,
                        region.geonames_id,
                    ),
                )

                administrative_count += 1

            connection.execute(
                """
                CREATE INDEX idx_places_country
                ON places(country_code)
                """
            )

            connection.commit()

            integrity = connection.execute("PRAGMA quick_check").fetchone()

            if integrity[0] != "ok":
                raise RuntimeError("Gazetteer integrity check failed")

        except Exception:
            connection.close()
            temporary.unlink(missing_ok=True)
            raise

        else:
            connection.close()
            temporary.replace(path)

        return {
            "places": place_count,
            "indexed_names": name_count,
            "administrative_regions": administrative_count,
        }

    @staticmethod
    def _to_place(
        row: sqlite3.Row,
    ) -> GeographicPlace:
        return GeographicPlace(
            geonames_id=row["geonames_id"],
            name=row["name"],
            ascii_name=row["ascii_name"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            country_code=row["country_code"],
            feature_class=row["feature_class"],
            feature_code=row["feature_code"],
            population=row["population"],
            admin1_code=row["admin1_code"],
            admin2_code=row["admin2_code"],
            alternate_names=tuple(json.loads(row["alternate_names"])),
            timezone=row["timezone"],
        )

    @property
    def metadata(self) -> dict[str, str]:
        rows = self._connection.execute("SELECT key, value FROM metadata")

        return {row["key"]: row["value"] for row in rows}

    @property
    def place_count(self) -> int:
        return int(
            self._connection.execute("SELECT COUNT(*) FROM places").fetchone()[0]
        )

    @property
    def indexed_name_count(self) -> int:
        return int(
            self._connection.execute("SELECT COUNT(*) FROM place_names").fetchone()[0]
        )

    def search(
        self,
        name: str,
        country_code: str | None = None,
        limit: int = 20,
    ) -> tuple[GeographicPlace, ...]:
        if not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000")

        normalized = normalize_place_name(name)

        if not normalized:
            return ()

        query = """
            SELECT p.*
            FROM place_names n
            JOIN places p
                ON n.geonames_id = p.geonames_id
            WHERE n.normalized_name = ?
        """

        parameters: list[str | int] = [normalized]

        if country_code is not None:
            query += " AND p.country_code = ?"

            parameters.append(country_code.strip().upper())

        query += """
            ORDER BY p.population DESC,
                     p.geonames_id ASC
            LIMIT ?
        """

        parameters.append(limit)

        rows = self._connection.execute(
            query,
            parameters,
        )

        return tuple(self._to_place(row) for row in rows)

    def get_place(
        self,
        geonames_id: int,
    ) -> GeographicPlace | None:
        row = self._connection.execute(
            """
            SELECT * FROM places
            WHERE geonames_id = ?
            """,
            (geonames_id,),
        ).fetchone()

        return self._to_place(row) if row is not None else None

    def get_administrative_region(
        self,
        code: str,
    ) -> GazetteerAdministrativeRegion | None:
        row = self._connection.execute(
            """
            SELECT *
            FROM administrative_regions
            WHERE code = ?
            """,
            (code,),
        ).fetchone()

        if row is None:
            return None

        return GazetteerAdministrativeRegion(
            code=row["code"],
            name=row["name"],
            ascii_name=row["ascii_name"],
            geonames_id=row["geonames_id"],
        )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "Gazetteer":
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()
