import zipfile

import pytest

from src.knowledge.gazetteer import Gazetteer
from src.knowledge.geonames_importer import GeoNamesImporter


def geonames_line(
    identifier,
    name,
    ascii_name,
    alternate_names,
    country,
    admin1,
    population,
):
    fields = [
        str(identifier),
        name,
        ascii_name,
        alternate_names,
        "10.0",
        "20.0",
        "P",
        "PPL",
        country,
        "",
        admin1,
        "",
        "",
        "",
        str(population),
        "",
        "",
        "UTC",
        "2026-01-01",
    ]

    return "\t".join(fields)


@pytest.fixture
def synthetic_geonames(tmp_path):
    records = [
        geonames_line(
            1,
            "São Paulo",
            "Sao Paulo",
            "Sampa",
            "BR",
            "27",
            1000000,
        ),
        geonames_line(
            2,
            "Springfield",
            "Springfield",
            "",
            "US",
            "IL",
            100000,
        ),
        geonames_line(
            3,
            "Springfield",
            "Springfield",
            "",
            "US",
            "MO",
            200000,
        ),
        geonames_line(
            4,
            "New Delhi",
            "New Delhi",
            "नई दिल्ली",
            "IN",
            "07",
            500000,
        ),
        geonames_line(
            5,
            "Delhi",
            "Delhi",
            "दिल्ली",
            "IN",
            "07",
            600000,
        ),
    ]

    cities = tmp_path / "cities500.zip"

    with zipfile.ZipFile(cities, "w") as archive:
        archive.writestr(
            "cities500.txt",
            "\n".join(records) + "\n",
        )

    administrative = tmp_path / "admin1CodesASCII.txt"

    administrative.write_text(
        "BR.27\tSão Paulo\tSao Paulo\t100\nIN.07\tDelhi\tDelhi\t101\n",
        encoding="utf-8",
    )

    return GeoNamesImporter(
        cities_path=cities,
        administrative_path=administrative,
    )


@pytest.fixture
def test_gazetteer(
    tmp_path,
    synthetic_geonames,
):
    path = tmp_path / "places.sqlite3"

    Gazetteer.build(
        synthetic_geonames,
        path,
    )

    with Gazetteer(path) as gazetteer:
        yield gazetteer
