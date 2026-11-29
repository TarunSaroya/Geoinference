import pytest

from src.knowledge.geonames_importer import GeoNamesImporter


def test_import_places(synthetic_geonames):
    places = tuple(synthetic_geonames.iter_places())

    assert len(places) == 5
    assert places[0].name == "São Paulo"


def test_alternate_names(synthetic_geonames):
    place = next(synthetic_geonames.iter_places())

    assert place.alternate_names == ("Sampa",)


def test_administrative_import(
    synthetic_geonames,
):
    regions = tuple(synthetic_geonames.iter_administrative_regions())

    assert len(regions) == 2
    assert regions[0].code == "BR.27"


def test_source_metadata(synthetic_geonames):
    metadata = synthetic_geonames.source_metadata

    assert metadata["source"] == "GeoNames"
    assert len(metadata["cities_sha256"]) == 64
    assert len(metadata["administrative_sha256"]) == 64


def test_invalid_record():
    with pytest.raises(ValueError):
        GeoNamesImporter.parse_place("123\tIncomplete")


def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        GeoNamesImporter(
            tmp_path / "missing.zip",
            tmp_path / "missing.txt",
        )
