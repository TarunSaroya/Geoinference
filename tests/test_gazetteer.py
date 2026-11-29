import pytest

from src.knowledge.gazetteer import Gazetteer


def test_place_count(test_gazetteer):
    assert test_gazetteer.place_count == 5


def test_exact_search(test_gazetteer):
    places = test_gazetteer.search("São Paulo")

    assert len(places) == 1
    assert places[0].geonames_id == 1


def test_normalized_search(test_gazetteer):
    places = test_gazetteer.search("SAO PAULO")

    assert len(places) == 1


def test_alternate_name(test_gazetteer):
    places = test_gazetteer.search("Sampa")

    assert places[0].geonames_id == 1


def test_multilingual_search(test_gazetteer):
    places = test_gazetteer.search("नई दिल्ली")

    assert places[0].geonames_id == 4


def test_ambiguous_search(test_gazetteer):
    places = test_gazetteer.search("Springfield")

    assert len(places) == 2
    assert places[0].population == 200000


def test_country_filter(test_gazetteer):
    assert (
        test_gazetteer.search(
            "São Paulo",
            country_code="IN",
        )
        == ()
    )


def test_search_limit(test_gazetteer):
    places = test_gazetteer.search(
        "Springfield",
        limit=1,
    )

    assert len(places) == 1


def test_invalid_limit(test_gazetteer):
    with pytest.raises(ValueError):
        test_gazetteer.search(
            "Delhi",
            limit=0,
        )


def test_unknown_place(test_gazetteer):
    assert test_gazetteer.search("Unknown place xyz") == ()


def test_empty_search(test_gazetteer):
    assert test_gazetteer.search("") == ()


def test_get_place(test_gazetteer):
    place = test_gazetteer.get_place(1)

    assert place is not None
    assert place.name == "São Paulo"


def test_missing_place(test_gazetteer):
    assert test_gazetteer.get_place(999) is None


def test_administrative_lookup(test_gazetteer):
    region = test_gazetteer.get_administrative_region("BR.27")

    assert region is not None
    assert region.name == "São Paulo"


def test_missing_administrative_region(
    test_gazetteer,
):
    assert test_gazetteer.get_administrative_region("XX.99") is None


def test_database_metadata(test_gazetteer):
    assert test_gazetteer.metadata["schema_version"] == "1"


def test_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        Gazetteer(tmp_path / "missing.sqlite3")
