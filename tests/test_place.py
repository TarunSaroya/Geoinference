import pytest

from src.knowledge.place import GeographicPlace


def make_place(**overrides):
    values = {
        "geonames_id": 123,
        "name": "Test City",
        "ascii_name": "Test City",
        "latitude": 10.0,
        "longitude": 20.0,
        "country_code": "IN",
        "feature_class": "P",
        "feature_code": "PPL",
        "population": 1000,
        "admin1_code": "24",
    }

    values.update(overrides)

    return GeographicPlace(**values)


def test_valid_place():
    place = make_place()

    assert place.name == "Test City"
    assert place.geonames_id == 123


def test_administrative_key():
    assert make_place().administrative_key == "IN.24"


def test_missing_administrative_key():
    place = make_place(admin1_code=None)

    assert place.administrative_key is None


def test_source_url():
    assert make_place().source_url == ("https://www.geonames.org/123/")


@pytest.mark.parametrize(
    "overrides",
    [
        {"geonames_id": 0},
        {"name": ""},
        {"latitude": 91},
        {"longitude": 181},
        {"latitude": float("nan")},
        {"country_code": "IND"},
        {"population": -1},
    ],
)
def test_invalid_place(overrides):
    with pytest.raises(ValueError):
        make_place(**overrides)
