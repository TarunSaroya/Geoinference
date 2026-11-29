import json

import pytest

from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    GeographicLocation,
    KnowledgeSource,
)
from src.knowledge.knowledge_repository import (
    KnowledgeRepository,
)


@pytest.fixture
def country():
    return CountryProfile(
        country_code="IN",
        country_name="India",
        attributes=(
            GeographicAttribute(
                name="test_attribute",
                value="test_value",
                source=KnowledgeSource(
                    name="Test source",
                    url="https://example.com",
                ),
                geographic_scope="country",
            ),
        ),
    )


def test_add_country(country):
    repository = KnowledgeRepository()
    repository.add_country(country)

    assert repository.country_count == 1
    assert repository.get_country("IN") == country


def test_case_insensitive_lookup(country):
    repository = KnowledgeRepository()
    repository.add_country(country)

    assert repository.get_country("in") == country


def test_duplicate_country(country):
    repository = KnowledgeRepository()
    repository.add_country(country)

    with pytest.raises(ValueError):
        repository.add_country(country)


def test_unknown_country():
    repository = KnowledgeRepository()

    assert repository.get_country("XX") is None


def test_geographic_profile(country):
    repository = KnowledgeRepository()
    repository.add_country(country)

    location = GeographicLocation(
        latitude=28.61,
        longitude=77.20,
        country_code="IN",
    )

    profile = repository.get_profile(location)

    assert profile.location == location
    assert profile.attributes == country.attributes


def test_unresolved_profile():
    repository = KnowledgeRepository()

    profile = repository.get_profile(
        GeographicLocation(
            latitude=0,
            longitude=0,
        )
    )

    assert profile.attributes == ()


def test_load_directory(tmp_path):
    payload = {
        "country_code": "IN",
        "country_name": "India",
        "attributes": [
            {
                "name": "test_attribute",
                "value": "test_value",
                "geographic_scope": "country",
                "source": {
                    "name": "Test source",
                    "url": "https://example.com",
                },
            }
        ],
    }

    path = tmp_path / "IN.json"

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    repository = KnowledgeRepository.from_directory(tmp_path)

    assert repository.country_count == 1

    country = repository.get_country("IN")

    assert country is not None

    attribute = country.get_attribute("test_attribute")

    assert attribute is not None
    assert attribute.value == "test_value"


def test_invalid_country_code():
    with pytest.raises(ValueError):
        CountryProfile(
            country_code="INDIA",
            country_name="India",
        )
