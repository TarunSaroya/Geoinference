import pytest

from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_name_index import GeographicNameIndex
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    KnowledgeSource,
)


@pytest.fixture
def name_index():
    source = KnowledgeSource(
        name="Test source",
        url="https://example.com",
    )

    country = CountryProfile(
        country_code="BR",
        country_name="Brazil",
        attributes=(
            GeographicAttribute(
                name="country_names",
                value=[
                    "Brazil",
                    "Brasil",
                    "BR",
                    "BRA",
                ],
                source=source,
                geographic_scope="country",
            ),
            GeographicAttribute(
                name="country_code_alpha3",
                value="BRA",
                source=source,
                geographic_scope="country",
            ),
        ),
    )

    regions = [
        AdministrativeRegion(
            region_id="BR-1",
            country_code="BR",
            name="Bahia",
            source=source,
            geonames_admin_code="BR.05",
        ),
        AdministrativeRegion(
            region_id="IN-1",
            country_code="IN",
            name="Rajasthan",
            source=source,
            alternate_names=("राजस्थान",),
        ),
        AdministrativeRegion(
            region_id="BR-2",
            country_code="BR",
            name="São Paulo",
            source=source,
        ),
    ]

    return GeographicNameIndex(
        countries=[country],
        regions=regions,
    )


def test_country_name(name_index):
    matches = name_index.search("Brazil")

    assert len(matches) == 1
    assert matches[0].country_code == "BR"
    assert matches[0].entity_type == "country"


def test_country_alias(name_index):
    matches = name_index.search("BRASIL")

    assert matches[0].name == "Brazil"


def test_alpha2_excluded(name_index):
    assert name_index.search("BR") == ()


def test_alpha3_excluded(name_index):
    assert name_index.search("BRA") == ()


def test_administrative_name(name_index):
    matches = name_index.search("Bahia")

    assert len(matches) == 1
    assert matches[0].entity_type == ("administrative_region")


def test_administrative_code(name_index):
    matches = name_index.search("Bahia")

    assert matches[0].administrative_code == ("BR.05")


def test_normalized_region(name_index):
    matches = name_index.search("SAO PAULO")

    assert matches[0].name == "São Paulo"


def test_multilingual_region(name_index):
    matches = name_index.search("राजस्थान")

    assert matches[0].name == "Rajasthan"


def test_unknown_name(name_index):
    assert name_index.search("Unknown xyz") == ()


def test_indexed_names(name_index):
    assert name_index.indexed_name_count > 0


def test_empty_index():
    index = GeographicNameIndex()

    assert index.indexed_name_count == 0
    assert index.search("Brazil") == ()
