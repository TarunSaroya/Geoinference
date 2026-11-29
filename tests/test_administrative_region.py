import pytest

from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.geographic_profile import KnowledgeSource


@pytest.fixture
def source():
    return KnowledgeSource(
        name="Test source",
        url="https://example.com",
    )


def test_valid_region(source):
    region = AdministrativeRegion(
        region_id="IND-TEST",
        country_code="IN",
        name="Rajasthan",
        source=source,
        iso_code="IN-RJ",
    )

    assert region.country_code == "IN"
    assert region.iso_code == "IN-RJ"


def test_english_display_name(source):
    region = AdministrativeRegion(
        region_id="TEST-1",
        country_code="DE",
        name="Bayern",
        english_name="Bavaria",
        source=source,
    )

    assert region.display_name == "Bavaria"


def test_native_display_name(source):
    region = AdministrativeRegion(
        region_id="TEST-1",
        country_code="IN",
        name="Rajasthan",
        source=source,
    )

    assert region.display_name == "Rajasthan"


@pytest.mark.parametrize(
    "country_code",
    ["", "IND", "in", "12"],
)
def test_invalid_country_code(source, country_code):
    with pytest.raises(ValueError):
        AdministrativeRegion(
            region_id="TEST-1",
            country_code=country_code,
            name="Test region",
            source=source,
        )


def test_invalid_geonames_id(source):
    with pytest.raises(ValueError):
        AdministrativeRegion(
            region_id="TEST-1",
            country_code="IN",
            name="Test region",
            geonames_id=-99,
            source=source,
        )


def test_empty_region_id(source):
    with pytest.raises(ValueError):
        AdministrativeRegion(
            region_id="",
            country_code="IN",
            name="Test region",
            source=source,
        )


def test_empty_region_name(source):
    with pytest.raises(ValueError):
        AdministrativeRegion(
            region_id="TEST-1",
            country_code="IN",
            name="",
            source=source,
        )
