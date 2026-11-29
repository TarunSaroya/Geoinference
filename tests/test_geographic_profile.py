import pytest

from src.knowledge.geographic_profile import (
    GeographicAttribute,
    GeographicLocation,
    GeographicProfile,
    KnowledgeSource,
)


def test_valid_location():
    location = GeographicLocation(
        latitude=28.61,
        longitude=77.20,
        country_code="IN",
        country_name="India",
    )

    assert location.is_resolved


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [
        (91, 0),
        (-91, 0),
        (0, 181),
        (0, -181),
    ],
)
def test_invalid_coordinates(latitude, longitude):
    with pytest.raises(ValueError):
        GeographicLocation(
            latitude=latitude,
            longitude=longitude,
        )


def test_unresolved_location():
    location = GeographicLocation(
        latitude=0,
        longitude=0,
    )

    assert not location.is_resolved


def test_attribute_lookup():
    source = KnowledgeSource(
        name="Test source",
        url="https://example.com",
    )

    attribute = GeographicAttribute(
        name="test_attribute",
        value="test_value",
        source=source,
        geographic_scope="country",
    )

    profile = GeographicProfile(
        location=GeographicLocation(
            latitude=28.61,
            longitude=77.20,
        ),
        attributes=(attribute,),
    )

    assert profile.get_attribute("test_attribute") == attribute

    assert profile.get_attribute("missing") is None


def test_empty_source_name():
    with pytest.raises(ValueError):
        KnowledgeSource(
            name="",
            url="https://example.com",
        )
