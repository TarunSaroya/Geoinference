import pytest
from shapely.geometry import box

from src.knowledge.geographic_resolver import (
    CountryBoundary,
    GeographicResolver,
)


@pytest.fixture
def resolver():
    return GeographicResolver(
        boundaries=[
            CountryBoundary(
                country_code="AA",
                country_name="Country A",
                geometry=box(0, 0, 10, 10),
            ),
            CountryBoundary(
                country_code="BB",
                country_name="Country B",
                geometry=box(10, 0, 20, 10),
            ),
        ]
    )


def test_resolve_country_a(resolver):
    result = resolver.resolve(
        latitude=5,
        longitude=5,
    )

    assert result.country_code == "AA"
    assert result.country_name == "Country A"


def test_resolve_country_b(resolver):
    result = resolver.resolve(
        latitude=5,
        longitude=15,
    )

    assert result.country_code == "BB"


def test_unresolved_coordinate(resolver):
    result = resolver.resolve(
        latitude=50,
        longitude=50,
    )

    assert not result.is_resolved


def test_ambiguous_boundary(resolver):
    result = resolver.resolve(
        latitude=5,
        longitude=10,
    )

    assert not result.is_resolved


def test_invalid_coordinates(resolver):
    with pytest.raises(ValueError):
        resolver.resolve(
            latitude=100,
            longitude=0,
        )


def test_boundary_count(resolver):
    assert resolver.boundary_count == 2


def test_empty_boundaries():
    with pytest.raises(ValueError):
        GeographicResolver([])


def test_missing_shapefile(tmp_path):
    with pytest.raises(FileNotFoundError):
        GeographicResolver.from_shapefile(tmp_path / "missing.shp")
