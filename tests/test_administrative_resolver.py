import pytest
from shapely.geometry import box

from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.administrative_resolver import (
    AdministrativeBoundary,
    AdministrativeResolver,
)
from src.knowledge.geographic_profile import KnowledgeSource


@pytest.fixture
def resolver():
    source = KnowledgeSource(
        name="Test source",
        url="https://example.com",
    )

    return AdministrativeResolver(
        boundaries=[
            AdministrativeBoundary(
                region=AdministrativeRegion(
                    region_id="AA-1",
                    country_code="AA",
                    name="Region One",
                    source=source,
                ),
                geometry=box(0, 0, 10, 10),
            ),
            AdministrativeBoundary(
                region=AdministrativeRegion(
                    region_id="AA-2",
                    country_code="AA",
                    name="Region Two",
                    source=source,
                ),
                geometry=box(10, 0, 20, 10),
            ),
            AdministrativeBoundary(
                region=AdministrativeRegion(
                    region_id="BB-1",
                    country_code="BB",
                    name="Region Three",
                    source=source,
                ),
                geometry=box(20, 0, 30, 10),
            ),
        ]
    )


def test_resolve_first_region(resolver):
    region = resolver.resolve(5, 5, "AA")

    assert region is not None
    assert region.region_id == "AA-1"


def test_resolve_second_region(resolver):
    region = resolver.resolve(5, 15, "AA")

    assert region is not None
    assert region.region_id == "AA-2"


def test_country_consistency(resolver):
    assert resolver.resolve(5, 25, "AA") is None


def test_cross_country_resolution(resolver):
    region = resolver.resolve(5, 25, "BB")

    assert region is not None
    assert region.region_id == "BB-1"


def test_without_country_filter(resolver):
    region = resolver.resolve(5, 5)

    assert region is not None
    assert region.region_id == "AA-1"


def test_ambiguous_boundary(resolver):
    assert resolver.resolve(5, 10, "AA") is None


def test_country_filter_resolves_shared_boundary(resolver):
    region = resolver.resolve(5, 20, "AA")

    assert region is not None
    assert region.region_id == "AA-2"


def test_unresolved_location(resolver):
    assert resolver.resolve(50, 50) is None


def test_invalid_coordinates(resolver):
    with pytest.raises(ValueError):
        resolver.resolve(100, 0)


def test_boundary_count(resolver):
    assert resolver.boundary_count == 3


def test_empty_boundaries():
    with pytest.raises(ValueError):
        AdministrativeResolver([])


def test_missing_shapefile(tmp_path):
    with pytest.raises(FileNotFoundError):
        AdministrativeResolver.from_shapefile(tmp_path / "missing.zip")


def test_duplicate_region_polygons():
    region = AdministrativeRegion(
        region_id="AA-1",
        country_code="AA",
        name="Region One",
        source=KnowledgeSource(
            name="Test source",
            url="https://example.com",
        ),
    )

    resolver = AdministrativeResolver(
        [
            AdministrativeBoundary(
                region=region,
                geometry=box(0, 0, 10, 10),
            ),
            AdministrativeBoundary(
                region=region,
                geometry=box(5, 5, 15, 15),
            ),
        ]
    )

    assert resolver.resolve(7, 7) == region
