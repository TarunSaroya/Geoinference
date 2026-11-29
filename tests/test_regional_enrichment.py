import pytest
from shapely.geometry import box

from src.core.geographic_candidate import GeographicCandidate
from src.core.prediction import GeographicPrediction
from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.administrative_resolver import (
    AdministrativeBoundary,
    AdministrativeResolver,
)
from src.knowledge.candidate_enricher import CandidateEnricher
from src.knowledge.geographic_profile import KnowledgeSource
from src.knowledge.geographic_resolver import (
    CountryBoundary,
    GeographicResolver,
)
from src.knowledge.knowledge_repository import KnowledgeRepository


@pytest.fixture
def country_resolver():
    return GeographicResolver(
        [
            CountryBoundary(
                country_code="AA",
                country_name="Country A",
                geometry=box(0, 0, 20, 20),
            )
        ]
    )


@pytest.fixture
def administrative_resolver():
    return AdministrativeResolver(
        [
            AdministrativeBoundary(
                region=AdministrativeRegion(
                    region_id="AA-1",
                    country_code="AA",
                    name="Region One",
                    source=KnowledgeSource(
                        name="Test source",
                        url="https://example.com",
                    ),
                ),
                geometry=box(0, 0, 10, 10),
            )
        ]
    )


@pytest.fixture
def prediction():
    return GeographicPrediction(
        source="test",
        candidates=(
            GeographicCandidate(
                latitude=5,
                longitude=5,
                score=0.6,
                rank=1,
                source="test",
            ),
            GeographicCandidate(
                latitude=15,
                longitude=15,
                score=0.3,
                rank=2,
                source="test",
            ),
            GeographicCandidate(
                latitude=50,
                longitude=50,
                score=0.1,
                rank=3,
                source="test",
            ),
        ),
        execution_time_ms=0,
        model_loading_time_ms=0,
        device="cpu",
        model_version="test",
        score_type="test",
    )


@pytest.fixture
def enricher(country_resolver, administrative_resolver):
    return CandidateEnricher(
        resolver=country_resolver,
        repository=KnowledgeRepository(),
        administrative_resolver=administrative_resolver,
    )


def test_region_attachment(enricher, prediction):
    result = enricher.enrich(prediction)

    candidate = result.candidates[0]

    assert candidate.is_region_resolved
    assert candidate.region_name == "Region One"


def test_region_in_geographic_profile(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.candidates[0].profile.location.region_name == "Region One"


def test_missing_region(enricher, prediction):
    result = enricher.enrich(prediction)

    candidate = result.candidates[1]

    assert candidate.is_resolved
    assert not candidate.is_region_resolved


def test_unresolved_country(enricher, prediction):
    result = enricher.enrich(prediction)

    candidate = result.candidates[2]

    assert not candidate.is_resolved
    assert not candidate.is_region_resolved


def test_regional_statistics(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.candidate_count == 3
    assert result.resolved_count == 2
    assert result.region_resolved_count == 1


def test_original_prediction_preserved(enricher, prediction):
    result = enricher.enrich(prediction)

    assert tuple(item.candidate for item in result.candidates) == prediction.candidates


def test_optional_administrative_resolver(
    country_resolver,
    prediction,
):
    enricher = CandidateEnricher(
        resolver=country_resolver,
        repository=KnowledgeRepository(),
    )

    result = enricher.enrich(prediction)

    assert result.resolved_count == 2
    assert result.region_resolved_count == 0
