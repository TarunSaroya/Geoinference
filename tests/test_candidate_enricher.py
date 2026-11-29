import pytest
from shapely.geometry import box

from src.core.geographic_candidate import GeographicCandidate
from src.core.prediction import GeographicPrediction
from src.knowledge.candidate_enricher import CandidateEnricher
from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    KnowledgeSource,
)
from src.knowledge.geographic_resolver import (
    CountryBoundary,
    GeographicResolver,
)
from src.knowledge.knowledge_repository import KnowledgeRepository


@pytest.fixture
def enricher():
    resolver = GeographicResolver(
        boundaries=[
            CountryBoundary(
                country_code="AA",
                country_name="Country A",
                geometry=box(0, 0, 10, 10),
            ),
            CountryBoundary(
                country_code="BB",
                country_name="Country B",
                geometry=box(20, 20, 30, 30),
            ),
        ]
    )

    repository = KnowledgeRepository()

    repository.add_country(
        CountryProfile(
            country_code="AA",
            country_name="Country A",
            attributes=(
                GeographicAttribute(
                    name="languages",
                    value={"eng": "English"},
                    source=KnowledgeSource(
                        name="Test source",
                        url="https://example.com",
                    ),
                    geographic_scope="country",
                ),
            ),
        )
    )

    return CandidateEnricher(
        resolver=resolver,
        repository=repository,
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
                latitude=25,
                longitude=25,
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
        execution_time_ms=0.0,
        model_loading_time_ms=0.0,
        device="cpu",
        model_version="test",
        score_type="test",
    )


def test_candidate_count(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.candidate_count == 3


def test_country_resolution(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.candidates[0].country_code == "AA"
    assert result.candidates[1].country_code == "BB"
    assert result.candidates[2].country_code is None


def test_knowledge_attachment(enricher, prediction):
    result = enricher.enrich(prediction)

    candidate = result.candidates[0]

    attribute = candidate.profile.get_attribute("languages")

    assert attribute is not None
    assert attribute.value == {"eng": "English"}


def test_missing_country_knowledge(enricher, prediction):
    result = enricher.enrich(prediction)

    candidate = result.candidates[1]

    assert candidate.is_resolved
    assert not candidate.has_knowledge


def test_enrichment_statistics(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.resolved_count == 2
    assert result.unresolved_count == 1
    assert result.knowledge_count == 1


def test_original_candidates_preserved(enricher, prediction):
    result = enricher.enrich(prediction)

    original = tuple(item.candidate for item in result.candidates)

    assert original == prediction.candidates


def test_execution_time(enricher, prediction):
    result = enricher.enrich(prediction)

    assert result.execution_time_ms >= 0
