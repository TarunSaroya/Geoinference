import pytest

from src.analysis.geographic_text_analyzer import GeographicTextAnalyzer
from src.core.evidence import Evidence
from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_name_index import GeographicNameIndex
from src.knowledge.geographic_profile import KnowledgeSource


def make_evidence(
    text,
    classification="possible_location_text",
    confidence=0.9,
    source="ocr",
):
    return Evidence(
        evidence_type="text",
        value=text,
        confidence=confidence,
        source=source,
        metadata={
            "classification": classification,
        },
    )


@pytest.fixture
def analyzer(test_gazetteer):
    source = KnowledgeSource(
        name="Test source",
        url="https://example.com",
    )

    index = GeographicNameIndex(
        countries=[
            CountryProfile(
                country_code="BR",
                country_name="Brazil",
            )
        ],
        regions=[
            AdministrativeRegion(
                region_id="BR-1",
                country_code="BR",
                name="São Paulo",
                source=source,
            )
        ],
    )

    return GeographicTextAnalyzer(
        gazetteer=test_gazetteer,
        name_index=index,
    )


def test_populated_place_match(analyzer):
    result = analyzer.analyze([make_evidence("New Delhi")])

    assert result.total_matches == 1

    match = result.observations[0].matches[0]

    assert match.entity_type == "populated_place"
    assert match.places[0].name == "New Delhi"


def test_country_match(analyzer):
    result = analyzer.analyze([make_evidence("Brazil")])

    match = result.observations[0].matches[0]

    assert match.geographic_names[0].name == ("Brazil")


def test_mixed_entity_match(analyzer):
    result = analyzer.analyze([make_evidence("São Paulo")])

    match = result.observations[0].matches[0]

    assert match.entity_type == "mixed"
    assert len(match.places) == 1
    assert len(match.geographic_names) == 1


def test_ambiguity_preserved(analyzer):
    result = analyzer.analyze([make_evidence("Springfield")])

    match = result.observations[0].matches[0]

    assert match.is_ambiguous
    assert match.match_count == 2


def test_ui_text_excluded(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Brazil",
                classification="ui_text",
            )
        ]
    )

    assert result.observation_count == 0


def test_noise_excluded(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Brazil",
                classification="noise",
            )
        ]
    )

    assert result.observation_count == 0


def test_low_confidence_excluded(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Brazil",
                classification="low_confidence",
            )
        ]
    )

    assert result.observation_count == 0


def test_non_ocr_excluded(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Brazil",
                source="scene",
            )
        ]
    )

    assert result.observation_count == 0


def test_confidence_preserved(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Brazil",
                confidence=0.72,
            )
        ]
    )

    observation = result.observations[0]

    assert observation.ocr_confidence == 0.72
    assert observation.geographic_relevance == ("unassessed")


def test_original_evidence_index(analyzer):
    result = analyzer.analyze(
        [
            make_evidence(
                "Ignored",
                source="scene",
            ),
            make_evidence("Brazil"),
        ]
    )

    assert result.observations[0].evidence_index == 1


def test_unknown_text_preserved(analyzer):
    result = analyzer.analyze([make_evidence("Unknown xyz")])

    assert result.observation_count == 1
    assert result.matched_observation_count == 0


def test_multiple_matches(analyzer):
    result = analyzer.analyze([make_evidence("São Paulo Brazil")])

    assert result.total_matches == 2


def test_country_codes(analyzer):
    result = analyzer.analyze([make_evidence("São Paulo")])

    match = result.observations[0].matches[0]

    assert match.country_codes == ("BR",)


def test_empty_evidence(analyzer):
    result = analyzer.analyze([])

    assert result.observation_count == 0
    assert result.total_matches == 0
    assert result.execution_time_ms >= 0
