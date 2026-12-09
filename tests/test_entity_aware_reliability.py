from unittest.mock import Mock

import pytest

from src.knowledge.geographic_text_evidence import (
    GeographicName,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.reasoning.configuration import (
    ReasoningConfiguration,
)
from src.reasoning.relevance import (
    EvidenceRelevanceEvaluator,
)


def make_observation(
    confidence=0.2,
    text="Example",
    classification="possible_location_text",
    truncated=False,
):
    match = GeographicTextMatch(
        matched_text=text,
        entity_type="mixed",
        places=(Mock(), Mock(), Mock()),
        geographic_names=(
            GeographicName(
                name=text,
                entity_type="country",
                country_code="IN",
                entity_id="example",
                source="test",
            ),
        ),
        truncated=truncated,
    )

    observation = GeographicTextEvidence(
        evidence_index=0,
        original_text=text,
        ocr_confidence=confidence,
        matches=(match,),
        classification=classification,
    )

    return observation, match


@pytest.mark.parametrize(
    ("entity_type", "factor", "expected"),
    [
        ("populated_place", 0.50, 0.05),
        ("administrative_region", 0.75, 0.075),
        ("country", 1.0, 0.1),
        (None, 0.50, 0.05),
    ],
)
def test_entity_specific_phrase_factor(
    entity_type,
    factor,
    expected,
):
    observation, match = make_observation()

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type=entity_type,
    )

    assert result.phrase_factor == factor
    assert result.reliability == pytest.approx(expected)


def test_legacy_behavior_can_be_restored():
    observation, match = make_observation()

    configuration = ReasoningConfiguration(enable_entity_aware_reliability=False)

    result = EvidenceRelevanceEvaluator(configuration).evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type="country",
    )

    assert result.phrase_factor == 0.5
    assert result.reliability == pytest.approx(0.05)


def test_country_alias_not_automatically_boosted():
    observation, match = make_observation()

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Different Name",),
        entity_type="country",
    )

    assert result.phrase_factor == 0.5
    assert result.name_factor == 0.35


def test_multiword_match_unchanged():
    observation, match = make_observation(text="Example Region")

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example Region",),
        entity_type="administrative_region",
    )

    assert result.phrase_factor == 1.0


def test_ambiguity_penalty_preserved():
    observation, match = make_observation()

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type="country",
    )

    assert result.ambiguity_factor == 0.5


def test_truncation_penalty_preserved():
    observation, match = make_observation(truncated=True)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type="country",
    )

    assert result.truncation_factor == 0.25
    assert result.reliability == pytest.approx(0.025)
    assert not result.accepted


def test_ineligible_observation_remains_rejected():
    observation, match = make_observation(
        confidence=1.0,
        classification="noise",
    )

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type="country",
    )

    assert not result.accepted


def test_entity_type_recorded():
    observation, match = make_observation()

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        primary_names=("Example",),
        entity_type="country",
    )

    assert result.entity_type == "country"
    assert "Entity-aware phrase factor" in result.reason


@pytest.mark.parametrize(
    "parameters",
    [
        {"country_single_word_factor": -0.1},
        {"country_single_word_factor": 1.1},
        {"administrative_single_word_factor": -0.1},
        {"administrative_single_word_factor": 1.1},
        {"country_single_word_factor": float("nan")},
        {"enable_entity_aware_reliability": "yes"},
    ],
)
def test_invalid_configuration(parameters):
    with pytest.raises(ValueError):
        ReasoningConfiguration(**parameters)
