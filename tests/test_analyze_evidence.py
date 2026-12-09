from types import SimpleNamespace

import pytest

from scripts.analyze_evidence import (
    collect_interpretations,
    restore_configuration,
)
from src.reasoning.configuration import (
    ReasoningConfiguration,
)
from src.reasoning.relevance import (
    EvidenceRelevanceEvaluator,
)


def test_legacy_configuration_preserves_old_behavior():
    report = {
        "reasoning_configuration": {
            "minimum_reliability": 0.05,
            "single_word_factor": 0.5,
        }
    }

    configuration = restore_configuration(report)

    assert configuration.enable_entity_aware_reliability is False

    assert configuration.minimum_reliability == 0.05


@pytest.mark.parametrize(
    "enabled",
    [True, False],
)
def test_explicit_entity_aware_configuration_preserved(
    enabled,
):
    report = {
        "reasoning_configuration": {
            "enable_entity_aware_reliability": enabled,
            "country_single_word_factor": 0.9,
            "administrative_single_word_factor": 0.7,
        }
    }

    configuration = restore_configuration(report)

    assert configuration.enable_entity_aware_reliability is enabled

    assert configuration.country_single_word_factor == 0.9

    assert configuration.administrative_single_word_factor == 0.7


def test_configuration_restoration_does_not_mutate_report():
    parameters = {
        "minimum_reliability": 0.05,
    }

    report = {
        "reasoning_configuration": parameters,
    }

    restore_configuration(report)

    assert parameters == {
        "minimum_reliability": 0.05,
    }


def test_populated_place_interpretation():
    place = SimpleNamespace(
        name="India",
        ascii_name="India",
        country_code="GM",
    )

    match = SimpleNamespace(
        places=(place,),
        geographic_names=(),
    )

    interpretations = collect_interpretations(match)

    assert interpretations == [
        (
            "India",
            "GM",
            ("India", "India"),
            place,
            "populated_place",
        )
    ]


@pytest.mark.parametrize(
    "entity_type",
    [
        "country",
        "administrative_region",
    ],
)
def test_geographic_name_interpretation(entity_type):
    name = SimpleNamespace(
        name="India",
        country_code="IN",
        entity_type=entity_type,
    )

    match = SimpleNamespace(
        places=(),
        geographic_names=(name,),
    )

    interpretations = collect_interpretations(match)

    assert interpretations == [
        (
            "India",
            "IN",
            ("India",),
            None,
            entity_type,
        )
    ]


def test_mixed_interpretations_keep_individual_types():
    place = SimpleNamespace(
        name="India",
        ascii_name="India",
        country_code="GM",
    )

    country = SimpleNamespace(
        name="India",
        country_code="IN",
        entity_type="country",
    )

    match = SimpleNamespace(
        places=(place,),
        geographic_names=(country,),
    )

    interpretations = collect_interpretations(match)

    assert len(interpretations) == 2

    assert interpretations[0][-1] == "populated_place"

    assert interpretations[1][-1] == "country"


def test_empty_interpretations():
    match = SimpleNamespace(
        places=(),
        geographic_names=(),
    )

    assert collect_interpretations(match) == []


@pytest.mark.parametrize(
    ("enabled", "expected_reliability", "accepted"),
    [
        (True, 0.08517539234085733, True),
        (False, 0.042587696170428666, False),
    ],
)
def test_india_country_reliability_regression(
    enabled,
    expected_reliability,
    accepted,
):
    configuration = ReasoningConfiguration(
        enable_entity_aware_reliability=enabled,
    )

    evaluator = EvidenceRelevanceEvaluator(configuration)

    observation = SimpleNamespace(
        original_text="INdia",
        ocr_confidence=0.17035078468171466,
        classification="possible_location_text",
    )

    country = SimpleNamespace(
        name="India",
        country_code="IN",
        entity_type="country",
    )

    match = SimpleNamespace(
        matched_text="india",
        match_count=4,
        truncated=False,
        places=(),
        geographic_names=(country,),
    )

    interpretations = collect_interpretations(match)

    (
        _,
        _,
        primary_names,
        _,
        entity_type,
    ) = interpretations[0]

    reliability = evaluator.evaluate(
        observation,
        match,
        primary_names=primary_names,
        entity_type=entity_type,
    )

    assert reliability.reliability == pytest.approx(expected_reliability)

    assert reliability.accepted is accepted

    assert reliability.entity_type == "country"
