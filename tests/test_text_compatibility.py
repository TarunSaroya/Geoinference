import pytest

from src.core.geographic_candidate import GeographicCandidate
from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.candidate_enricher import EnrichedCandidate
from src.knowledge.geographic_profile import (
    GeographicLocation,
    GeographicProfile,
    KnowledgeSource,
)
from src.knowledge.geographic_text_evidence import (
    GeographicName,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.relevance import EvidenceRelevanceEvaluator
from src.reasoning.text_compatibility import TextCompatibilityEvaluator


def make_candidate(
    latitude=10.0,
    longitude=20.0,
    country_code="AA",
    region=None,
):
    return EnrichedCandidate(
        candidate=GeographicCandidate(
            latitude=latitude,
            longitude=longitude,
            score=0.5,
            rank=1,
            source="test",
        ),
        profile=GeographicProfile(
            location=GeographicLocation(
                latitude=latitude,
                longitude=longitude,
                country_code=country_code,
                country_name=("Example Country" if country_code else None),
            )
        ),
        administrative_region=region,
    )


def make_place(
    geonames_id=1,
    name="Example City",
    latitude=10.0,
    longitude=20.0,
    country_code="AA",
):
    return GeographicPlace(
        geonames_id=geonames_id,
        name=name,
        ascii_name=name,
        latitude=latitude,
        longitude=longitude,
        country_code=country_code,
        feature_class="P",
        feature_code="PPL",
        admin1_code="01",
    )


def make_observation(
    match,
    confidence=0.9,
    classification="possible_location_text",
):
    return GeographicTextEvidence(
        evidence_index=3,
        original_text=match.matched_text,
        ocr_confidence=confidence,
        matches=(match,),
        classification=classification,
        source_evidence_indices=(3, 4),
    )


def make_place_match(
    places=None,
    text="example city",
    truncated=False,
):
    return GeographicTextMatch(
        matched_text=text,
        entity_type="populated_place",
        places=((make_place(),) if places is None else tuple(places)),
        truncated=truncated,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"locality_decay_km": 0},
        {"locality_weight": -1},
        {"country_weight": float("inf")},
        {"ambiguity_exponent": -1},
        {"primary_name_factor": 1.5},
        {"minimum_reliability": -0.1},
        {"score_epsilon": 0},
        {"score_epsilon": 1},
    ],
)
def test_invalid_configuration(parameters):
    with pytest.raises(ValueError):
        ReasoningConfiguration(**parameters)


def test_default_configuration():
    configuration = ReasoningConfiguration()

    assert configuration.locality_decay_km == 100.0


def test_primary_name_reliability():
    match = make_place_match()
    observation = make_observation(match)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert result.accepted
    assert result.reliability == pytest.approx(0.9)


def test_alternate_name_reliability():
    match = make_place_match(text="alternate city")
    observation = make_observation(match)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert result.name_factor == 0.35
    assert result.reliability == pytest.approx(0.9 * 0.35)


def test_single_word_adjustment():
    match = make_place_match(text="example")
    observation = make_observation(match)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example",),
    )

    assert result.phrase_factor == 0.5
    assert result.reliability == pytest.approx(0.45)


def test_ambiguity_adjustment():
    match = make_place_match(
        places=[
            make_place(geonames_id=1),
            make_place(geonames_id=2),
        ]
    )

    observation = make_observation(match)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert result.ambiguity_factor == pytest.approx(1 / (2**0.5))


def test_truncation_adjustment():
    match = make_place_match(truncated=True)
    observation = make_observation(match)

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert result.truncation_factor == 0.25


def test_low_reliability_rejected():
    match = make_place_match()
    observation = make_observation(
        match,
        confidence=0.01,
    )

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert not result.accepted


def test_ui_observation_rejected():
    match = make_place_match()

    observation = make_observation(
        match,
        classification="ui_text",
    )

    result = EvidenceRelevanceEvaluator().evaluate(
        observation,
        match,
        ("Example City",),
    )

    assert not result.accepted


def test_exact_location_compatibility():
    candidate = make_candidate()
    match = make_place_match()

    result = TextCompatibilityEvaluator().evaluate(
        candidate,
        make_observation(match),
    )[0]

    best = result.best_alternative

    assert best is not None
    assert best.distance_km == pytest.approx(0)
    assert best.compatibility == pytest.approx(1)
    assert best.weighted_support == pytest.approx(3.6)


def test_distance_reduces_compatibility():
    match = make_place_match()
    observation = make_observation(match)

    evaluator = TextCompatibilityEvaluator()

    nearby = evaluator.evaluate(
        make_candidate(latitude=10.1),
        observation,
    )[0]

    distant = evaluator.evaluate(
        make_candidate(latitude=20.0),
        observation,
    )[0]

    assert nearby.weighted_support > distant.weighted_support


def test_evidence_indices_preserved():
    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        make_observation(make_place_match()),
    )[0]

    assert result.evidence_indices == (3, 4)
    assert result.best_alternative.evidence_indices == (3, 4)


def test_alternatives_are_not_summed():
    match = make_place_match(
        places=[
            make_place(geonames_id=1),
            make_place(
                geonames_id=2,
                latitude=30.0,
            ),
        ]
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        make_observation(match),
    )[0]

    assert len(result.alternatives) == 2

    assert result.best_alternative.entity_id == "1"

    assert result.weighted_support == max(
        item.weighted_support for item in result.alternatives
    )


def test_country_match():
    match = GeographicTextMatch(
        matched_text="example country",
        entity_type="geographic_name",
        geographic_names=(
            GeographicName(
                name="Example Country",
                entity_type="country",
                country_code="AA",
                entity_id="AA",
                source="test",
            ),
        ),
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        make_observation(match),
    )[0]

    assert result.best_alternative.country_matches is True
    assert result.best_alternative.compatibility == 1.0


def test_country_mismatch():
    match = GeographicTextMatch(
        matched_text="other country",
        entity_type="geographic_name",
        geographic_names=(
            GeographicName(
                name="Other Country",
                entity_type="country",
                country_code="BB",
                entity_id="BB",
                source="test",
            ),
        ),
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        make_observation(match),
    )[0]

    assert result.best_alternative.country_matches is False
    assert result.weighted_support == 0.0


def test_unknown_country():
    match = GeographicTextMatch(
        matched_text="example country",
        entity_type="geographic_name",
        geographic_names=(
            GeographicName(
                name="Example Country",
                entity_type="country",
                country_code="AA",
                entity_id="AA",
                source="test",
            ),
        ),
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(country_code=None),
        make_observation(match),
    )[0]

    assert result.best_alternative.country_matches is None
    assert result.weighted_support == 0.0


def test_administrative_match():
    region = AdministrativeRegion(
        region_id="AA-1",
        country_code="AA",
        name="Example Region",
        source=KnowledgeSource(
            name="Test",
            url="https://example.com",
        ),
        geonames_admin_code="AA.01",
    )

    match = GeographicTextMatch(
        matched_text="example region",
        entity_type="geographic_name",
        geographic_names=(
            GeographicName(
                name="Example Region",
                entity_type="administrative_region",
                country_code="AA",
                entity_id="AA-1",
                source="test",
                administrative_code="AA.01",
            ),
        ),
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(region=region),
        make_observation(match),
    )[0]

    assert result.best_alternative.administrative_matches is True

    assert result.best_alternative.compatibility == 1.0


def test_unknown_administrative_region():
    match = GeographicTextMatch(
        matched_text="example region",
        entity_type="geographic_name",
        geographic_names=(
            GeographicName(
                name="Example Region",
                entity_type="administrative_region",
                country_code="AA",
                entity_id="AA-1",
                source="test",
            ),
        ),
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        make_observation(match),
    )[0]

    assert result.best_alternative.administrative_matches is None

    assert result.weighted_support == 0.0


def test_rejected_evidence_provides_no_support():
    match = make_place_match()

    observation = make_observation(
        match,
        confidence=0.001,
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        observation,
    )[0]

    assert result.weighted_support == 0.0


def test_empty_matches():
    observation = GeographicTextEvidence(
        evidence_index=0,
        original_text="Unknown",
        ocr_confidence=0.9,
        matches=(),
        classification="possible_location_text",
    )

    result = TextCompatibilityEvaluator().evaluate(
        make_candidate(),
        observation,
    )

    assert result == ()
