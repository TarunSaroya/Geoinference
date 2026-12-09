import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.knowledge.candidate_attributes import (
    CandidateAttribute,
    CandidateAttributeProfile,
)
from src.knowledge.geographic_profile import KnowledgeSource
from src.reasoning.attribute_fusion import (
    AttributeFusionConfiguration,
    assess,
    contribute,
)
from src.reasoning.observation import (
    GeographicObservation,
    GeographicObservationSet,
    ObservationProvenance,
)

SOURCE = KnowledgeSource(
    name="Test attribute knowledge",
    url="https://example.com",
    version="test-v1",
)


def make_observation(
    index=0,
    confidence=0.9,
    script="Devanagari",
    letter_count=5,
    mixed=False,
    source="ocr",
    correlation_id=None,
):
    return GeographicObservation(
        observation_id=f"script:{index}",
        family="linguistic",
        feature_type="writing_script",
        value={
            "text": "नमस्ते",
            "dominant_script": script,
            "letter_count": letter_count,
            "is_mixed": mixed,
        },
        provenance=ObservationProvenance(
            source=source,
            extractor_result_index=0,
            evidence_indices=(index,),
            correlation_id=(correlation_id or f"ocr:{index}"),
        ),
        detection_confidence=confidence,
        confidence_status=("model_reported" if confidence is not None else "unknown"),
    )


def make_text_observation(
    text,
    index=0,
    confidence=0.9,
):
    return replace(
        make_observation(
            index=index,
            confidence=confidence,
        ),
        observation_id=f"text:{index}",
        family="text",
        feature_type="detected_text",
        value={
            "observation": text,
            "measurements": {},
        },
    )


def make_analysis(
    retained=(0,),
    excluded=(),
):
    return SimpleNamespace(
        linguistic_evidence=tuple(
            SimpleNamespace(
                evidence_index=index,
                retained_for_geographic_matching=True,
            )
            for index in retained
        )
        + tuple(
            SimpleNamespace(
                evidence_index=index,
                retained_for_geographic_matching=False,
            )
            for index in excluded
        ),
    )


def make_profile(
    scripts=("Devanagari", "Latin"),
    domains=(".in",),
    calling_codes=("+91",),
):
    attributes = []

    for name, values in (
        ("writing_scripts", scripts),
        ("internet_domains", domains),
        ("calling_codes", calling_codes),
    ):
        attributes.append(
            CandidateAttribute(
                name=name,
                values=values,
                status="partial" if values else "unknown",
                geographic_scope="country",
                sources=(SOURCE,) if values else (),
            )
        )

    return CandidateAttributeProfile(
        candidate_rank=1,
        country_code="IN",
        region_id=None,
        attributes=tuple(attributes),
    )


def make_clues(
    *observations,
    retained=(0,),
    config=None,
):
    return assess(
        GeographicObservationSet(
            observations=tuple(observations),
        ),
        make_analysis(retained=retained),
        config,
    )


def test_default_configuration():
    configuration = AttributeFusionConfiguration()

    assert configuration.enable_scripts
    assert configuration.enable_identifiers
    assert configuration.script_weight == 0.5


@pytest.mark.parametrize(
    "value",
    [-1.0, 1.1, float("nan"), float("inf")],
)
def test_invalid_confidence_threshold(value):
    with pytest.raises(ValueError):
        AttributeFusionConfiguration(
            minimum_ocr_confidence=value,
        )


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_weight(value):
    with pytest.raises(ValueError):
        AttributeFusionConfiguration(
            script_weight=value,
        )


def test_invalid_letter_count():
    with pytest.raises(ValueError):
        AttributeFusionConfiguration(
            minimum_script_letters=0,
        )


def test_script_observation_assessment():
    observation = make_observation()

    clues = make_clues(observation)

    assert len(clues) == 1
    assert clues[0].attribute == "writing_scripts"
    assert clues[0].value == "Devanagari"
    assert clues[0].reliability == pytest.approx(0.45)
    assert clues[0].observation.eligible_for_scoring


def test_original_observation_preserved():
    observation = make_observation()

    make_clues(observation)

    assert observation.status == "unassessed"
    assert observation.geographic_reliability is None


@pytest.mark.parametrize(
    "script",
    ["Latin", "Unknown", "Other", ""],
)
def test_uninformative_script_is_neutral(script):
    clues = make_clues(
        make_observation(script=script),
    )

    assert clues == ()


def test_mixed_script_is_neutral():
    clues = make_clues(
        make_observation(mixed=True),
    )

    assert clues == ()


def test_insufficient_letters():
    clues = make_clues(
        make_observation(letter_count=2),
    )

    assert clues == ()


def test_low_confidence():
    clues = make_clues(
        make_observation(confidence=0.2),
    )

    assert clues == ()


def test_unknown_confidence():
    clues = make_clues(
        make_observation(confidence=None),
    )

    assert clues == ()


def test_non_ocr_observation():
    clues = make_clues(
        make_observation(source="semantic_scene"),
    )

    assert clues == ()


def test_context_excluded_observation():
    clues = assess(
        GeographicObservationSet(
            observations=(make_observation(),),
        ),
        make_analysis(
            retained=(),
            excluded=(0,),
        ),
    )

    assert clues == ()


def test_rejected_observation():
    observation = replace(
        make_observation(),
        status="rejected",
        reason="Rejected by previous assessment",
    )

    assert make_clues(observation) == ()


def test_disabled_scripts():
    clues = make_clues(
        make_observation(),
        config=AttributeFusionConfiguration(
            enable_scripts=False,
        ),
    )

    assert clues == ()


def test_zero_script_reliability():
    clues = make_clues(
        make_observation(),
        config=AttributeFusionConfiguration(
            script_reliability_factor=0,
        ),
    )

    assert clues == ()


@pytest.mark.parametrize(
    "text",
    [
        "www.example.in",
        "https://example.in",
        "https://shop.example.in/contact",
        "WWW.EXAMPLE.IN",
        "www.example.co.in",
    ],
)
def test_domain_detection(text):
    clues = make_clues(
        make_text_observation(text),
    )

    assert len(clues) == 1
    assert clues[0].attribute == "internet_domains"
    assert clues[0].value == ".in"
    assert clues[0].reliability == pytest.approx(0.45)


@pytest.mark.parametrize(
    "text",
    [
        "example.in",
        "IN",
        "www.example.com",
        "www.example.international",
        "www.example.in.fake",
    ],
)
def test_unsupported_domain_text(text):
    clues = make_clues(
        make_text_observation(text),
    )

    assert clues == ()


@pytest.mark.parametrize(
    "text",
    [
        "Tel: +91 9876543210",
        "Phone +91 98765 43210",
        "Fax: +91 1234567890",
    ],
)
def test_calling_code_detection(text):
    clues = make_clues(
        make_text_observation(text),
    )

    assert len(clues) == 1
    assert clues[0].attribute == "calling_codes"
    assert clues[0].value == "+91"
    assert clues[0].reliability == pytest.approx(0.36)


@pytest.mark.parametrize(
    "text",
    [
        "+91",
        "+91 9876543210",
        "Price: +91 1234567890",
        "Tel: +91",
        "Tel: 9876543210",
    ],
)
def test_ambiguous_calling_code_text(text):
    clues = make_clues(
        make_text_observation(text),
    )

    assert clues == ()


def test_disabled_identifiers():
    clues = make_clues(
        make_text_observation("www.example.in"),
        config=AttributeFusionConfiguration(
            enable_identifiers=False,
        ),
    )

    assert clues == ()


def test_positive_script_compatibility():
    clues = make_clues(make_observation())

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert len(contributions) == 1

    contribution = contributions[0]

    assert contribution.applied
    assert contribution.compatibility == 1.0
    assert contribution.score_delta == pytest.approx(0.225)
    assert contribution.sources == (SOURCE,)


def test_nonmatching_script_is_neutral():
    clues = make_clues(make_observation())

    contributions = contribute(
        make_profile(scripts=("Latin",)),
        clues,
    )

    assert not contributions[0].applied
    assert contributions[0].compatibility == 0
    assert contributions[0].score_delta == 0


def test_unknown_script_knowledge_is_neutral():
    clues = make_clues(make_observation())

    contributions = contribute(
        make_profile(scripts=()),
        clues,
    )

    assert not contributions[0].applied
    assert contributions[0].score_delta == 0
    assert "Unknown" in contributions[0].reason


def test_missing_attribute_is_neutral():
    clues = make_clues(make_observation())

    profile = CandidateAttributeProfile(
        candidate_rank=1,
        country_code=None,
        region_id=None,
    )

    contributions = contribute(
        profile,
        clues,
    )

    assert contributions[0].score_delta == 0


def test_domain_compatibility():
    clues = make_clues(
        make_text_observation("www.example.in"),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert contributions[0].applied
    assert contributions[0].score_delta == pytest.approx(0.45)


def test_calling_code_compatibility():
    clues = make_clues(
        make_text_observation("Tel: +91 9876543210"),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert contributions[0].applied
    assert contributions[0].score_delta == pytest.approx(0.36)


def test_zero_strength():
    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
        strength=0,
    )

    assert not contributions[0].applied
    assert contributions[0].score_delta == 0


def test_strength_scaling():
    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
        strength=2,
    )

    assert contributions[0].score_delta == pytest.approx(0.45)


@pytest.mark.parametrize(
    "strength",
    [-1, float("nan"), float("inf")],
)
def test_invalid_strength(strength):
    with pytest.raises(ValueError):
        contribute(
            make_profile(),
            (),
            strength=strength,
        )


def test_zero_attribute_weight():
    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
        config=AttributeFusionConfiguration(
            script_weight=0,
        ),
    )

    assert not contributions[0].applied
    assert contributions[0].score_delta == 0


def test_repeated_script_not_counted_twice():
    clues = make_clues(
        make_observation(index=0),
        make_observation(index=1),
        retained=(0, 1),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert len(contributions) == 2
    assert sum(item.applied for item in contributions) == 1

    assert sum(item.score_delta for item in contributions) == pytest.approx(0.225)


def test_stronger_repeated_script_selected():
    clues = make_clues(
        make_observation(
            index=0,
            confidence=0.6,
        ),
        make_observation(
            index=1,
            confidence=0.9,
        ),
        retained=(0, 1),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    applied = [item for item in contributions if item.applied]

    assert len(applied) == 1
    assert applied[0].evidence_indices == (1,)


def test_same_ocr_fragment_not_counted_twice():
    clues = make_clues(
        make_observation(),
        make_text_observation("www.example.in"),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert len(contributions) == 2
    assert sum(item.applied for item in contributions) == 1


def test_shared_correlation_group():
    script = make_observation(
        index=0,
        correlation_id="shared",
    )

    domain = make_text_observation(
        "www.example.in",
        index=1,
    )

    domain = replace(
        domain,
        provenance=replace(
            domain.provenance,
            correlation_id="shared",
        ),
    )

    clues = make_clues(
        script,
        domain,
        retained=(0, 1),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert sum(item.applied for item in contributions) == 1


def test_existing_text_contribution_blocks_overlap():
    text_contribution = SimpleNamespace(
        applied=True,
        evidence_indices=(0,),
    )

    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
        text=(text_contribution,),
    )

    assert not contributions[0].applied
    assert contributions[0].score_delta == 0


def test_independent_attributes_can_contribute():
    clues = make_clues(
        make_observation(index=0),
        make_text_observation(
            "www.example.in",
            index=1,
        ),
        make_text_observation(
            "Tel: +91 9876543210",
            index=2,
        ),
        retained=(0, 1, 2),
    )

    contributions = contribute(
        make_profile(),
        clues,
    )

    assert sum(item.applied for item in contributions) == 3

    assert sum(item.score_delta for item in contributions) == pytest.approx(
        0.225 + 0.45 + 0.36
    )


def test_contribution_provenance():
    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
    )

    contribution = contributions[0]

    assert contribution.observation_id == "script:0"
    assert contribution.evidence_indices == (0,)
    assert contribution.correlation_id == "ocr:0"
    assert contribution.sources == (SOURCE,)


def test_contribution_serialization():
    contributions = contribute(
        make_profile(),
        make_clues(make_observation()),
    )

    payload = json.loads(
        json.dumps(
            asdict(contributions[0]),
            allow_nan=False,
        )
    )

    assert payload["attribute"] == "writing_scripts"
    assert payload["applied"] is True
    assert payload["score_delta"] == pytest.approx(0.225)


def test_deterministic_contributions():
    clues = make_clues(make_observation())

    profile = make_profile()

    assert contribute(profile, clues) == contribute(
        profile,
        clues,
    )


def test_empty_observations():
    assert make_clues() == ()


def test_empty_clues():
    assert contribute(make_profile(), ()) == ()
