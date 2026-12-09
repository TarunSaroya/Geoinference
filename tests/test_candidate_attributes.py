import json
from dataclasses import asdict

import pytest

from src.core.geographic_candidate import GeographicCandidate
from src.knowledge.administrative_region import AdministrativeRegion
from src.knowledge.candidate_attributes import (
    CandidateAttribute,
    CandidateAttributeBuilder,
    CandidateAttributeProfile,
)
from src.knowledge.candidate_enricher import EnrichedCandidate
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    GeographicLocation,
    GeographicProfile,
    KnowledgeSource,
)
from src.knowledge.language_scripts import (
    LanguageScriptAssociation,
    get_language_scripts,
    normalize_language_code,
)

SOURCE = KnowledgeSource(
    name="Test geographic knowledge",
    url="https://example.com",
    version="test-v1",
)


def make_attribute(name, value):
    return GeographicAttribute(
        name=name,
        value=value,
        source=SOURCE,
        geographic_scope="country",
    )


def make_candidate(
    attributes=(),
    country_code="IN",
    rank=1,
    region=None,
):
    return EnrichedCandidate(
        candidate=GeographicCandidate(
            latitude=28.61,
            longitude=77.20,
            score=0.5,
            rank=rank,
            source="test",
        ),
        profile=GeographicProfile(
            location=GeographicLocation(
                latitude=28.61,
                longitude=77.20,
                country_code=country_code,
            ),
            attributes=tuple(attributes),
        ),
        administrative_region=region,
    )


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("eng", ("Latin",)),
        ("hin", ("Devanagari",)),
        ("tam", ("Tamil",)),
        ("rus", ("Cyrillic",)),
        ("ara", ("Arabic",)),
        ("tha", ("Thai",)),
        ("jpn", ("Han", "Hiragana", "Katakana")),
        ("kor", ("Hangul", "Han")),
        ("pan", ("Gurmukhi", "Arabic")),
        ("srp", ("Cyrillic", "Latin")),
    ],
)
def test_language_script_mapping(code, expected):
    association = get_language_scripts(code)

    assert association is not None
    assert association.scripts == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (" ENG ", "eng"),
        ("fre", "fra"),
        ("ger", "deu"),
        ("chi", "zho"),
        ("gre", "ell"),
    ],
)
def test_language_code_normalization(code, expected):
    assert normalize_language_code(code) == expected


def test_unknown_language():
    assert get_language_scripts("unknown") is None


def test_language_association_validation():
    with pytest.raises(ValueError):
        LanguageScriptAssociation(
            language_code="eng",
            scripts=("Latin", "Latin"),
        )


def test_indian_candidate_scripts():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {
                    "eng": "English",
                    "hin": "Hindi",
                    "tam": "Tamil",
                },
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    scripts = profile.get_attribute("writing_scripts")

    assert scripts is not None
    assert scripts.values == (
        "Devanagari",
        "Latin",
        "Tamil",
    )
    assert scripts.status == "partial"
    assert len(scripts.sources) == 2


def test_japanese_candidate_scripts():
    candidate = make_candidate(
        country_code="JP",
        attributes=(
            make_attribute(
                "languages",
                {"jpn": "Japanese"},
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    scripts = profile.get_attribute("writing_scripts")

    assert scripts is not None
    assert scripts.values == (
        "Han",
        "Hiragana",
        "Katakana",
    )


def test_brazilian_candidate_scripts():
    candidate = make_candidate(
        country_code="BR",
        attributes=(
            make_attribute(
                "languages",
                {"por": "Portuguese"},
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    scripts = profile.get_attribute("writing_scripts")

    assert scripts is not None
    assert scripts.values == ("Latin",)


def test_language_aliases_are_deduplicated():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {
                    "fre": "French",
                    "fra": "French",
                },
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    languages = profile.get_attribute("language_codes")

    assert languages is not None
    assert languages.values == ("fra",)


def test_partially_mapped_languages():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {
                    "eng": "English",
                    "zzz": "Unknown",
                },
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    scripts = profile.get_attribute("writing_scripts")

    assert scripts is not None
    assert scripts.values == ("Latin",)
    assert scripts.status == "partial"
    assert any("zzz" in limitation for limitation in scripts.limitations)


def test_completely_unmapped_languages():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {"zzz": "Unknown"},
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    scripts = profile.get_attribute("writing_scripts")

    assert scripts is not None
    assert scripts.status == "unknown"
    assert scripts.values == ()


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "English",
        {},
    ],
)
def test_invalid_language_knowledge(value):
    candidate = make_candidate(
        attributes=(make_attribute("languages", value),),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    languages = profile.get_attribute("language_codes")
    scripts = profile.get_attribute("writing_scripts")

    assert languages is not None
    assert scripts is not None
    assert languages.status == "unknown"
    assert scripts.status == "unknown"


def test_missing_country_knowledge():
    profile = CandidateAttributeBuilder().build(make_candidate())

    assert profile.known_attribute_count == 0
    assert profile.unknown_attribute_count == 5


def test_unresolved_candidate():
    profile = CandidateAttributeBuilder().build(make_candidate(country_code=None))

    assert profile.country_code is None
    assert profile.known_attribute_count == 0


def test_calling_codes():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "calling_codes",
                ["+91", "+91"],
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    attribute = profile.get_attribute("calling_codes")

    assert attribute is not None
    assert attribute.values == ("+91",)
    assert attribute.sources == (SOURCE,)


def test_internet_domains():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "internet_domains",
                [".in"],
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    attribute = profile.get_attribute("internet_domains")

    assert attribute is not None
    assert attribute.values == (".in",)


def test_missing_driving_side_is_unknown():
    profile = CandidateAttributeBuilder().build(make_candidate())

    attribute = profile.get_attribute("driving_side")

    assert attribute is not None
    assert attribute.status == "unknown"
    assert attribute.values == ()


@pytest.mark.parametrize("value", ["left", "right"])
def test_sourced_driving_side(value):
    candidate = make_candidate(
        attributes=(make_attribute("driving_side", value),),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    attribute = profile.get_attribute("driving_side")

    assert attribute is not None
    assert attribute.values == (value,)
    assert attribute.status == "available"
    assert attribute.sources == (SOURCE,)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "unknown",
        "both",
        ["left"],
    ],
)
def test_invalid_driving_side(value):
    candidate = make_candidate(
        attributes=(make_attribute("driving_side", value),),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    attribute = profile.get_attribute("driving_side")

    assert attribute is not None
    assert attribute.status == "unknown"


def test_region_identifier_preserved():
    region = AdministrativeRegion(
        region_id="test-region",
        country_code="IN",
        name="Test region",
        source=SOURCE,
    )

    candidate = make_candidate(region=region)

    profile = CandidateAttributeBuilder().build(candidate)

    assert profile.region_id == "test-region"


def test_candidate_rank_preserved():
    profile = CandidateAttributeBuilder().build(make_candidate(rank=7))

    assert profile.candidate_rank == 7


def test_candidate_is_not_modified():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {"eng": "English"},
            ),
        ),
    )

    before = asdict(candidate)

    CandidateAttributeBuilder().build(candidate)

    assert asdict(candidate) == before


def test_build_many_preserves_order():
    candidates = (
        make_candidate(rank=2),
        make_candidate(rank=1),
    )

    profiles = CandidateAttributeBuilder().build_many(candidates)

    assert tuple(profile.candidate_rank for profile in profiles) == (2, 1)


def test_build_many_rejects_duplicate_ranks():
    candidates = (
        make_candidate(rank=1),
        make_candidate(rank=1),
    )

    with pytest.raises(ValueError):
        CandidateAttributeBuilder().build_many(candidates)


def test_build_many_empty():
    assert CandidateAttributeBuilder().build_many(()) == ()


def test_serialization():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {"eng": "English"},
            ),
        ),
    )

    profile = CandidateAttributeBuilder().build(candidate)

    payload = json.loads(
        json.dumps(
            asdict(profile),
            allow_nan=False,
        )
    )

    assert payload["candidate_rank"] == 1
    assert payload["country_code"] == "IN"


def test_deterministic_output():
    candidate = make_candidate(
        attributes=(
            make_attribute(
                "languages",
                {"eng": "English", "hin": "Hindi"},
            ),
        ),
    )

    builder = CandidateAttributeBuilder()

    assert builder.build(candidate) == builder.build(candidate)


def test_unknown_attribute_cannot_have_values():
    with pytest.raises(ValueError):
        CandidateAttribute(
            name="test",
            values=("value",),
            status="unknown",
            geographic_scope="country",
        )


def test_known_attribute_requires_source():
    with pytest.raises(ValueError):
        CandidateAttribute(
            name="test",
            values=("value",),
            status="available",
            geographic_scope="country",
        )


def test_known_attribute_requires_values():
    with pytest.raises(ValueError):
        CandidateAttribute(
            name="test",
            values=(),
            status="available",
            geographic_scope="country",
            sources=(SOURCE,),
        )


def test_duplicate_attribute_values():
    with pytest.raises(ValueError):
        CandidateAttribute(
            name="test",
            values=("value", "value"),
            status="available",
            geographic_scope="country",
            sources=(SOURCE,),
        )


def test_duplicate_profile_attributes():
    attribute = CandidateAttribute(
        name="test",
        values=(),
        status="unknown",
        geographic_scope="country",
    )

    with pytest.raises(ValueError):
        CandidateAttributeProfile(
            candidate_rank=1,
            country_code="IN",
            region_id=None,
            attributes=(attribute, attribute),
        )


def test_invalid_candidate_rank():
    with pytest.raises(ValueError):
        CandidateAttributeProfile(
            candidate_rank=0,
            country_code="IN",
            region_id=None,
        )


def test_missing_attribute_lookup():
    profile = CandidateAttributeBuilder().build(make_candidate())

    assert profile.get_attribute("nonexistent") is None
