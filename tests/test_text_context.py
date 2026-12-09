from dataclasses import asdict

import pytest

from src.analysis.geographic_text_analyzer import GeographicTextAnalyzer
from src.analysis.text_context import TextContextAnalyzer
from src.core.evidence import Evidence
from src.knowledge.geographic_name_index import GeographicNameIndex
from src.knowledge.geographic_text_evidence import (
    GeographicName,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace


def make_place(
    name: str = "Example City",
    ascii_name: str | None = None,
    alternate_names: tuple[str, ...] = (),
    geonames_id: int = 1,
) -> GeographicPlace:
    return GeographicPlace(
        geonames_id=geonames_id,
        name=name,
        ascii_name=ascii_name or name,
        latitude=20.0,
        longitude=30.0,
        country_code="EG",
        feature_class="P",
        feature_code="PPL",
        alternate_names=alternate_names,
    )


def make_match(
    text: str,
    places: tuple[GeographicPlace, ...],
    truncated: bool = False,
) -> GeographicTextMatch:
    return GeographicTextMatch(
        matched_text=text,
        entity_type="populated_place",
        places=places,
        truncated=truncated,
    )


def make_evidence(
    text: str,
    x: float = 100,
    y: float = 100,
    width: float = 100,
    height: float = 20,
    with_geometry: bool = True,
) -> Evidence:
    location = None

    if with_geometry:
        location = {
            "bounding_box": [
                [x, y],
                [x + width, y],
                [x + width, y + height],
                [x, y + height],
            ],
            "image_width": 1000,
            "image_height": 1000,
        }

    return Evidence(
        evidence_type="text",
        value=text,
        confidence=0.95,
        source="ocr",
        location=location,
        metadata={
            "classification": "possible_location_text",
        },
    )


class FakeGazetteer:
    def __init__(
        self,
        entries: dict[str, tuple[GeographicPlace, ...]],
    ) -> None:
        self.entries = entries

    def search(
        self,
        name: str,
        limit: int = 20,
    ) -> tuple[GeographicPlace, ...]:
        return self.entries.get(name, ())[:limit]


def make_analyzer(
    entries: dict[str, tuple[GeographicPlace, ...]],
) -> GeographicTextAnalyzer:
    return GeographicTextAnalyzer(
        gazetteer=FakeGazetteer(entries),
        name_index=GeographicNameIndex(),
    )


@pytest.mark.parametrize(
    "text",
    [
        "MIC OFF",
        "MIC ON",
        "MIC OFF /NU",
        "Microphone OFF",
        "DDPAI N3 Pro Front",
        "VIOFO A129 Rear",
        "BLACKVUE DR900 UHD",
        "DOPAI mola N3 Pro Front",
        "BLACKUUE DR9AS-ICH/UHD",
    ],
)
def test_camera_overlay_at_bottom(text):
    analyzer = TextContextAnalyzer()

    reason = analyzer.exclusion_reason(
        text,
        edge_band="bottom",
    )

    assert reason is not None
    assert "camera" in reason.casefold()


def test_camera_overlay_at_top():
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.exclusion_reason(
            "MIC OFF",
            edge_band="top",
        )
        is not None
    )


@pytest.mark.parametrize(
    "text",
    [
        "MIC OFF",
        "DDPAI N3 Pro Front",
        "BLACKVUE DR900 UHD",
    ],
)
def test_camera_rules_require_spatial_context(text):
    analyzer = TextContextAnalyzer()

    assert analyzer.exclusion_reason(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Front",
        "Pro",
        "Off",
        "India",
        "Capim Grosso",
        "Camera Shop",
        "N3",
        "Route A12",
        "4K",
        "VIOFO",
        "Welcome to Front",
    ],
)
def test_individual_words_not_excluded_as_overlays(text):
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.exclusion_reason(
            text,
            edge_band="bottom",
        )
        is None
    )


@pytest.mark.parametrize(
    "text",
    [
        "Since 1989",
        "EST. 1995",
        "Established 2001",
        "SHARED ZONE",
        "School Zone",
        "No Parking",
        "Private Property",
        "Keep Left",
        "Opening Hours",
    ],
)
def test_generic_non_location_phrases(text):
    analyzer = TextContextAnalyzer()

    reason = analyzer.exclusion_reason(text)

    assert reason is not None
    assert "generic" in reason.casefold()


@pytest.mark.parametrize(
    "text",
    [
        "Shared",
        "Zone",
        "Since",
        "School",
        "New Delhi",
        "Welcome to Delhi",
        "Delhi School Zone",
        "Paris No Parking",
    ],
)
def test_generic_rules_do_not_remove_partial_phrases(text):
    analyzer = TextContextAnalyzer()

    assert analyzer.exclusion_reason(text) is None


def test_top_edge_band():
    analyzer = TextContextAnalyzer()

    evidence = make_evidence(
        "Example",
        y=20,
    )

    assert analyzer.edge_band(evidence) == "top"


def test_bottom_edge_band():
    analyzer = TextContextAnalyzer()

    evidence = make_evidence(
        "Example",
        y=950,
    )

    assert analyzer.edge_band(evidence) == "bottom"


def test_middle_has_no_edge_band():
    analyzer = TextContextAnalyzer()

    evidence = make_evidence(
        "Example",
        y=500,
    )

    assert analyzer.edge_band(evidence) is None


def test_missing_geometry_has_no_edge_band():
    analyzer = TextContextAnalyzer()

    evidence = make_evidence(
        "Example",
        with_geometry=False,
    )

    assert analyzer.edge_band(evidence) is None


def test_invalid_image_dimensions():
    analyzer = TextContextAnalyzer()

    evidence = make_evidence("Example")

    evidence.location["image_height"] = 0

    assert analyzer.edge_band(evidence) is None


def test_embedded_alias_only_match_is_suppressed():
    analyzer = TextContextAnalyzer()

    place = make_place(
        name="Example City",
        alternate_names=("Pro",),
    )

    match = make_match("pro", (place,))

    reason = analyzer.alias_suppression_reason(
        "Professional Camera Pro",
        match,
    )

    assert reason is not None
    assert "alternate-name" in reason


def test_standalone_alias_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(
        alternate_names=("Example",),
    )

    match = make_match("example", (place,))

    assert (
        analyzer.alias_suppression_reason(
            "Example",
            match,
        )
        is None
    )


@pytest.mark.parametrize(
    "context",
    [
        "Welcome to Example",
        "City of Example",
        "Town of Example",
        "Towards Example",
    ],
)
def test_explicit_geographic_context_preserves_alias(context):
    analyzer = TextContextAnalyzer()

    place = make_place(
        alternate_names=("Example",),
    )

    match = make_match("example", (place,))

    assert (
        analyzer.alias_suppression_reason(
            context,
            match,
        )
        is None
    )


def test_primary_name_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(name="Example")

    match = make_match("example", (place,))

    assert (
        analyzer.alias_suppression_reason(
            "Visit Example Today",
            match,
        )
        is None
    )


def test_ascii_primary_name_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(
        name="München",
        ascii_name="Munchen",
    )

    match = make_match("munchen", (place,))

    assert (
        analyzer.alias_suppression_reason(
            "Visit Munchen Today",
            match,
        )
        is None
    )


def test_multiword_alias_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(
        alternate_names=("New Example",),
    )

    match = make_match(
        "new example",
        (place,),
    )

    assert (
        analyzer.alias_suppression_reason(
            "Visit New Example Today",
            match,
        )
        is None
    )


def test_truncated_alias_match_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(
        alternate_names=("Example",),
    )

    match = make_match(
        "example",
        (place,),
        truncated=True,
    )

    assert (
        analyzer.alias_suppression_reason(
            "Visit Example Today",
            match,
        )
        is None
    )


def test_primary_alternative_preserves_ambiguous_match():
    analyzer = TextContextAnalyzer()

    alias_place = make_place(
        name="Other City",
        alternate_names=("Example",),
        geonames_id=1,
    )

    primary_place = make_place(
        name="Example",
        geonames_id=2,
    )

    match = make_match(
        "example",
        (alias_place, primary_place),
    )

    assert (
        analyzer.alias_suppression_reason(
            "Visit Example Today",
            match,
        )
        is None
    )


def test_country_interpretation_is_preserved():
    analyzer = TextContextAnalyzer()

    place = make_place(
        alternate_names=("India",),
    )

    country = GeographicName(
        name="India",
        entity_type="country",
        country_code="IN",
        entity_id="IN",
        source="test",
    )

    match = GeographicTextMatch(
        matched_text="india",
        entity_type="mixed",
        places=(place,),
        geographic_names=(country,),
    )

    assert (
        analyzer.alias_suppression_reason(
            "Visit India Today",
            match,
        )
        is None
    )


def test_overlay_excluded_before_geographic_matching():
    place = make_place(
        name="Of",
        alternate_names=("Off",),
    )

    analyzer = make_analyzer({"off": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "MIC OFF",
                y=950,
            )
        ]
    )

    assert result.observation_count == 0
    assert result.excluded_observation_count == 1
    assert result.total_matches == 0

    assert "camera" in (result.excluded_observations[0].reason.casefold())


def test_generic_phrase_excluded_before_matching():
    place = make_place(name="Zone")

    analyzer = make_analyzer({"zone": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "SHARED ZONE",
                y=500,
            )
        ]
    )

    assert result.observation_count == 0
    assert result.excluded_observation_count == 1
    assert result.total_matches == 0


def test_suppressed_match_retained_in_observation():
    place = make_place(
        alternate_names=("Pro",),
    )

    analyzer = make_analyzer({"pro": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Camera Pro Edition",
                y=500,
            )
        ]
    )

    assert result.observation_count == 1
    assert result.total_matches == 0
    assert result.suppressed_match_count == 1
    assert result.raw_match_count == 1

    observation = result.observations[0]

    assert not observation.has_matches
    assert observation.suppressed_match_count == 1

    suppressed = observation.suppressed_matches[0]

    assert suppressed.match.matched_text == "pro"
    assert suppressed.match.places == (place,)
    assert suppressed.reason


def test_suppressed_match_serialized():
    place = make_place(
        alternate_names=("Pro",),
    )

    analyzer = make_analyzer({"pro": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Camera Pro Edition",
                y=500,
            )
        ]
    )

    serialized = asdict(result)

    observation = serialized["observations"][0]

    assert observation["matches"] == ()

    suppressed = observation["suppressed_matches"][0]

    assert suppressed["match"]["matched_text"] == "pro"
    assert suppressed["reason"]


def test_primary_location_survives_context_analysis():
    place = make_place(name="Capim Grosso")

    analyzer = make_analyzer({"capim grosso": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Capim Grosso",
                y=500,
            )
        ]
    )

    assert result.observation_count == 1
    assert result.total_matches == 1
    assert result.suppressed_match_count == 0
    assert result.excluded_observation_count == 0


def test_reconstructed_location_survives_context_analysis():
    place = make_place(name="Capim Grosso")

    analyzer = make_analyzer({"capim grosso": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Capim",
                x=100,
                y=500,
                width=60,
            ),
            make_evidence(
                "Grosso",
                x=165,
                y=500,
                width=70,
            ),
        ]
    )

    assert result.observation_count == 1
    assert result.reconstructed_observation_count == 1
    assert result.total_matches == 1

    observation = result.observations[0]

    assert observation.evidence_indices == (0, 1)
    assert observation.matches[0].matched_text == "capim grosso"


def test_reconstructed_overlay_excludes_both_fragments():
    place = make_place(
        name="Of",
        alternate_names=("Off",),
    )

    analyzer = make_analyzer({"off": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "MIC",
                x=100,
                y=950,
                width=40,
            ),
            make_evidence(
                "OFF",
                x=145,
                y=950,
                width=40,
            ),
        ]
    )

    assert result.observation_count == 0
    assert result.excluded_observation_count == 2

    assert {item.evidence_index for item in result.excluded_observations} == {0, 1}


def test_reconstructed_generic_phrase_excludes_fragments():
    place = make_place(name="Zone")

    analyzer = make_analyzer({"zone": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "SHARED",
                x=100,
                y=500,
                width=80,
            ),
            make_evidence(
                "ZONE",
                x=185,
                y=500,
                width=60,
            ),
        ]
    )

    assert result.observation_count == 0
    assert result.excluded_observation_count == 2


def test_group_context_survives_fragment_fallback():
    place = make_place(
        alternate_names=("Pro",),
    )

    analyzer = make_analyzer({"pro": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Camera",
                x=100,
                y=500,
                width=80,
            ),
            make_evidence(
                "Pro",
                x=185,
                y=500,
                width=40,
            ),
        ]
    )

    assert result.observation_count == 2
    assert result.total_matches == 0
    assert result.suppressed_match_count == 1

    observation = result.observations[1]

    assert observation.original_text == "Pro"
    assert observation.evidence_indices == (1,)
    assert observation.suppressed_match_count == 1


def test_standalone_primary_name_is_not_globally_blocked():
    place = make_place(name="Front")

    analyzer = make_analyzer({"front": (place,)})

    result = analyzer.analyze(
        [
            make_evidence(
                "Front",
                y=950,
            )
        ]
    )

    assert result.total_matches == 1
    assert result.excluded_observation_count == 0
