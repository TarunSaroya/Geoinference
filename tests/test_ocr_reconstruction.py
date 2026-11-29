import pytest

from src.analysis.geographic_text_analyzer import (
    GeographicTextAnalyzer,
)
from src.analysis.interface_filter import InterfaceFilter
from src.analysis.text_analyzer import TextAnalyzer
from src.analysis.text_geometry import TextBounds
from src.analysis.text_grouper import TextGrouper
from src.core.evidence import Evidence
from src.knowledge.geographic_name_index import GeographicNameIndex


def make_text(
    text,
    left=100,
    top=100,
    width=40,
    height=20,
    confidence=0.90,
):
    evidence = Evidence(
        evidence_type="text",
        value=text,
        confidence=confidence,
        source="ocr",
        location={
            "bounding_box": [
                [left, top],
                [left + width, top],
                [left + width, top + height],
                [left, top + height],
            ],
            "image_width": 1280,
            "image_height": 800,
        },
    )

    return TextAnalyzer().analyze(evidence)


def test_bounds_dimensions():
    bounds = TextBounds(10, 20, 50, 40)

    assert bounds.width == 40
    assert bounds.height == 20
    assert bounds.center_x == 30
    assert bounds.center_y == 30


def test_bounds_invalid_width():
    with pytest.raises(ValueError):
        TextBounds(10, 20, 10, 40)


def test_bounds_invalid_height():
    with pytest.raises(ValueError):
        TextBounds(10, 20, 50, 20)


def test_bounds_missing_location():
    assert TextBounds.from_location(None) is None


def test_bounds_malformed_location():
    assert TextBounds.from_location({"bounding_box": [[10, 20]]}) is None


def test_bounds_nonfinite_coordinates():
    with pytest.raises(ValueError):
        TextBounds(0, 0, float("inf"), 20)


def test_bounds_from_evidence():
    evidence = make_text("Delhi")

    bounds = TextBounds.from_location(evidence.location)

    assert bounds == TextBounds(100, 100, 140, 120)


def test_vertical_overlap():
    first = TextBounds(10, 20, 50, 40)
    second = TextBounds(55, 25, 95, 45)

    assert first.vertical_overlap(second) == 0.75


def test_horizontal_gap():
    first = TextBounds(10, 20, 50, 40)
    second = TextBounds(55, 20, 95, 40)

    assert first.horizontal_gap(second) == 5


def test_bounds_union():
    first = TextBounds(10, 20, 50, 40)
    second = TextBounds(55, 25, 95, 45)

    assert first.union(second) == TextBounds(10, 20, 95, 45)


@pytest.mark.parametrize(
    "text",
    [
        "ROUND 5",
        "Termi ol Use",
        "Terms of Use",
        "02023 Google",
        "2023 Google",
        "Google 2023",
        "Map data 02023",
        "Place your pin",
    ],
)
def test_interface_text_classification(text):
    evidence = make_text(text)

    assert evidence.metadata["classification"] == "ui_text"


def test_continent_name_not_globally_rejected():
    evidence = make_text("AFRICA")

    assert evidence.metadata["classification"] == "possible_location_text"


def test_horizontal_fragments_grouped():
    evidence = [
        make_text("New", left=100),
        make_text("Delhi", left=145),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 1
    assert groups[0].text == "New Delhi"
    assert groups[0].evidence_indices == (0, 1)


def test_reading_order_independent_of_input_order():
    evidence = [
        make_text("Delhi", left=145),
        make_text("New", left=100),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert groups[0].text == "New Delhi"
    assert groups[0].evidence_indices == (1, 0)


def test_separate_lines_not_grouped():
    evidence = [
        make_text("New", top=100),
        make_text("Delhi", top=135),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 2


def test_distant_fragments_not_grouped():
    evidence = [
        make_text("New", left=100),
        make_text("Delhi", left=300),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 2


def test_large_height_difference_not_grouped():
    evidence = [
        make_text("New", left=100, height=10),
        make_text("Delhi", left=145, height=40),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 2


def test_duplicate_boxes_not_grouped():
    evidence = [
        make_text("Delhi"),
        make_text("Delhi"),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 2


def test_missing_geometry_preserved():
    evidence = make_text("Delhi")
    evidence.location = None

    groups = TextGrouper().group([(4, evidence)])

    assert len(groups) == 1
    assert groups[0].text == "Delhi"
    assert groups[0].evidence_indices == (4,)


def test_group_confidence_is_conservative():
    evidence = [
        make_text("New", left=100, confidence=0.40),
        make_text("Delhi", left=145, confidence=0.95),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert groups[0].confidence == 0.40


def test_grouping_preserves_original_evidence():
    evidence = [
        make_text("New", left=100),
        make_text("Delhi", left=145),
    ]

    TextGrouper().group(enumerate(evidence))

    assert evidence[0].value == "New"
    assert evidence[1].value == "Delhi"


def test_actual_sample_geometry():
    evidence = [
        make_text(
            "peixe",
            left=799,
            top=419,
            width=42,
            height=16,
            confidence=0.648,
        ),
        make_text(
            "Capim",
            left=767,
            top=449,
            width=42,
            height=14,
            confidence=0.254,
        ),
        make_text(
            "GROSSO",
            left=814,
            top=447,
            width=61,
            height=20,
            confidence=0.872,
        ),
    ]

    groups = TextGrouper().group(enumerate(evidence))

    assert len(groups) == 2
    assert groups[0].text == "peixe"
    assert groups[1].text == "Capim GROSSO"


def test_plain_image_not_spatially_filtered():
    evidence = [
        make_text(
            "AFRICA",
            left=1101,
            top=661,
        )
    ]

    assert InterfaceFilter().identify(evidence) == {}


def test_logo_alone_does_not_enable_minimap_filter():
    evidence = [
        make_text("GEOGUESSR", left=13, top=9),
        make_text("AFRICA", left=1101, top=661),
    ]

    excluded = InterfaceFilter().identify(evidence)

    assert 1 not in excluded


def test_contextual_minimap_filter():
    evidence = [
        make_text("GEOGUESSR", left=13, top=9),
        make_text(
            "Map data 2023",
            left=1091,
            top=721,
        ),
        make_text(
            "Place your pin",
            left=1069,
            top=757,
        ),
        make_text(
            "AFRICA",
            left=1101,
            top=661,
        ),
        make_text(
            "Delhi",
            left=700,
            top=450,
        ),
    ]

    excluded = InterfaceFilter().identify(evidence)

    assert 3 in excluded
    assert 4 not in excluded


def test_contextual_header_filter():
    evidence = [
        make_text("GEOGUESSR", left=13, top=9),
        make_text("ROUND", left=929, top=35),
        make_text("Unknown", left=519, top=17),
        make_text("Delhi", left=700, top=450),
    ]

    excluded = InterfaceFilter().identify(evidence)

    assert 2 in excluded
    assert 3 not in excluded


@pytest.fixture
def analyzer(test_gazetteer):
    return GeographicTextAnalyzer(
        gazetteer=test_gazetteer,
        name_index=GeographicNameIndex(),
    )


def test_reconstructed_geographic_match(analyzer):
    evidence = [
        make_text("New", left=100),
        make_text("Delhi", left=145),
    ]

    result = analyzer.analyze(evidence)

    assert result.observation_count == 1
    assert result.reconstructed_observation_count == 1

    observation = result.observations[0]

    assert observation.original_text == "New Delhi"
    assert observation.evidence_indices == (0, 1)
    assert observation.source_texts == ("New", "Delhi")
    assert observation.source_confidences == (0.90, 0.90)

    assert observation.matches[0].places[0].name == ("New Delhi")


def test_no_duplicate_fragment_matches(analyzer):
    evidence = [
        make_text("New", left=100),
        make_text("Delhi", left=145),
    ]

    result = analyzer.analyze(evidence)

    assert result.total_matches == 1


def test_unmatched_group_falls_back(analyzer):
    evidence = [
        make_text("Unknown", left=100),
        make_text("Delhi", left=145),
    ]

    result = analyzer.analyze(evidence)

    assert result.observation_count == 2
    assert result.reconstructed_observation_count == 0


def test_excluded_text_is_recorded(analyzer):
    evidence = [
        make_text("02023 Google"),
        make_text("Delhi", left=300),
    ]

    result = analyzer.analyze(evidence)

    assert result.excluded_observation_count == 1

    excluded = result.excluded_observations[0]

    assert excluded.evidence_index == 0
    assert excluded.original_text == "02023 Google"
    assert excluded.reason


def test_minimap_exclusion_reaches_analyzer(analyzer):
    evidence = [
        make_text("GEOGUESSR", left=13, top=9),
        make_text(
            "Map data 2023",
            left=1091,
            top=721,
        ),
        make_text(
            "Place your pin",
            left=1069,
            top=757,
        ),
        make_text(
            "AFRICA",
            left=1101,
            top=661,
        ),
        make_text(
            "Delhi",
            left=700,
            top=450,
        ),
    ]

    result = analyzer.analyze(evidence)

    assert result.observation_count == 1
    assert result.observations[0].original_text == "Delhi"
    assert result.excluded_observation_count == 4

    assert any(
        item.original_text == "AFRICA" and "minimap" in item.reason
        for item in result.excluded_observations
    )
