from unittest.mock import Mock

import pytest

from src.analysis.text_context import TextContextAnalyzer


def make_match(
    phrase="Paris",
    primary_name="Paris",
    geographic_names=(),
    truncated=False,
):
    place = Mock()
    place.name = primary_name
    place.ascii_name = primary_name

    match = Mock()
    match.matched_text = phrase
    match.places = (place,)
    match.geographic_names = geographic_names
    match.truncated = truncated

    return match


@pytest.mark.parametrize(
    "text",
    [
        "60 km/h",
        "42.5 km/h",
        "42,5 km/h",
        "25mph",
        "80 kph",
        "100 kmph",
        "37.2kmlh",
        "0 km/h",
        "120 KM/H",
    ],
)
@pytest.mark.parametrize("edge_band", ["top", "bottom"])
def test_speed_overlay_exclusion(text, edge_band):
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.exclusion_reason(
            text,
            edge_band,
        )
        == "Probable camera speed overlay."
    )


@pytest.mark.parametrize(
    "text",
    [
        "60 km/h",
        "25 mph",
        "42.5 km/h",
    ],
)
def test_speed_text_without_edge_context(text):
    analyzer = TextContextAnalyzer()

    assert analyzer.exclusion_reason(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Paris 60 km/h",
        "Highway 80",
        "Route 66",
        "60 km",
        "Paris",
        "1000 km/h",
    ],
)
def test_non_overlay_text_preserved(text):
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.exclusion_reason(
            text,
            "bottom",
        )
        is None
    )


@pytest.mark.parametrize(
    "suffix",
    [
        "fashion store",
        "clothing store",
        "jewelry store",
        "jewellery store",
        "gift shop",
        "coffee shop",
        "furniture store",
        "beauty salon",
        "travel agency",
        "car rental",
        "real estate agency",
        "insurance agency",
    ],
)
def test_commercial_context_suppression(suffix):
    analyzer = TextContextAnalyzer()

    match = make_match()

    reason = analyzer.alias_suppression_reason(
        f"Paris {suffix}",
        match,
    )

    assert reason is not None
    assert "commercial" in reason


@pytest.mark.parametrize(
    "text",
    [
        "Paris",
        "Welcome to Paris",
        "City of Paris",
        "Towards Paris",
        "Paris Central Station",
        "Paris Airport",
        "Paris Hospital",
        "Paris 25 km",
    ],
)
def test_primary_geographic_reference_preserved(text):
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.alias_suppression_reason(
            text,
            make_match(),
        )
        is None
    )


def test_commercial_context_normalization():
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.alias_suppression_reason(
            "PARIS   FASHION STORE!",
            make_match(),
        )
        is not None
    )


def test_multiword_commercial_name():
    analyzer = TextContextAnalyzer()

    match = make_match(
        phrase="New York",
        primary_name="New York",
    )

    assert (
        analyzer.alias_suppression_reason(
            "New York Fashion Store",
            match,
        )
        is not None
    )


def test_explicit_prefix_overrides_commercial_context():
    analyzer = TextContextAnalyzer()

    assert (
        analyzer.alias_suppression_reason(
            "Welcome to Paris Fashion Store",
            make_match(),
        )
        is None
    )


def test_geographic_name_interpretation_preserved():
    analyzer = TextContextAnalyzer()

    match = make_match(
        geographic_names=(Mock(),),
    )

    assert (
        analyzer.alias_suppression_reason(
            "Paris Fashion Store",
            match,
        )
        is None
    )


def test_truncated_interpretation_preserved():
    analyzer = TextContextAnalyzer()

    match = make_match(truncated=True)

    assert (
        analyzer.alias_suppression_reason(
            "Paris Fashion Store",
            match,
        )
        is None
    )


def test_alias_only_embedded_match_still_suppressed():
    analyzer = TextContextAnalyzer()

    match = make_match(
        phrase="Example",
        primary_name="Different Name",
    )

    reason = analyzer.alias_suppression_reason(
        "Example Other Text",
        match,
    )

    assert reason is not None
    assert "alternate-name" in reason


def test_standalone_alias_preserved():
    analyzer = TextContextAnalyzer()

    match = make_match(
        phrase="Example",
        primary_name="Different Name",
    )

    assert (
        analyzer.alias_suppression_reason(
            "Example",
            match,
        )
        is None
    )
