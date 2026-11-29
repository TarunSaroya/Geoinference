import pytest

from src.knowledge.place_name_matcher import PlaceNameMatcher


def test_exact_phrase(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    matches = matcher.match("SAO PAULO")

    assert len(matches) == 1
    assert matches[0].matched_text == ("sao paulo")


def test_phrase_inside_text(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    matches = matcher.match("Welcome to New Delhi")

    assert len(matches) == 1
    assert matches[0].places[0].name == ("New Delhi")


def test_longest_phrase_preferred(
    test_gazetteer,
):
    matcher = PlaceNameMatcher(test_gazetteer)

    matches = matcher.match("New Delhi")

    assert len(matches) == 1
    assert matches[0].matched_text == ("new delhi")


def test_ambiguous_match(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    matches = matcher.match("Springfield")

    assert matches[0].is_ambiguous
    assert matches[0].match_count == 2


def test_truncated_match(test_gazetteer):
    matcher = PlaceNameMatcher(
        test_gazetteer,
        max_results=1,
    )

    matches = matcher.match("Springfield")

    assert matches[0].truncated
    assert matches[0].is_ambiguous


def test_multiple_places(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    matches = matcher.match("New Delhi and Sao Paulo")

    assert len(matches) == 2


def test_country_filter(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    assert (
        matcher.match(
            "São Paulo",
            country_code="IN",
        )
        == ()
    )


def test_no_match(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    assert matcher.match("Unknown text xyz") == ()


def test_empty_text(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    assert matcher.match("") == ()


def test_numeric_text(test_gazetteer):
    matcher = PlaceNameMatcher(test_gazetteer)

    assert matcher.match("123456") == ()


def test_token_limit(test_gazetteer):
    matcher = PlaceNameMatcher(
        test_gazetteer,
        max_tokens=2,
    )

    with pytest.raises(ValueError):
        matcher.match("one two three")
