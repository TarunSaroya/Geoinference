import pytest

from src.analysis.text_script import (
    analyze_text_script,
    identify_character_script,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("London", "Latin"),
        ("São Paulo", "Latin"),
        ("भारत", "Devanagari"),
        ("กรุงเทพ", "Thai"),
        ("서울", "Hangul"),
        ("北京", "Han"),
        ("Москва", "Cyrillic"),
        ("القاهرة", "Arabic"),
        ("東京", "Han"),
        ("こんにちは", "Hiragana"),
        ("カタカナ", "Katakana"),
        ("Αθήνα", "Greek"),
        ("ירושלים", "Hebrew"),
        ("ঢাকা", "Bengali"),
        ("தமிழ்", "Tamil"),
    ],
)
def test_dominant_script(text, expected):
    result = analyze_text_script(text)

    assert result.dominant_script == expected
    assert result.letter_count > 0
    assert not result.is_mixed


@pytest.mark.parametrize(
    "text",
    [
        "",
        "12345",
        "12:30:45",
        "!!!",
        "   ",
        "2026-12-09",
    ],
)
def test_non_letter_text(text):
    result = analyze_text_script(text)

    assert result.letter_count == 0
    assert result.dominant_script is None
    assert result.distributions == ()


def test_mixed_script():
    result = analyze_text_script("INDIA भारत")

    assert result.is_mixed

    scripts = {item.script for item in result.distributions}

    assert scripts == {
        "Latin",
        "Devanagari",
    }


def test_distribution_sums_to_one():
    result = analyze_text_script("Paris 東京 서울")

    assert sum(item.fraction for item in result.distributions) == pytest.approx(1.0)


def test_punctuation_and_numbers_ignored():
    result = analyze_text_script("ABC-123!")

    assert result.letter_count == 3
    assert result.dominant_script == "Latin"


def test_combining_marks_not_counted_as_letters():
    result = analyze_text_script("e\u0301")

    assert result.letter_count == 1
    assert result.dominant_script == "Latin"


def test_invalid_character_length():
    with pytest.raises(ValueError):
        identify_character_script("AB")


def test_deterministic_distribution_order():
    result = analyze_text_script("AB東京")

    assert result.distributions[0].script == "Han"
    assert result.distributions[1].script == "Latin"
