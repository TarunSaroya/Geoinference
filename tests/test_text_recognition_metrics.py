import pytest

from src.evaluation.text_recognition_metrics import (
    edit_distance,
    evaluate_transcription,
    normalize_transcription,
    summarize_recognition,
)


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        ("", "", 0),
        ("abc", "", 3),
        ("", "abc", 3),
        ("abc", "abc", 0),
        ("abc", "abd", 1),
        ("abc", "ab", 1),
        ("abc", "abcd", 1),
        ("kitten", "sitting", 3),
        ("भारत", "भारत", 0),
        ("서울", "서울", 0),
    ],
)
def test_edit_distance(reference, prediction, expected):
    assert edit_distance(reference, prediction) == expected


def test_word_edit_distance():
    assert (
        edit_distance(
            ["BAN", "PHAN", "FAH"],
            ["BAN", "THAN", "FAH"],
        )
        == 1
    )


def test_edit_distance_symmetry():
    assert edit_distance(
        "abcdef",
        "abc",
    ) == edit_distance("abc", "abcdef")


def test_whitespace_normalization():
    assert normalize_transcription("  CAPIM \t GROSSO \n") == "CAPIM GROSSO"


def test_case_preserved_by_default():
    assert normalize_transcription("India") == "India"


def test_case_insensitive_normalization():
    assert (
        normalize_transcription(
            "INDIA",
            case_sensitive=False,
        )
        == "india"
    )


def test_unicode_canonical_equivalence():
    assert normalize_transcription("Cafe\u0301") == "Café"


def test_accents_preserved():
    assert normalize_transcription("São Paulo") == "São Paulo"


def test_perfect_recognition():
    result = evaluate_transcription(
        "Capim Grosso",
        "Capim Grosso",
    )

    assert result.character_errors == 0
    assert result.word_errors == 0
    assert result.character_error_rate == 0.0
    assert result.word_error_rate == 0.0
    assert result.exact_match


def test_thailand_pilot_example():
    result = evaluate_transcription(
        "BAN PHAN FAH",
        "BAN THAN FAH",
    )

    assert result.character_errors == 1
    assert result.reference_character_count == 12
    assert result.word_errors == 1
    assert result.reference_word_count == 3

    assert result.character_error_rate == pytest.approx(1 / 12)

    assert result.word_error_rate == pytest.approx(1 / 3)
    assert not result.exact_match


def test_case_sensitive_recognition():
    result = evaluate_transcription("INDIA", "India")

    assert result.character_errors == 4
    assert not result.exact_match


def test_case_insensitive_recognition():
    result = evaluate_transcription(
        "INDIA",
        "India",
        case_sensitive=False,
    )

    assert result.exact_match
    assert result.character_errors == 0


def test_accent_error_is_counted():
    result = evaluate_transcription(
        "São",
        "Sao",
    )

    assert result.character_errors == 1


def test_punctuation_error_is_counted():
    result = evaluate_transcription(
        "STOP!",
        "STOP",
    )

    assert result.character_errors == 1


def test_empty_prediction():
    result = evaluate_transcription(
        "INDIA",
        "",
    )

    assert result.character_error_rate == 1.0
    assert result.word_error_rate == 1.0


def test_empty_reference():
    result = evaluate_transcription(
        "",
        "INDIA",
    )

    assert result.character_errors == 5
    assert result.word_errors == 1
    assert result.character_error_rate is None
    assert result.word_error_rate is None
    assert not result.exact_match


def test_both_empty():
    result = evaluate_transcription("", "")

    assert result.exact_match
    assert result.character_error_rate is None
    assert result.word_error_rate is None


def test_error_rate_can_exceed_one():
    result = evaluate_transcription(
        "A",
        "ABCD",
    )

    assert result.character_error_rate == 3.0


def test_multilingual_recognition():
    result = evaluate_transcription(
        "भारत सरकार",
        "भारत सरकार",
    )

    assert result.exact_match
    assert result.character_errors == 0


def test_empty_summary():
    summary = summarize_recognition([])

    assert summary.sample_count == 0
    assert summary.character_error_rate is None
    assert summary.word_error_rate is None
    assert summary.exact_match_accuracy is None


def test_micro_averaged_character_error_rate():
    results = [
        evaluate_transcription("A", "B"),
        evaluate_transcription(
            "ABCDEFGHI",
            "ABCDEFGHI",
        ),
    ]

    summary = summarize_recognition(results)

    assert summary.sample_count == 2
    assert summary.character_errors == 1
    assert summary.reference_character_count == 10
    assert summary.character_error_rate == 0.1
    assert summary.exact_match_accuracy == 0.5


def test_micro_averaged_word_error_rate():
    results = [
        evaluate_transcription("ONE", "TWO"),
        evaluate_transcription(
            "ONE TWO THREE",
            "ONE TWO THREE",
        ),
    ]

    summary = summarize_recognition(results)

    assert summary.word_errors == 1
    assert summary.reference_word_count == 4
    assert summary.word_error_rate == 0.25
