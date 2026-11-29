import pytest

from src.knowledge.text_normalizer import normalize_place_name


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("CAPIM GROSSO", "capim grosso"),
        ("São Paulo", "sao paulo"),
        ("Entre Ríos", "entre rios"),
        ("  New   Delhi  ", "new delhi"),
        ("New-Delhi", "new delhi"),
        ("जयपुर", "जयपुर"),
        ("東京", "東京"),
        ("", ""),
        ("!!!", ""),
        ("ＡＢＣ", "abc"),
        ("Straße", "strasse"),
    ],
)
def test_normalization(original, expected):
    assert normalize_place_name(original) == expected
