import pytest

from src.services.ocr_configuration import (
    OCRConfiguration,
    get_ocr_configuration,
    load_ocr_configuration,
)


def test_default_configuration():
    configuration = OCRConfiguration()

    assert configuration.profile == "baseline"
    assert configuration.languages == ("en",)
    assert configuration.preprocessing == "none"
    assert configuration.gpu


@pytest.mark.parametrize(
    ("profile", "languages", "preprocessing"),
    [
        ("baseline", ("en",), "none"),
        ("enhanced", ("en",), "clahe"),
        ("hindi", ("en", "hi"), "none"),
        ("thai", ("en", "th"), "none"),
        ("korean", ("en", "ko"), "none"),
    ],
)
def test_profiles(
    profile,
    languages,
    preprocessing,
):
    configuration = get_ocr_configuration(profile)

    assert configuration.profile == profile
    assert configuration.languages == languages
    assert configuration.preprocessing == preprocessing


def test_unknown_profile():
    with pytest.raises(ValueError):
        get_ocr_configuration("invalid")


def test_normalized_profile():
    assert get_ocr_configuration(" HINDI ").profile == "hindi"


def test_environment_default(monkeypatch):
    monkeypatch.delenv(
        "GEOINFERENCE_OCR_PROFILE",
        raising=False,
    )

    assert load_ocr_configuration().profile == "baseline"


def test_environment_override(monkeypatch):
    monkeypatch.setenv(
        "GEOINFERENCE_OCR_PROFILE",
        "thai",
    )

    assert load_ocr_configuration().languages == ("en", "th")


def test_empty_languages():
    with pytest.raises(ValueError):
        OCRConfiguration(languages=())


def test_duplicate_languages():
    with pytest.raises(ValueError):
        OCRConfiguration(languages=("en", "en"))


def test_invalid_preprocessing():
    with pytest.raises(ValueError):
        OCRConfiguration(preprocessing="invalid")
