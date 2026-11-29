import json

import pytest

from src.knowledge.country_importer import (
    CountryKnowledgeImporter,
)
from src.knowledge.knowledge_repository import (
    KnowledgeRepository,
)


@pytest.fixture
def country_record():
    return {
        "cca2": "IN",
        "cca3": "IND",
        "name": {
            "common": "India",
            "official": "Republic of India",
        },
        "languages": {
            "eng": "English",
            "hin": "Hindi",
        },
        "currencies": {
            "INR": {
                "name": "Indian rupee",
                "symbol": "₹",
            }
        },
        "idd": {
            "root": "+9",
            "suffixes": ["1"],
        },
        "tld": [".in"],
        "region": "Asia",
        "subregion": "Southern Asia",
        "capital": ["New Delhi"],
        "landlocked": False,
    }


@pytest.fixture
def importer(tmp_path, country_record):
    path = tmp_path / "countries.json"

    path.write_text(
        json.dumps([country_record]),
        encoding="utf-8",
    )

    return CountryKnowledgeImporter(path)


def test_load_profiles(importer):
    profiles = importer.load_profiles()

    assert len(profiles) == 1
    assert profiles[0].country_code == "IN"


def test_language_attribute(importer):
    profile = importer.load_profiles()[0]

    attribute = profile.get_attribute("languages")

    assert attribute is not None
    assert attribute.value["hin"] == "Hindi"


def test_calling_code(importer):
    profile = importer.load_profiles()[0]

    attribute = profile.get_attribute("calling_codes")

    assert attribute is not None
    assert attribute.value == ["+91"]


def test_missing_attribute(importer):
    profile = importer.load_profiles()[0]

    assert profile.get_attribute("driving_side") is None


def test_false_boolean_preserved(importer):
    profile = importer.load_profiles()[0]

    attribute = profile.get_attribute("landlocked")

    assert attribute is not None
    assert attribute.value is False


def test_source_fingerprint(importer):
    assert importer.source.version is not None
    assert importer.source.version.startswith("sha256:")

    assert len(importer.source.version) == 71


def test_export_and_reload(importer, tmp_path):
    output = tmp_path / "profiles"

    count = importer.export(output)

    repository = KnowledgeRepository.from_directory(output)

    assert count == 1
    assert repository.country_count == 1

    assert repository.get_country("IN") == importer.load_profiles()[0]


def test_duplicate_country(tmp_path, country_record):
    path = tmp_path / "countries.json"

    path.write_text(
        json.dumps([country_record, country_record]),
        encoding="utf-8",
    )

    importer = CountryKnowledgeImporter(path)

    with pytest.raises(ValueError):
        importer.load_profiles()


def test_invalid_dataset(tmp_path):
    path = tmp_path / "countries.json"

    path.write_text(
        json.dumps({"status": 200}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        CountryKnowledgeImporter(path)


def test_empty_dataset(tmp_path):
    path = tmp_path / "countries.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError):
        CountryKnowledgeImporter(path)


def test_unexpected_existing_profile(importer, tmp_path):
    output = tmp_path / "profiles"
    output.mkdir()

    (output / "XX.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        importer.export(output)
