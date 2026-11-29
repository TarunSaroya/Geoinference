import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.knowledge.country_profile import CountryProfile
from src.knowledge.geographic_profile import (
    GeographicAttribute,
    KnowledgeSource,
)


class CountryKnowledgeImporter:
    SOURCE_NAME = "mledoze/countries"
    SOURCE_URL = "https://github.com/mledoze/countries"

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path)

        raw = self.source_path.read_bytes()

        self.source = KnowledgeSource(
            name=self.SOURCE_NAME,
            url=self.SOURCE_URL,
            version=f"sha256:{hashlib.sha256(raw).hexdigest()}",
        )

        self._records = json.loads(raw)

        if not isinstance(self._records, list):
            raise ValueError("Country dataset must contain a JSON list")

        if not self._records:
            raise ValueError("Country dataset is empty")

    @staticmethod
    def _calling_codes(
        record: dict[str, Any],
    ) -> list[str]:
        idd = record.get("idd") or {}

        root = idd.get("root", "")
        suffixes = idd.get("suffixes") or []

        if not root:
            return []

        if not suffixes:
            return [root]

        return sorted({f"{root}{suffix}" for suffix in suffixes})

    @staticmethod
    def _country_names(
        record: dict[str, Any],
    ) -> list[str]:
        name = record["name"]

        names = {
            name["common"],
            name.get("official", ""),
        }

        for native in (name.get("native") or {}).values():
            names.add(native.get("common", ""))
            names.add(native.get("official", ""))

        names.update(record.get("altSpellings") or [])

        return sorted(value.strip() for value in names if value and value.strip())

    def _convert(
        self,
        record: dict[str, Any],
    ) -> CountryProfile:
        values = {
            "languages": record.get("languages"),
            "currencies": record.get("currencies"),
            "calling_codes": self._calling_codes(record),
            "internet_domains": record.get("tld"),
            "country_names": self._country_names(record),
            "capital_cities": record.get("capital"),
            "region": record.get("region"),
            "subregion": record.get("subregion"),
            "bordering_countries": record.get("borders"),
            "landlocked": record.get("landlocked"),
            "country_code_alpha3": record.get("cca3"),
        }

        attributes = []

        for name, value in values.items():
            if value is None or value == "":
                continue

            if value == [] or value == {}:
                continue

            attributes.append(
                GeographicAttribute(
                    name=name,
                    value=value,
                    source=self.source,
                    geographic_scope="country",
                )
            )

        return CountryProfile(
            country_code=record["cca2"],
            country_name=record["name"]["common"],
            attributes=tuple(attributes),
        )

    def load_profiles(self) -> tuple[CountryProfile, ...]:
        profiles = []
        seen_codes = set()

        for record in self._records:
            profile = self._convert(record)

            if profile.country_code in seen_codes:
                raise ValueError(f"Duplicate country: {profile.country_code}")

            seen_codes.add(profile.country_code)
            profiles.append(profile)

        return tuple(
            sorted(
                profiles,
                key=lambda profile: profile.country_code,
            )
        )

    def export(
        self,
        output_directory: str | Path,
    ) -> int:
        profiles = self.load_profiles()

        directory = Path(output_directory)
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        expected_files = {f"{profile.country_code}.json" for profile in profiles}

        existing_files = {path.name for path in directory.glob("*.json")}

        unexpected = existing_files - expected_files

        if unexpected:
            raise ValueError(f"Unexpected existing profiles: {sorted(unexpected)}")

        for profile in profiles:
            path = directory / (f"{profile.country_code}.json")

            temporary_path = path.with_suffix(".tmp")

            try:
                temporary_path.write_text(
                    json.dumps(
                        asdict(profile),
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )

                temporary_path.replace(path)

            finally:
                temporary_path.unlink(missing_ok=True)

        return len(profiles)
