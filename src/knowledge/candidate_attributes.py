from dataclasses import dataclass
from typing import Literal

from src.knowledge.candidate_enricher import EnrichedCandidate
from src.knowledge.geographic_profile import (
    GeographicProfile,
    KnowledgeSource,
)
from src.knowledge.language_scripts import (
    get_language_scripts,
    normalize_language_code,
)

KnowledgeStatus = Literal[
    "available",
    "partial",
    "unknown",
]


SCRIPT_MAPPING_SOURCE = KnowledgeSource(
    name="Geoinference initial language-script reference",
    url=(
        "https://github.com/TarunSaroya/Geoinference/"
        "blob/feat/evidence-fusion/"
        "src/knowledge/language_scripts.py"
    ),
    version="initial-v1",
)


@dataclass(frozen=True, slots=True)
class CandidateAttribute:
    name: str
    values: tuple[str, ...]
    status: KnowledgeStatus
    geographic_scope: str
    sources: tuple[KnowledgeSource, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Attribute name is required")

        if not self.geographic_scope.strip():
            raise ValueError("Geographic scope is required")

        if self.status not in {
            "available",
            "partial",
            "unknown",
        }:
            raise ValueError("Invalid knowledge status")

        if any(
            not isinstance(value, str) or not value.strip() for value in self.values
        ):
            raise ValueError("Attribute values must be nonempty strings")

        if len(self.values) != len(set(self.values)):
            raise ValueError("Duplicate attribute values")

        if self.status == "unknown" and self.values:
            raise ValueError("Unknown knowledge cannot contain values")

        if self.status != "unknown":
            if not self.values:
                raise ValueError("Known attributes require values")

            if not self.sources:
                raise ValueError("Known attributes require provenance")

    @property
    def has_values(self) -> bool:
        return bool(self.values)


@dataclass(frozen=True, slots=True)
class CandidateAttributeProfile:
    candidate_rank: int
    country_code: str | None
    region_id: str | None
    attributes: tuple[CandidateAttribute, ...] = ()

    def __post_init__(self) -> None:
        if self.candidate_rank < 1:
            raise ValueError("Candidate rank must be positive")

        names = [attribute.name for attribute in self.attributes]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate candidate attributes")

    def get_attribute(
        self,
        name: str,
    ) -> CandidateAttribute | None:
        return next(
            (attribute for attribute in self.attributes if attribute.name == name),
            None,
        )

    @property
    def known_attribute_count(self) -> int:
        return sum(attribute.has_values for attribute in self.attributes)

    @property
    def unknown_attribute_count(self) -> int:
        return sum(attribute.status == "unknown" for attribute in self.attributes)


class CandidateAttributeBuilder:
    """
    Converts geographic knowledge into standardized attributes
    suitable for evidence compatibility analysis.

    This class does not score or rerank geographic candidates.
    """

    @staticmethod
    def _unknown(
        name: str,
        reason: str,
        geographic_scope: str = "country",
    ) -> CandidateAttribute:
        return CandidateAttribute(
            name=name,
            values=(),
            status="unknown",
            geographic_scope=geographic_scope,
            limitations=(reason,),
        )

    def _language_codes(
        self,
        profile: GeographicProfile,
    ) -> CandidateAttribute:
        attribute = profile.get_attribute("languages")

        if attribute is None:
            return self._unknown(
                "language_codes",
                "Country language knowledge is unavailable.",
            )

        if not isinstance(attribute.value, dict):
            return self._unknown(
                "language_codes",
                "Country language knowledge has an unsupported format.",
            )

        codes = tuple(
            sorted(
                {
                    normalize_language_code(code)
                    for code in attribute.value
                    if isinstance(code, str) and code.strip()
                }
            )
        )

        if not codes:
            return self._unknown(
                "language_codes",
                "No usable language codes were found.",
            )

        return CandidateAttribute(
            name="language_codes",
            values=codes,
            status="partial",
            geographic_scope=attribute.geographic_scope,
            sources=(attribute.source,),
            limitations=(
                "Country language information is not exhaustive.",
                "Language prevalence is not represented.",
                "Regional language distribution is not represented.",
            ),
        )

    def _writing_scripts(
        self,
        languages: CandidateAttribute,
    ) -> CandidateAttribute:
        if not languages.has_values:
            return self._unknown(
                "writing_scripts",
                "Writing scripts cannot be derived without language knowledge.",
            )

        scripts: set[str] = set()
        unmapped: list[str] = []

        for code in languages.values:
            association = get_language_scripts(code)

            if association is None:
                unmapped.append(code)
                continue

            scripts.update(association.scripts)

        if not scripts:
            return self._unknown(
                "writing_scripts",
                "No supported language-script associations were found.",
            )

        limitations = [
            "Derived from incomplete country language knowledge.",
            "Language-script associations are not exhaustive.",
            "Script prevalence is not represented.",
            "Regional script distribution is not represented.",
            "Script absence is not negative geographic evidence.",
            "Initial reference mapping is not empirically calibrated.",
        ]

        if unmapped:
            limitations.append(
                "Unmapped language codes: " + ", ".join(sorted(unmapped))
            )

        return CandidateAttribute(
            name="writing_scripts",
            values=tuple(sorted(scripts)),
            status="partial",
            geographic_scope=languages.geographic_scope,
            sources=(
                *languages.sources,
                SCRIPT_MAPPING_SOURCE,
            ),
            limitations=tuple(limitations),
        )

    def _string_list_attribute(
        self,
        profile: GeographicProfile,
        name: str,
    ) -> CandidateAttribute:
        attribute = profile.get_attribute(name)

        if attribute is None:
            return self._unknown(
                name,
                f"Geographic attribute {name} is unavailable.",
            )

        if not isinstance(attribute.value, (list, tuple)):
            return self._unknown(
                name,
                f"Geographic attribute {name} has an unsupported format.",
            )

        values = tuple(
            sorted(
                {
                    value.strip()
                    for value in attribute.value
                    if isinstance(value, str) and value.strip()
                }
            )
        )

        if not values:
            return self._unknown(
                name,
                f"Geographic attribute {name} has no usable values.",
            )

        return CandidateAttribute(
            name=name,
            values=values,
            status="partial",
            geographic_scope=attribute.geographic_scope,
            sources=(attribute.source,),
            limitations=(
                "Attribute coverage may be incomplete.",
                "Presence does not establish image location.",
                "Absence is not negative geographic evidence.",
            ),
        )

    def _driving_side(
        self,
        profile: GeographicProfile,
    ) -> CandidateAttribute:
        attribute = profile.get_attribute("driving_side")

        if attribute is None:
            return self._unknown(
                "driving_side",
                "No sourced driving-side knowledge is available.",
            )

        if not isinstance(attribute.value, str):
            return self._unknown(
                "driving_side",
                "Driving-side knowledge has an unsupported format.",
            )

        value = attribute.value.strip().lower()

        if value not in {"left", "right"}:
            return self._unknown(
                "driving_side",
                "Driving-side knowledge has an unsupported value.",
            )

        return CandidateAttribute(
            name="driving_side",
            values=(value,),
            status="available",
            geographic_scope=attribute.geographic_scope,
            sources=(attribute.source,),
            limitations=(
                "Describes a geographic traffic convention.",
                "Does not describe observed vehicle behavior.",
                "Local exceptions may exist.",
            ),
        )

    def build(
        self,
        candidate: EnrichedCandidate,
    ) -> CandidateAttributeProfile:
        profile = candidate.profile

        languages = self._language_codes(profile)
        scripts = self._writing_scripts(languages)

        attributes = (
            languages,
            scripts,
            self._string_list_attribute(
                profile,
                "calling_codes",
            ),
            self._string_list_attribute(
                profile,
                "internet_domains",
            ),
            self._driving_side(profile),
        )

        region = candidate.administrative_region

        return CandidateAttributeProfile(
            candidate_rank=candidate.candidate.rank,
            country_code=candidate.country_code,
            region_id=(region.region_id if region is not None else None),
            attributes=attributes,
        )

    def build_many(
        self,
        candidates: tuple[EnrichedCandidate, ...],
    ) -> tuple[CandidateAttributeProfile, ...]:
        ranks = [candidate.candidate.rank for candidate in candidates]

        if len(ranks) != len(set(ranks)):
            raise ValueError("Duplicate candidate ranks")

        return tuple(self.build(candidate) for candidate in candidates)
