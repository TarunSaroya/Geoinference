from math import exp

from src.evaluation.distance import (
    haversine_distance,
)
from src.knowledge.candidate_enricher import (
    EnrichedCandidate,
)
from src.knowledge.geographic_text_evidence import (
    GeographicName,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace
from src.reasoning.compatibility import (
    CompatibilityResult,
    TextMatchCompatibility,
)
from src.reasoning.configuration import (
    ReasoningConfiguration,
)
from src.reasoning.relevance import (
    EvidenceRelevanceEvaluator,
)


class TextCompatibilityEvaluator:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
    ) -> None:
        self._configuration = configuration or ReasoningConfiguration()

        self._relevance = EvidenceRelevanceEvaluator(self._configuration)

    def evaluate(
        self,
        candidate: EnrichedCandidate,
        observation: GeographicTextEvidence,
    ) -> tuple[TextMatchCompatibility, ...]:
        results = []

        for match in observation.matches:
            alternatives = []

            for place in match.places:
                alternatives.append(
                    self._evaluate_place(
                        candidate,
                        observation,
                        match,
                        place,
                    )
                )

            for name in match.geographic_names:
                result = self._evaluate_name(
                    candidate,
                    observation,
                    match,
                    name,
                )

                if result is not None:
                    alternatives.append(result)

            results.append(
                TextMatchCompatibility(
                    candidate_rank=candidate.candidate.rank,
                    evidence_indices=observation.evidence_indices,
                    matched_text=match.matched_text,
                    alternatives=tuple(alternatives),
                    truncated=match.truncated,
                )
            )

        return tuple(results)

    @staticmethod
    def _country_matches(
        candidate: EnrichedCandidate,
        country_code: str,
    ) -> bool | None:
        if candidate.country_code is None:
            return None

        return candidate.country_code == country_code

    @staticmethod
    def _administrative_matches(
        candidate: EnrichedCandidate,
        administrative_code: str | None,
    ) -> bool | None:
        region = candidate.administrative_region

        if region is None:
            return None

        if not administrative_code:
            return None

        if not region.geonames_admin_code:
            return None

        return region.geonames_admin_code == administrative_code

    def _evaluate_place(
        self,
        candidate: EnrichedCandidate,
        observation: GeographicTextEvidence,
        match: GeographicTextMatch,
        place: GeographicPlace,
    ) -> CompatibilityResult:
        configuration = self._configuration

        reliability = self._relevance.evaluate(
            observation,
            match,
            primary_names=(
                place.name,
                place.ascii_name,
            ),
            entity_type="populated_place",
        )

        distance = haversine_distance(
            candidate.candidate.latitude,
            candidate.candidate.longitude,
            place.latitude,
            place.longitude,
        )

        compatibility = exp(-distance / configuration.locality_decay_km)

        country_matches = self._country_matches(
            candidate,
            place.country_code,
        )

        administrative_matches = self._administrative_matches(
            candidate,
            place.administrative_key,
        )

        return CompatibilityResult(
            candidate_rank=candidate.candidate.rank,
            evidence_indices=observation.evidence_indices,
            matched_text=match.matched_text,
            entity_type="populated_place",
            entity_id=str(place.geonames_id),
            entity_name=place.name,
            entity_country_code=place.country_code,
            compatibility=compatibility,
            reliability=(reliability.reliability if reliability.accepted else 0.0),
            weight=configuration.locality_weight,
            distance_km=distance,
            country_matches=country_matches,
            administrative_matches=administrative_matches,
            reason=(
                f"Distance to {place.name}: {distance:.2f} km; {reliability.reason}"
            ),
        )

    def _evaluate_name(
        self,
        candidate: EnrichedCandidate,
        observation: GeographicTextEvidence,
        match: GeographicTextMatch,
        name: GeographicName,
    ) -> CompatibilityResult | None:
        configuration = self._configuration

        reliability = self._relevance.evaluate(
            observation,
            match,
            primary_names=(name.name,),
            entity_type=name.entity_type,
        )

        country_matches = self._country_matches(
            candidate,
            name.country_code,
        )

        administrative_matches = None

        if name.entity_type == "country":
            compatibility = 1.0 if country_matches is True else 0.0

            weight = configuration.country_weight

            geographic_reason = (
                f"Country comparison: "
                f"{candidate.country_code} "
                f"against {name.country_code}"
            )

        elif name.entity_type == "administrative_region":
            region = candidate.administrative_region

            if country_matches is False:
                administrative_matches = False

            elif region is not None:
                administrative_matches = region.region_id == name.entity_id

            compatibility = 1.0 if administrative_matches is True else 0.0

            weight = configuration.administrative_weight

            geographic_reason = (
                f"Administrative comparison: "
                f"{candidate.region_name} "
                f"against {name.name}"
            )

        else:
            return None

        return CompatibilityResult(
            candidate_rank=candidate.candidate.rank,
            evidence_indices=observation.evidence_indices,
            matched_text=match.matched_text,
            entity_type=name.entity_type,
            entity_id=name.entity_id,
            entity_name=name.name,
            entity_country_code=name.country_code,
            compatibility=compatibility,
            reliability=(reliability.reliability if reliability.accepted else 0.0),
            weight=weight,
            country_matches=country_matches,
            administrative_matches=administrative_matches,
            reason=(f"{geographic_reason}; {reliability.reason}"),
        )
