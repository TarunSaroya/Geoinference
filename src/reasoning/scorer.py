from collections.abc import Iterable
from math import isfinite, log

from src.knowledge.candidate_enricher import EnrichedCandidate
from src.knowledge.geographic_text_evidence import (
    GeographicTextEvidence,
)
from src.knowledge.text_normalizer import normalize_place_name
from src.reasoning.compatibility import TextMatchCompatibility
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.contribution import EvidenceContribution
from src.reasoning.hypothesis import LocationHypothesis
from src.reasoning.text_compatibility import TextCompatibilityEvaluator


class GeoScorer:
    def __init__(
        self,
        configuration: ReasoningConfiguration | None = None,
        fusion_strength: float = 1.0,
    ) -> None:
        if not isfinite(fusion_strength) or fusion_strength < 0:
            raise ValueError("Fusion strength must be finite and nonnegative")

        self.configuration = configuration or ReasoningConfiguration()

        self.fusion_strength = fusion_strength

        self._text_evaluator = TextCompatibilityEvaluator(self.configuration)

    def score(
        self,
        candidate: EnrichedCandidate,
        observations: Iterable[GeographicTextEvidence],
    ) -> LocationHypothesis:
        original_score = candidate.candidate.score

        if not 0 <= original_score <= 1:
            raise ValueError("Expected a GeoCLIP-style score between 0 and 1")

        baseline_log_score = log(
            max(
                original_score,
                self.configuration.score_epsilon,
            )
        )

        matches = tuple(
            match
            for observation in observations
            for match in self._text_evaluator.evaluate(
                candidate,
                observation,
            )
        )

        contributions = self._build_contributions(matches)

        evidence_support = sum(
            contribution.score_delta for contribution in contributions
        )

        return LocationHypothesis(
            enriched_candidate=candidate,
            baseline_log_score=baseline_log_score,
            evidence_support=evidence_support,
            fused_score=baseline_log_score + evidence_support,
            contributions=contributions,
        )

    def _build_contributions(
        self,
        matches: tuple[TextMatchCompatibility, ...],
    ) -> tuple[EvidenceContribution, ...]:
        ordered_indices = sorted(
            range(len(matches)),
            key=lambda index: (
                -matches[index].weighted_support,
                index,
            ),
        )

        used_phrases: set[str] = set()
        used_entities: set[tuple[str, str, str]] = set()

        contributions = {}

        for index in ordered_indices:
            match = matches[index]
            best = match.best_alternative

            normalized_phrase = normalize_place_name(match.matched_text)

            applied = False
            score_delta = 0.0

            if best is None:
                reason = "No supported geographic interpretation"

            elif self.fusion_strength == 0:
                reason = "Evidence fusion is disabled"

            elif match.weighted_support <= 0:
                reason = "No positive geographic support"

            elif normalized_phrase in used_phrases:
                reason = "Duplicate normalized text match"

            else:
                entity_key = (
                    best.entity_type,
                    best.entity_country_code,
                    best.entity_id,
                )

                if entity_key in used_entities:
                    reason = "Duplicate geographic entity"

                else:
                    applied = True

                    score_delta = self.fusion_strength * match.weighted_support

                    used_phrases.add(normalized_phrase)
                    used_entities.add(entity_key)

                    reason = "Selected strongest eligible interpretation"

            contributions[index] = EvidenceContribution(
                evidence_type="geographic_text",
                evidence_indices=match.evidence_indices,
                matched_text=match.matched_text,
                compatibility=match,
                applied=applied,
                score_delta=score_delta,
                reason=reason,
            )

        return tuple(contributions[index] for index in range(len(matches)))
