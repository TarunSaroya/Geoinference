from dataclasses import dataclass
from math import isclose, isfinite

from src.knowledge.candidate_enricher import EnrichedCandidate
from src.reasoning.attribute_fusion import AttributeContribution
from src.reasoning.contribution import EvidenceContribution


@dataclass(frozen=True, slots=True)
class LocationHypothesis:
    enriched_candidate: EnrichedCandidate
    baseline_log_score: float
    evidence_support: float
    fused_score: float
    contributions: tuple[EvidenceContribution, ...] = ()
    reranked_rank: int | None = None

    attribute_contributions: tuple[AttributeContribution, ...] = ()

    def __post_init__(self) -> None:
        values = (
            self.baseline_log_score,
            self.evidence_support,
            self.fused_score,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Hypothesis scores must be finite")

        if self.evidence_support < 0:
            raise ValueError("Evidence support must be nonnegative")

        expected_support = self.text_support + self.attribute_support

        if not isclose(
            self.evidence_support,
            expected_support,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Evidence support does not match contributions")

        expected_score = self.baseline_log_score + self.evidence_support

        if not isclose(
            self.fused_score,
            expected_score,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Fused score does not match score components")

        if self.reranked_rank is not None and self.reranked_rank < 1:
            raise ValueError("Reranked rank must be positive")

    @property
    def candidate(self):
        return self.enriched_candidate.candidate

    @property
    def original_rank(self) -> int:
        return self.candidate.rank

    @property
    def original_score(self) -> float:
        return self.candidate.score

    @property
    def country_name(self) -> str | None:
        return self.enriched_candidate.country_name

    @property
    def region_name(self) -> str | None:
        return self.enriched_candidate.region_name

    @property
    def rank_change(self) -> int | None:
        if self.reranked_rank is None:
            return None

        return self.original_rank - self.reranked_rank

    @property
    def text_support(self) -> float:
        return sum(item.score_delta for item in self.contributions)

    @property
    def attribute_support(self) -> float:
        return sum(item.score_delta for item in self.attribute_contributions)

    @property
    def applied_text_contribution_count(self) -> int:
        return sum(item.applied for item in self.contributions)

    @property
    def applied_attribute_contribution_count(self) -> int:
        return sum(item.applied for item in self.attribute_contributions)

    @property
    def applied_contribution_count(self) -> int:
        return (
            self.applied_text_contribution_count
            + self.applied_attribute_contribution_count
        )
