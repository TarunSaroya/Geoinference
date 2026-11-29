from src.reasoning.hypothesis import LocationHypothesis
from src.reasoning.reasoning_result import ReasoningResult


class ExplanationGenerator:
    def generate(
        self,
        hypothesis: LocationHypothesis,
    ) -> str:
        candidate = hypothesis.candidate

        lines = [
            f"Country: {hypothesis.country_name or 'Unknown'}",
            f"Region: {hypothesis.region_name or 'Unknown'}",
            (f"Coordinates: {candidate.latitude:.6f}, {candidate.longitude:.6f}"),
            f"Original rank: {hypothesis.original_rank}",
            f"Reranked rank: {hypothesis.reranked_rank}",
            f"Rank change: {hypothesis.rank_change}",
            f"GeoCLIP score: {hypothesis.original_score:.6f}",
            (f"Baseline log score: {hypothesis.baseline_log_score:.6f}"),
            (f"Evidence support: {hypothesis.evidence_support:.6f}"),
            f"Fused score: {hypothesis.fused_score:.6f}",
            "",
            "Evidence contributions:",
        ]

        if not hypothesis.contributions:
            lines.append("  No geographic text matches available.")

        for contribution in hypothesis.contributions:
            lines.append(f"  Text: {contribution.matched_text}")

            lines.append(f"    Evidence indices: {contribution.evidence_indices}")

            best = contribution.compatibility.best_alternative

            if best is not None:
                lines.append(
                    f"    Selected interpretation: "
                    f"{best.entity_name} "
                    f"({best.entity_country_code})"
                )

                if best.distance_km is not None:
                    lines.append(f"    Distance: {best.distance_km:.2f} km")

                lines.extend(
                    [
                        (f"    Compatibility: {best.compatibility:.6f}"),
                        (f"    Reliability: {best.reliability:.6f}"),
                        f"    Weight: {best.weight:.6f}",
                        (
                            f"    Alternative interpretations: "
                            f"{len(contribution.compatibility.alternatives)}"
                        ),
                        f"    Details: {best.reason}",
                    ]
                )

            lines.extend(
                [
                    f"    Applied: {contribution.applied}",
                    (f"    Score contribution: {contribution.score_delta:+.6f}"),
                    f"    Decision: {contribution.reason}",
                ]
            )

        lines.append("")
        lines.append(
            "Fused scores are heuristic scores, "
            "not calibrated geographic probabilities."
        )

        return "\n".join(lines)

    def generate_summary(
        self,
        result: ReasoningResult,
    ) -> str:
        lines = [
            f"Candidates evaluated: {result.candidate_count}",
            f"Fusion strength: {result.fusion_strength:.3f}",
            f"Score type: {result.score_type}",
            (f"Candidates changing rank: {result.changed_candidate_count}"),
            (f"Top candidate changed: {result.top_candidate_changed}"),
            (f"Reasoning execution: {result.execution_time_ms:.2f} ms"),
        ]

        best = result.best_hypothesis
        baseline = result.baseline_hypothesis

        if baseline is not None:
            lines.append(
                f"Baseline location: {baseline.country_name}, {baseline.region_name}"
            )

        if best is not None:
            lines.append(f"Fused location: {best.country_name}, {best.region_name}")

        return "\n".join(lines)
