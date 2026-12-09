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
            f"Text support: {hypothesis.text_support:.6f}",
            (f"Attribute support: {hypothesis.attribute_support:.6f}"),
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

        lines.extend(
            [
                "",
                "Geographic attribute contributions:",
            ]
        )

        if not hypothesis.attribute_contributions:
            lines.append("  No eligible geographic attribute clues available.")

        for contribution in hypothesis.attribute_contributions:
            lines.extend(
                [
                    (f"  Attribute: {contribution.attribute}"),
                    f"    Value: {contribution.value}",
                    (f"    Observation: {contribution.observation_id}"),
                    (f"    Evidence indices: {contribution.evidence_indices}"),
                    (f"    Correlation group: {contribution.correlation_id}"),
                    (f"    Compatibility: {contribution.compatibility:.6f}"),
                    (f"    Reliability: {contribution.reliability:.6f}"),
                    f"    Weight: {contribution.weight:.6f}",
                    f"    Applied: {contribution.applied}",
                    (f"    Score contribution: {contribution.score_delta:+.6f}"),
                    f"    Decision: {contribution.reason}",
                ]
            )

            for source in contribution.sources:
                lines.append(f"    Knowledge source: {source.name} ({source.url})")

                if source.version is not None:
                    lines.append(f"    Knowledge version: {source.version}")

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
        configuration = result.configuration

        lines = [
            f"Candidates evaluated: {result.candidate_count}",
            f"Fusion strength: {result.fusion_strength:.3f}",
            f"Score type: {result.score_type}",
            (f"Geographic text enabled: {configuration.enable_geographic_text}"),
            (f"Writing scripts enabled: {configuration.enable_scripts}"),
            (f"Geographic identifiers enabled: {configuration.enable_identifiers}"),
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
            lines.extend(
                [
                    (f"Fused location: {best.country_name}, {best.region_name}"),
                    (f"Best candidate text support: {best.text_support:.6f}"),
                    (f"Best candidate attribute support: {best.attribute_support:.6f}"),
                    (
                        f"Applied text contributions: "
                        f"{best.applied_text_contribution_count}"
                    ),
                    (
                        f"Applied attribute contributions: "
                        f"{best.applied_attribute_contribution_count}"
                    ),
                ]
            )

        return "\n".join(lines)
