import argparse
from math import isfinite
from pathlib import Path

from src.core.application import Application
from src.reasoning.explanation import ExplanationGenerator
from src.reasoning.reranker import CandidateReranker
from src.utils.image_loader import ImageLoader


def main() -> None:
    parser = argparse.ArgumentParser(description="Test geographic evidence fusion")

    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=Path("sample.jpg"),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--fusion-strength",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Compare several experimental fusion strengths",
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")

    if not isfinite(args.fusion_strength) or args.fusion_strength < 0:
        parser.error("--fusion-strength must be finite and nonnegative")

    application = Application(enable_knowledge=True)
    explanation_generator = ExplanationGenerator()

    try:
        image = ImageLoader.load(str(args.image))

        application_result = application.run(
            image,
            top_k=args.top_k,
        )

        enrichment = application_result.candidate_enrichment
        analysis = application_result.geographic_text_analysis

        if enrichment is None or analysis is None:
            raise RuntimeError("Geographic knowledge results unavailable")

        original_candidates = application_result.geographic_prediction.candidates

        reranker = CandidateReranker(
            fusion_strength=args.fusion_strength,
        )

        result = reranker.rerank(
            enrichment,
            analysis,
        )

        print()
        print("=== ORIGINAL TOP 10 ===")

        for item in enrichment.candidates[:10]:
            candidate = item.candidate

            print(
                f"Rank {candidate.rank:3} | "
                f"{candidate.score:.6f} | "
                f"{item.country_name} | "
                f"{item.region_name}"
            )

        print()
        print("=== FUSED TOP 10 ===")

        for hypothesis in result.hypotheses[:10]:
            print(
                f"New rank {hypothesis.reranked_rank:3} | "
                f"Old rank {hypothesis.original_rank:3} | "
                f"Change {hypothesis.rank_change:+4} | "
                f"{hypothesis.country_name} | "
                f"{hypothesis.region_name} | "
                f"GeoCLIP={hypothesis.original_score:.6f} | "
                f"Support={hypothesis.evidence_support:.6f} | "
                f"Fused={hypothesis.fused_score:.6f}"
            )

        best = result.best_hypothesis

        if best is not None:
            print()
            print("=== BEST FUSED CANDIDATE EXPLANATION ===")

            print(explanation_generator.generate(best))

        strongest_evidence = None

        if result.hypotheses:
            strongest_evidence = max(
                result.hypotheses,
                key=lambda item: item.evidence_support,
            )

        if strongest_evidence is not None and strongest_evidence is not best:
            print()
            print("=== STRONGEST TEXT-SUPPORTED CANDIDATE ===")

            print(explanation_generator.generate(strongest_evidence))

        if args.sweep:
            print()
            print("=== FUSION STRENGTH SENSITIVITY ===")

            strengths = sorted(
                {
                    0.0,
                    0.5,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    args.fusion_strength,
                }
            )

            for strength in strengths:
                experimental_result = CandidateReranker(
                    fusion_strength=strength,
                ).rerank(
                    enrichment,
                    analysis,
                )

                experimental_best = experimental_result.best_hypothesis

                if experimental_best is None:
                    continue

                print(
                    f"Strength {strength:4.1f} | "
                    f"Original rank "
                    f"{experimental_best.original_rank:3} | "
                    f"{experimental_best.country_name} | "
                    f"{experimental_best.region_name} | "
                    f"Fused="
                    f"{experimental_best.fused_score:.6f}"
                )

        restored_candidates = tuple(
            hypothesis.candidate
            for hypothesis in sorted(
                result.hypotheses,
                key=lambda item: item.original_rank,
            )
        )

        if restored_candidates != original_candidates:
            raise RuntimeError("Original candidate preservation failed")

        print()
        print("=== REASONING SUMMARY ===")

        print(explanation_generator.generate_summary(result))

        print(
            f"Image pipeline execution: {application_result.execution_time_ms:.2f} ms"
        )

        print("Original candidate preservation: PASSED")

    finally:
        application.close()


if __name__ == "__main__":
    main()
