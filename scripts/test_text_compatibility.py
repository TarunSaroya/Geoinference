import argparse
from pathlib import Path
from time import perf_counter

from src.core.application import Application
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.text_compatibility import TextCompatibilityEvaluator
from src.utils.image_loader import ImageLoader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate geographic text compatibility"
    )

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

    args = parser.parse_args()

    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")

    configuration = ReasoningConfiguration()

    evaluator = TextCompatibilityEvaluator(configuration)

    application = Application(enable_knowledge=True)

    try:
        image = ImageLoader.load(str(args.image))

        result = application.run(
            image,
            top_k=args.top_k,
        )

        enrichment = result.candidate_enrichment
        analysis = result.geographic_text_analysis

        if enrichment is None or analysis is None:
            raise RuntimeError("Geographic knowledge results unavailable")

        start = perf_counter()

        evaluations = []

        for candidate in enrichment.candidates:
            matches = tuple(
                match
                for observation in analysis.observations
                for match in evaluator.evaluate(
                    candidate,
                    observation,
                )
            )

            support = sum(match.weighted_support for match in matches)

            evaluations.append(
                (
                    candidate,
                    matches,
                    support,
                )
            )

        elapsed = (perf_counter() - start) * 1000

        print()
        print("=== REASONING CONFIGURATION ===")

        print(f"Locality decay: {configuration.locality_decay_km} km")

        print(f"Locality weight: {configuration.locality_weight}")

        print(f"Minimum reliability: {configuration.minimum_reliability}")

        print()
        print("=== ORIGINAL TOP 10 COMPATIBILITY ===")

        for candidate, matches, support in evaluations[:10]:
            prediction = candidate.candidate

            print()
            print(
                f"Rank {prediction.rank} | "
                f"{candidate.country_name} | "
                f"{candidate.region_name}"
            )

            print(f"GeoCLIP score: {prediction.score:.6f}")

            for match in matches:
                print(f"  Text: {match.matched_text}")

                for alternative in match.alternatives:
                    distance = (
                        f"{alternative.distance_km:.2f} km"
                        if alternative.distance_km is not None
                        else "N/A"
                    )

                    print(
                        f"    {alternative.entity_name} | "
                        f"distance={distance} | "
                        f"compatibility="
                        f"{alternative.compatibility:.4f} | "
                        f"reliability="
                        f"{alternative.reliability:.4f} | "
                        f"support="
                        f"{alternative.weighted_support:.4f}"
                    )

                best = match.best_alternative

                if best is not None:
                    print(f"    Selected interpretation: {best.entity_name}")

            print(f"Total text support: {support:.6f}")

        print()
        print("=== TOP 10 BY TEXT SUPPORT ONLY ===")

        ordered = sorted(
            evaluations,
            key=lambda item: (
                -item[2],
                item[0].candidate.rank,
            ),
        )

        for candidate, _, support in ordered[:10]:
            prediction = candidate.candidate

            print(
                f"Original rank {prediction.rank:3} | "
                f"{candidate.country_name} | "
                f"{candidate.region_name} | "
                f"support={support:.6f} | "
                f"GeoCLIP={prediction.score:.6f}"
            )

        match_count = sum(len(matches) for _, matches, _ in evaluations)

        alternative_count = sum(
            len(match.alternatives)
            for _, matches, _ in evaluations
            for match in matches
        )

        print()
        print("=== COMPATIBILITY SUMMARY ===")

        print(f"Candidates evaluated: {len(evaluations)}")

        print(f"Text observations: {analysis.observation_count}")

        print(f"Candidate-match evaluations: {match_count}")

        print(f"Alternative entity evaluations: {alternative_count}")

        print(f"Compatibility execution: {elapsed:.2f} ms")

        print("Candidate reranking: not enabled")

    finally:
        application.close()


if __name__ == "__main__":
    main()
