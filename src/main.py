import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

from src.core.application import Application
from src.core.application_result import ApplicationResult
from src.reasoning.explanation import ExplanationGenerator
from src.utils.image_loader import ImageLoader


def print_result(
    result: ApplicationResult,
    verbose: bool,
    display_top_k: int = 10,
) -> None:
    prediction = result.geographic_prediction

    print("\n=== FINAL GEOGRAPHIC PREDICTION ===")

    best_candidate = result.best_candidate
    best_hypothesis = result.best_hypothesis

    if best_candidate is None:
        print("No geographic candidates available.")

    else:
        print(f"Latitude: {best_candidate.latitude:.6f}")
        print(f"Longitude: {best_candidate.longitude:.6f}")
        print(f"Map: {best_candidate.map_url}")

        if best_hypothesis is not None:
            print("Source: Geoinference evidence fusion")
            print(f"Country: {best_hypothesis.country_name or 'Unknown'}")
            print(f"Region: {best_hypothesis.region_name or 'Unknown'}")
            print(f"Original rank: {best_hypothesis.original_rank}")
            print(f"Fused rank: {best_hypothesis.reranked_rank}")
            print(f"Fused score: {best_hypothesis.fused_score:.6f}")
            print("Score type: heuristic_log_score")

        else:
            print(f"Source: {prediction.source}")
            print(f"Model score: {best_candidate.score:.6f}")
            print(f"Score type: {prediction.score_type}")

    print("\n=== ORIGINAL GEOGRAPHIC PREDICTION ===")

    print(f"Source: {prediction.source}")
    print(f"Model version: {prediction.model_version}")
    print(f"Device: {prediction.device}")
    print(f"Score type: {prediction.score_type}")

    for candidate in prediction.candidates[:display_top_k]:
        print(f"\nCandidate {candidate.rank}")
        print(f"Latitude: {candidate.latitude:.6f}")
        print(f"Longitude: {candidate.longitude:.6f}")
        print(f"Model score: {candidate.score:.6f}")
        print(f"Map: {candidate.map_url}")

    if result.candidate_enrichment is not None:
        enrichment = result.candidate_enrichment

        print("\n=== GEOGRAPHIC KNOWLEDGE ===")

        print(f"Enriched candidates: {enrichment.candidate_count}")
        print(f"Countries resolved: {enrichment.resolved_count}")
        print(f"Regions resolved: {enrichment.region_resolved_count}")
        print(f"Candidates with country knowledge: {enrichment.knowledge_count}")

    if result.geographic_text_analysis is not None:
        analysis = result.geographic_text_analysis

        print("\n=== GEOGRAPHIC TEXT ANALYSIS ===")

        print(f"Eligible observations: {analysis.observation_count}")
        print(f"Matched observations: {analysis.matched_observation_count}")
        print(f"Geographic matches: {analysis.total_matches}")

        for observation in analysis.observations:
            print()
            print(f"Text: {observation.original_text}")
            print(f"OCR confidence: {observation.ocr_confidence:.3f}")
            print(f"Evidence indices: {observation.evidence_indices}")

            for match in observation.matches:
                print(
                    f"  {match.matched_text} | "
                    f"{match.entity_type} | "
                    f"entities={match.match_count} | "
                    f"ambiguous={match.is_ambiguous}"
                )

                if verbose:
                    for place in match.places:
                        print(
                            f"    {place.name} | "
                            f"{place.country_code} | "
                            f"{place.latitude:.6f}, "
                            f"{place.longitude:.6f}"
                        )

                    for name in match.geographic_names:
                        print(
                            f"    {name.name} | "
                            f"{name.entity_type} | "
                            f"{name.country_code}"
                        )

    if result.reasoning_result is not None:
        reasoning = result.reasoning_result

        print("\n=== FUSED GEOGRAPHIC RANKING ===")

        for hypothesis in reasoning.hypotheses[:display_top_k]:
            candidate = hypothesis.candidate

            print(
                f"\nNew rank {hypothesis.reranked_rank} | "
                f"Original rank {hypothesis.original_rank} | "
                f"Change {hypothesis.rank_change:+d}"
            )

            print(
                f"Location: "
                f"{hypothesis.country_name or 'Unknown'}, "
                f"{hypothesis.region_name or 'Unknown'}"
            )
            print(f"Coordinates: {candidate.latitude:.6f}, {candidate.longitude:.6f}")
            print(f"Original score: {hypothesis.original_score:.6f}")
            print(f"Evidence support: {hypothesis.evidence_support:.6f}")
            print(f"Fused score: {hypothesis.fused_score:.6f}")
            print(f"Map: {candidate.map_url}")

        generator = ExplanationGenerator()

        if reasoning.best_hypothesis is not None:
            print("\n=== FINAL PREDICTION EXPLANATION ===")

            print(generator.generate(reasoning.best_hypothesis))

        if verbose:
            for hypothesis in reasoning.hypotheses[1:display_top_k]:
                print(f"\n=== EXPLANATION: FUSED RANK {hypothesis.reranked_rank} ===")

                print(generator.generate(hypothesis))

        print("\n=== REASONING SUMMARY ===")

        print(generator.generate_summary(reasoning))

    print("\n=== EXTRACTOR RESULTS ===")

    for extractor in result.extractor_results:
        status = "SUCCESS" if extractor.success else "FAILED"

        print(
            f"[{status}] {extractor.extractor} | {extractor.execution_time_ms:.2f} ms"
        )

        for warning in extractor.warnings:
            print(f"    Warning: {warning}")

    if verbose:
        print("\n=== GEOGRAPHIC EVIDENCE ===")

        for index, evidence in enumerate(result.evidence):
            print(
                f"[{index}] [{evidence.source}] "
                f"{evidence.value!r} | "
                f"confidence={evidence.confidence:.3f} | "
                f"relevance={evidence.geographic_relevance} | "
                f"classification="
                f"{evidence.metadata.get('classification', 'unknown')}"
            )

        print("\n=== GEOGRAPHIC METAS ===")

        for meta in result.geographic_metas:
            print(
                f"[{meta.meta_type}] "
                f"{meta.observation} | "
                f"confidence={meta.confidence:.3f} | "
                f"relevance={meta.geographic_relevance} | "
                f"source={meta.source}"
            )

            for key, value in meta.metadata.items():
                print(f"    {key}: {value}")

            if meta.spatial:
                print(f"    spatial: {meta.spatial}")

    print("\n=== EXECUTION SUMMARY ===")

    print(f"Successful extractors: {result.successful_extractors}")
    print(f"Failed extractors: {result.failed_extractors}")
    print(f"Evidence count: {result.evidence_count}")
    print(f"Geographic metas: {result.meta_count}")
    print(f"GPS candidates: {prediction.candidate_count}")

    print(f"Enriched candidates: {result.enriched_candidate_count}")
    print(f"Geographic text matches: {result.geographic_text_match_count}")
    print(f"Reranked candidates: {result.reranked_candidate_count}")
    print(f"Reasoning available: {result.reasoning_available}")
    print(f"Top candidate changed: {result.top_candidate_changed}")

    print(f"GeoCLIP loading time: {prediction.model_loading_time_ms:.2f} ms")
    print(f"GeoCLIP inference time: {prediction.execution_time_ms:.2f} ms")
    print(f"Knowledge loading time: {result.knowledge_loading_time_ms:.2f} ms")

    if result.candidate_enrichment is not None:
        print(
            f"Candidate enrichment time: "
            f"{result.candidate_enrichment.execution_time_ms:.2f} ms"
        )

    if result.geographic_text_analysis is not None:
        print(
            f"Text analysis time: "
            f"{result.geographic_text_analysis.execution_time_ms:.2f} ms"
        )

    print(f"Reasoning execution time: {result.reasoning_execution_time_ms:.2f} ms")
    print(f"Total pipeline time: {result.execution_time_ms:.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Geoinference visual geolocation system"
    )

    parser.add_argument(
        "image",
        nargs="?",
        default="sample.jpg",
        help="Path to the input image",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        choices=range(1, 101),
        metavar="1-100",
        help="Number of GPS candidates to evaluate",
    )

    parser.add_argument(
        "--display-top-k",
        type=int,
        default=10,
        choices=range(1, 101),
        metavar="1-100",
        help="Number of candidates to display",
    )

    parser.add_argument(
        "--fusion-strength",
        type=float,
        default=1.0,
        help="Geographic evidence fusion multiplier",
    )

    parser.add_argument(
        "--no-knowledge",
        action="store_true",
        help="Disable geographic knowledge and reasoning",
    )

    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Disable evidence fusion and reranking",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display detailed evidence and explanations",
    )

    args = parser.parse_args()

    if not isfinite(args.fusion_strength) or args.fusion_strength < 0:
        parser.error("--fusion-strength must be finite and nonnegative")

    image_path = Path(args.image)

    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")

    print("Initializing Geoinference...")

    start = perf_counter()

    app = Application(
        enable_knowledge=not args.no_knowledge,
        enable_reasoning=(not args.no_knowledge and not args.no_reasoning),
        fusion_strength=args.fusion_strength,
    )

    initialization_time = (perf_counter() - start) * 1000

    print(f"Initialization time: {initialization_time:.2f} ms")

    try:
        image = ImageLoader.load(str(image_path))

        result = app.run(
            image,
            top_k=args.top_k,
        )

        print_result(
            result,
            verbose=args.verbose,
            display_top_k=args.display_top_k,
        )

    finally:
        app.close()


if __name__ == "__main__":
    main()
