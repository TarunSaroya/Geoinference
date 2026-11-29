import argparse
from pathlib import Path

from src.core.application import Application
from src.utils.image_loader import ImageLoader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test integrated geographic knowledge pipeline"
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

    application = Application(enable_knowledge=True)

    try:
        image = ImageLoader.load(str(args.image))

        result = application.run(
            image,
            top_k=args.top_k,
        )

        enrichment = result.candidate_enrichment
        analysis = result.geographic_text_analysis

        if enrichment is None:
            raise RuntimeError("Candidate enrichment is missing")

        if analysis is None:
            raise RuntimeError("Geographic text analysis is missing")

        print()
        print("=== OCR CLASSIFICATIONS ===")

        for index, evidence in enumerate(result.evidence):
            if evidence.source != "ocr":
                continue

            classification = evidence.metadata.get(
                "classification",
                "unknown",
            )

            print(
                f"[{index}] "
                f"{evidence.value!s:25} | "
                f"{evidence.confidence:.3f} | "
                f"{classification}"
            )

        print()
        print("=== EXCLUDED TEXT OBSERVATIONS ===")

        for excluded in analysis.excluded_observations:
            print(
                f"[{excluded.evidence_index}] "
                f"{excluded.original_text!r} | "
                f"{excluded.ocr_confidence:.3f} | "
                f"{excluded.reason}"
            )

        print()
        print("=== GEOGRAPHIC TEXT OBSERVATIONS ===")

        for observation in analysis.observations:
            print()
            print(f"Text: {observation.original_text}")

            print(f"OCR confidence: {observation.ocr_confidence:.3f}")

            print(f"Evidence indices: {observation.evidence_indices}")

            print(f"Reconstructed: {observation.is_reconstructed}")

            print(f"Source texts: {observation.source_texts}")

            print(f"Source confidences: {observation.source_confidences}")

            if not observation.matches:
                print("No geographic matches")
                continue

            for match in observation.matches:
                print(
                    f"  Match: {match.matched_text} | "
                    f"Type: {match.entity_type} | "
                    f"Entities: {match.match_count} | "
                    f"Ambiguous: {match.is_ambiguous}"
                )

                for place in match.places[:5]:
                    print(
                        f"    Place: {place.name} | "
                        f"{place.country_code} | "
                        f"{place.administrative_key} | "
                        f"{place.latitude:.5f}, "
                        f"{place.longitude:.5f}"
                    )

                for name in match.geographic_names[:5]:
                    print(
                        f"    Name: {name.name} | "
                        f"{name.entity_type} | "
                        f"{name.country_code}"
                    )

        print()
        print("=== TOP 10 ENRICHED CANDIDATES ===")

        for item in enrichment.candidates[:10]:
            candidate = item.candidate

            print(
                f"Rank {candidate.rank:3} | "
                f"{candidate.score:.6f} | "
                f"{item.country_name} | "
                f"{item.region_name}"
            )

        original = tuple(item.candidate for item in enrichment.candidates)

        if original != result.geographic_prediction.candidates:
            raise RuntimeError("Original candidates were modified")

        print()
        print("=== INTEGRATED PIPELINE SUMMARY ===")

        print(f"Successful extractors: {result.successful_extractors}")

        print(f"Failed extractors: {result.failed_extractors}")

        print(f"Evidence: {result.evidence_count}")
        print(f"Geographic metas: {result.meta_count}")
        print(f"GPS candidates: {enrichment.candidate_count}")
        print(f"Countries resolved: {enrichment.resolved_count}")
        print(f"Regions resolved: {enrichment.region_resolved_count}")
        print(f"Text observations: {analysis.observation_count}")

        print(f"Excluded observations: {analysis.excluded_observation_count}")

        print(f"Reconstructed observations: {analysis.reconstructed_observation_count}")

        print(f"Matched observations: {analysis.matched_observation_count}")

        print(f"Geographic text matches: {analysis.total_matches}")

        print(f"Knowledge loading: {result.knowledge_loading_time_ms:.2f} ms")

        print(f"Candidate enrichment: {enrichment.execution_time_ms:.2f} ms")

        print(f"Geographic text analysis: {analysis.execution_time_ms:.2f} ms")

        print(f"Total pipeline: {result.execution_time_ms:.2f} ms")

        print("Original candidate preservation: PASSED")

    finally:
        application.close()


if __name__ == "__main__":
    main()
