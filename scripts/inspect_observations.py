import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.core.application import Application
from src.utils.image_loader import ImageLoader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect normalized geographic observations"
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/observations/sample_observations.json"),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    image = ImageLoader().load(args.image)

    application = Application()

    try:
        result = application.run(
            image,
            top_k=args.top_k,
        )

        observations = result.geographic_observations

        print()
        print("=== GEOGRAPHIC OBSERVATION SUMMARY ===")

        print(f"Raw evidence: {result.evidence_count}")
        print(f"Geographic metas: {result.meta_count}")

        print(f"Normalized observations: {observations.observation_count}")

        print(f"Correlation groups: {observations.correlation_group_count}")

        print(f"Eligible normalized observations: {observations.eligible_count}")

        print(f"Unassessed observations: {observations.unassessed_count}")

        print(f"Unsupported observations: {observations.unsupported_count}")

        print(f"Observation building: {result.observation_building_time_ms:.2f} ms")

        print()
        print("=== OBSERVATION FAMILIES ===")

        for family, count in sorted(observations.family_counts.items()):
            print(f"{family}: {count}")

        unknown_confidence = sum(
            item.detection_confidence is None for item in observations.observations
        )

        print()
        print(f"Unknown detection confidence: {unknown_confidence}")

        print()
        print("=== PROVENANCE VALIDATION ===")

        for item in observations.observations:
            provenance = item.provenance

            result_index = provenance.extractor_result_index

            if not 0 <= result_index < len(result.extractor_results):
                raise ValueError(f"Invalid extractor reference: {item.observation_id}")

            extractor = result.extractor_results[result_index]

            if extractor.extractor != provenance.source:
                raise ValueError(f"Extractor source mismatch: {item.observation_id}")

            for index in provenance.evidence_indices:
                if not 0 <= index < result.evidence_count:
                    raise ValueError(
                        f"Invalid evidence reference: {item.observation_id}"
                    )

                if result.evidence[index].source != provenance.source:
                    raise ValueError(f"Evidence source mismatch: {item.observation_id}")

            for index in provenance.meta_indices:
                if not 0 <= index < result.meta_count:
                    raise ValueError(f"Invalid meta reference: {item.observation_id}")

                if result.geographic_metas[index].source != provenance.source:
                    raise ValueError(f"Meta source mismatch: {item.observation_id}")

        print("All observation references are valid.")

        if args.verbose:
            print()
            print("=== INDIVIDUAL OBSERVATIONS ===")

            for item in observations.observations:
                print()
                print(f"ID: {item.observation_id}")
                print(f"Family: {item.family}")
                print(f"Feature: {item.feature_type}")
                print(f"Source: {item.provenance.source}")

                print(f"Confidence: {item.detection_confidence}")

                print(f"Confidence status: {item.confidence_status}")

                print(f"Geographic reliability: {item.geographic_reliability}")

                print(f"Evidence indices: {item.provenance.evidence_indices}")

                print(f"Meta indices: {item.provenance.meta_indices}")

                print(f"Correlation: {item.provenance.correlation_id}")

                print(f"Status: {item.status}")
                print(f"Reason: {item.reason}")

                for limitation in item.limitations:
                    print(f"  Limitation: {limitation}")

        print()
        print("=== PREDICTION REGRESSION CHECK ===")

        if result.best_candidate is not None:
            candidate = result.best_candidate

            print(f"Latitude: {candidate.latitude:.6f}")

            print(f"Longitude: {candidate.longitude:.6f}")

        if result.best_hypothesis is not None:
            hypothesis = result.best_hypothesis

            print(f"Fused score: {hypothesis.fused_score:.6f}")

            print(f"Evidence support: {hypothesis.evidence_support:.6f}")

        print(f"Top candidate changed: {result.top_candidate_changed}")

        report = {
            "schema_version": 1,
            "image_path": str(args.image),
            "evidence_count": result.evidence_count,
            "meta_count": result.meta_count,
            "observation_count": observations.observation_count,
            "correlation_group_count": (observations.correlation_group_count),
            "eligible_count": observations.eligible_count,
            "unassessed_count": observations.unassessed_count,
            "unsupported_count": observations.unsupported_count,
            "family_counts": observations.family_counts,
            "unknown_confidence_count": unknown_confidence,
            "observation_building_time_ms": (result.observation_building_time_ms),
            "observations": [asdict(item) for item in observations.observations],
        }

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print()
        print(f"Report saved: {args.output}")

    finally:
        application.close()


if __name__ == "__main__":
    main()
