import argparse
from collections import Counter
from pathlib import Path

from src.evaluation.text_annotation import TextAnnotationDataset
from src.evaluation.text_annotation_dataset import (
    AnnotationValidationError,
    load_text_annotations,
)


def print_distribution(
    heading: str,
    counts: Counter[str],
) -> None:
    print(f"\n=== {heading} ===")

    if not counts:
        print("No entries")
        return

    for name, count in sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        print(f"{name}: {count}")


def print_summary(
    dataset: TextAnnotationDataset,
    verbose: bool = False,
) -> None:
    regions = [region for record in dataset.records for region in record.text_regions]

    referents = [referent for region in regions for referent in region.referents]

    status_counts = Counter(record.annotation_status for record in dataset.records)

    role_counts = Counter(region.role for region in regions)

    legibility_counts = Counter(region.legibility for region in regions)

    script_counts = Counter(region.script for region in regions)

    geographic_use_counts = Counter(region.geographic_use for region in regions)

    entity_type_counts = Counter(referent.entity_type for referent in referents)

    relationship_counts = Counter(referent.relationship for referent in referents)

    country_counts = Counter(referent.country_code for referent in referents)

    direct_images = sum(
        record.has_direct_geographic_evidence for record in dataset.records
    )

    readable_regions = sum(region.is_readable for region in regions)

    print("=== ANNOTATION VALIDATION ===")
    print("Structural validation: PASSED")
    print(f"Schema version: {dataset.schema_version}")
    print(f"Dataset type: {dataset.dataset_type}")
    print(f"Source split: {dataset.source_split}")
    print(f"Images: {dataset.sample_count}")
    print(f"Text regions: {dataset.region_count}")
    print(f"Readable regions: {readable_regions}")
    print(f"Geographic referents: {dataset.referent_count}")
    print(f"Images with direct geographic evidence: {direct_images}")
    print(f"Verified images: {dataset.verified_count}")
    print(f"Unverified images: {dataset.sample_count - dataset.verified_count}")
    print(f"Formal evaluation ready: {dataset.is_fully_verified}")

    print_distribution(
        "ANNOTATION STATUS",
        status_counts,
    )

    print_distribution(
        "TEXT LEGIBILITY",
        legibility_counts,
    )

    print_distribution(
        "TEXT ROLES",
        role_counts,
    )

    print_distribution(
        "WRITING SYSTEMS",
        script_counts,
    )

    print_distribution(
        "GEOGRAPHIC USE",
        geographic_use_counts,
    )

    print_distribution(
        "GEOGRAPHIC ENTITY TYPES",
        entity_type_counts,
    )

    print_distribution(
        "GEOGRAPHIC RELATIONSHIPS",
        relationship_counts,
    )

    print_distribution(
        "REFERENCED COUNTRIES",
        country_counts,
    )

    print("\n=== IMAGE SUMMARY ===")

    for record in dataset.records:
        print(
            f"{record.image_id} | "
            f"status={record.annotation_status} | "
            f"regions={record.region_count} | "
            f"readable={record.readable_region_count} | "
            f"referents={record.referent_count}"
        )

        if verbose:
            for region in record.text_regions:
                print(
                    f"    {region.transcription!r} | "
                    f"{region.role} | "
                    f"{region.legibility} | "
                    f"{region.geographic_use}"
                )

                for referent in region.referents:
                    print(
                        f"        -> {referent.name} "
                        f"({referent.country_code}) | "
                        f"{referent.entity_type} | "
                        f"{referent.relationship}"
                    )

    if not dataset.is_fully_verified:
        print("\n=== EVALUATION WARNING ===")
        print("Annotations are structurally valid but not fully verified.")
        print("Do not use this dataset for formal accuracy or recall measurements.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate geographic text annotation datasets "
            "and inspect annotation statistics."
        )
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--require-verified",
        action="store_true",
        help="Reject datasets containing unverified annotations.",
    )

    parser.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Skip image file existence validation.",
    )

    parser.add_argument(
        "--skip-manifest-check",
        action="store_true",
        help="Skip annotation-to-manifest consistency validation.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        dataset = load_text_annotations(
            annotation_path=args.annotations,
            root=args.root,
            check_images=not args.skip_image_check,
            check_manifest=not args.skip_manifest_check,
            require_verified=args.require_verified,
        )
    except AnnotationValidationError as error:
        parser.exit(
            status=1,
            message=f"Annotation validation failed: {error}\n",
        )

    print(f"Annotation file: {args.annotations}")
    print(f"Image existence check: {not args.skip_image_check}")
    print(f"Manifest consistency check: {not args.skip_manifest_check}")

    print_summary(
        dataset,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
