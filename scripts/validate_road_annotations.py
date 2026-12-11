import argparse
from collections import Counter
from pathlib import Path

from src.evaluation.road_annotation import (
    RoadAnnotationDataset,
)
from src.evaluation.road_annotation_dataset import (
    RoadAnnotationValidationError,
    load_road_annotations,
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
    dataset: RoadAnnotationDataset,
    verbose: bool = False,
    checks_complete: bool = True,
) -> None:
    regions = [region for record in dataset.records for region in record.road_regions]

    markings = [
        marking for record in dataset.records for marking in record.road_markings
    ]

    status_counts = Counter(record.annotation_status for record in dataset.records)

    road_visibility_counts = Counter(
        record.road_visibility for record in dataset.records
    )

    marking_visibility_counts = Counter(
        record.marking_visibility for record in dataset.records
    )

    material_counts = Counter(region.material for region in regions)

    color_counts = Counter(marking.color for marking in markings)

    pattern_counts = Counter(marking.pattern for marking in markings)

    role_counts = Counter(marking.role for marking in markings)

    driving_side_counts = Counter(
        record.driving_side.side for record in dataset.records
    )

    image_limitation_counts = Counter(
        limitation for record in dataset.records for limitation in record.limitations
    )

    region_limitation_counts = Counter(
        limitation for region in regions for limitation in region.limitations
    )

    marking_limitation_counts = Counter(
        limitation for marking in markings for limitation in marking.limitations
    )

    images_with_regions = sum(bool(record.road_regions) for record in dataset.records)

    images_with_markings = sum(bool(record.road_markings) for record in dataset.records)

    total_polylines = sum(len(marking.polylines) for marking in markings)

    evaluation_ready = dataset.is_fully_verified and checks_complete

    print("=== ROAD ANNOTATION VALIDATION ===")
    print("Structural validation: PASSED")
    print(f"Schema version: {dataset.schema_version}")
    print(f"Dataset type: {dataset.dataset_type}")
    print(f"Source split: {dataset.source_split}")
    print(f"Images: {dataset.sample_count}")
    print(f"Road regions: {dataset.region_count}")
    print(f"Road markings: {dataset.marking_count}")
    print(f"Marking polylines: {total_polylines}")
    print(f"Images with road regions: {images_with_regions}")
    print(f"Images with markings: {images_with_markings}")

    print(f"Determinate driving-side images: {dataset.determinate_driving_side_count}")

    print(f"Verified images: {dataset.verified_count}")

    print(f"Unverified images: {dataset.sample_count - dataset.verified_count}")

    print(f"Formal evaluation ready: {evaluation_ready}")

    print_distribution(
        "ANNOTATION STATUS",
        status_counts,
    )

    print_distribution(
        "ROAD VISIBILITY",
        road_visibility_counts,
    )

    print_distribution(
        "MARKING VISIBILITY",
        marking_visibility_counts,
    )

    print_distribution(
        "ROAD MATERIALS",
        material_counts,
    )

    print_distribution(
        "MARKING COLORS",
        color_counts,
    )

    print_distribution(
        "MARKING PATTERNS",
        pattern_counts,
    )

    print_distribution(
        "MARKING ROLES",
        role_counts,
    )

    print_distribution(
        "OBSERVED DRIVING SIDE",
        driving_side_counts,
    )

    print_distribution(
        "IMAGE LIMITATIONS",
        image_limitation_counts,
    )

    print_distribution(
        "ROAD REGION LIMITATIONS",
        region_limitation_counts,
    )

    print_distribution(
        "MARKING LIMITATIONS",
        marking_limitation_counts,
    )

    print("\n=== IMAGE SUMMARY ===")

    for record in dataset.records:
        print(
            f"{record.image_id} | "
            f"status={record.annotation_status} | "
            f"road={record.road_visibility} | "
            f"markings={record.marking_visibility} | "
            f"regions={len(record.road_regions)} | "
            f"marking_count={len(record.road_markings)} | "
            f"driving_side={record.driving_side.side}"
        )

        if not verbose:
            continue

        for region in record.road_regions:
            print(
                f"    Region {region.region_id} | "
                f"material={region.material} | "
                f"points={region.polygon.point_count} | "
                f"normalized_area={region.polygon.area:.6f}"
            )

            if region.limitations:
                print("        Limitations: " + ", ".join(region.limitations))

            if region.notes:
                print(f"        Notes: {region.notes}")

        for marking in record.road_markings:
            print(
                f"    Marking {marking.marking_id} | "
                f"color={marking.color} | "
                f"pattern={marking.pattern} | "
                f"role={marking.role} | "
                f"polylines={len(marking.polylines)}"
            )

            if marking.limitations:
                print("        Limitations: " + ", ".join(marking.limitations))

            if marking.notes:
                print(f"        Notes: {marking.notes}")

        if record.driving_side.notes:
            print(f"    Driving-side evidence: {record.driving_side.notes}")

        if record.limitations:
            print("    Image limitations: " + ", ".join(record.limitations))

        if record.image_notes:
            print(f"    Image notes: {record.image_notes}")

    if not evaluation_ready:
        print("\n=== EVALUATION WARNING ===")

        if not dataset.is_fully_verified:
            print("Annotations are structurally valid but not fully verified.")

        if not checks_complete:
            print("Image or manifest validation was skipped.")

        print("Do not use this dataset for formal accuracy or recall measurements.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate road annotation datasets and inspect annotation statistics."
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
        "--require-complete-split",
        action="store_true",
        help="Require annotations for every image in the source split.",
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

    if args.require_verified and (args.skip_image_check or args.skip_manifest_check):
        parser.error("Verified evaluation requires image and manifest validation.")

    try:
        dataset = load_road_annotations(
            annotation_path=args.annotations,
            root=args.root,
            check_images=not args.skip_image_check,
            check_manifest=not args.skip_manifest_check,
            require_verified=args.require_verified,
            require_complete_split=args.require_complete_split,
        )

    except RoadAnnotationValidationError as error:
        parser.exit(
            status=1,
            message=f"Annotation validation failed: {error}\n",
        )

    print(f"Annotation file: {args.annotations}")

    print(f"Image existence check: {not args.skip_image_check}")

    print(f"Manifest consistency check: {not args.skip_manifest_check}")

    print(f"Complete split required: {args.require_complete_split}")

    print_summary(
        dataset,
        verbose=args.verbose,
        checks_complete=(not args.skip_image_check and not args.skip_manifest_check),
    )


if __name__ == "__main__":
    main()
