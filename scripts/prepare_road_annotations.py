import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluation.dataset import EvaluationDataset

SCHEMA_VERSION = 1


def build_queue(
    manifest_path: Path,
    split: str,
    root: Path,
    image_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build a prediction-blind road annotation queue."""

    root = root.resolve()
    manifest_path = manifest_path.resolve()

    if split not in ("smoke", "development"):
        raise ValueError(f"Unsupported preparation split: {split}")

    if not manifest_path.is_relative_to(root):
        raise ValueError("Manifest must be inside the repository")

    dataset = EvaluationDataset(manifest_path)
    samples = dataset.get_split(split)

    if not samples:
        raise ValueError(f"No samples available in split: {split}")

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate requested image IDs")

    if image_ids:
        available = {sample.image_id: sample for sample in samples}

        missing = [image_id for image_id in image_ids if image_id not in available]

        if missing:
            raise ValueError(
                "Image IDs not found in selected split: " + ", ".join(missing)
            )

        samples = tuple(available[image_id] for image_id in image_ids)

    records = []

    for sample in samples:
        image_path = sample.image_path.resolve()

        if not image_path.is_relative_to(root):
            raise ValueError(f"Image path outside repository: {sample.image_id}")

        records.append(
            {
                "image_id": sample.image_id,
                "image_path": image_path.relative_to(root).as_posix(),
                "annotation_status": "pending",
                "road_visibility": "unknown",
                "marking_visibility": "unknown",
                "road_regions": [],
                "road_markings": [],
                "driving_side": {
                    "side": "unknown",
                    "notes": "",
                },
                "limitations": [],
                "image_notes": "",
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_type": "road_annotation",
        "source_manifest": manifest_path.relative_to(root).as_posix(),
        "source_split": split,
        "path_base": "repository_root",
        "sample_count": len(records),
        "records": records,
    }


def write_queue(
    queue: dict[str, Any],
    output_path: Path,
) -> None:
    """Write a new annotation queue without overwriting files."""

    serialized = json.dumps(
        queue,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8",
    ) as file:
        file.write(serialized)
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Prepare a prediction-blind road annotation queue.")
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/evaluation/manifest.csv"),
    )

    parser.add_argument(
        "--split",
        choices=("smoke", "development"),
        default="development",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--image-id",
        nargs="+",
        default=[],
    )

    args = parser.parse_args()

    try:
        queue = build_queue(
            manifest_path=args.manifest,
            split=args.split,
            root=Path.cwd(),
            image_ids=tuple(args.image_id),
        )

        write_queue(
            queue,
            args.output,
        )

    except (ValueError, OSError) as error:
        parser.error(str(error))

    print("=== ROAD ANNOTATION QUEUE ===")
    print(f"Schema version: {SCHEMA_VERSION}")
    print(f"Source split: {args.split}")
    print(f"Images selected: {queue['sample_count']}")
    print("Annotation status: pending")
    print("Road visibility: unknown")
    print("Marking visibility: unknown")
    print("Driving side: unknown")
    print("Ground truth included: False")
    print("Model predictions included: False")
    print(f"Output: {args.output}")

    print("\n=== SELECTED IMAGES ===")

    for record in queue["records"]:
        print(f"{record['image_id']} | {record['image_path']}")


if __name__ == "__main__":
    main()
