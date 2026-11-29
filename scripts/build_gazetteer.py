import argparse
from pathlib import Path
from time import perf_counter

from src.knowledge.gazetteer import Gazetteer
from src.knowledge.geonames_importer import GeoNamesImporter


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline GeoNames gazetteer")

    parser.add_argument(
        "--cities",
        type=Path,
        default=Path("data/knowledge/sources/geonames/cities500.zip"),
    )

    parser.add_argument(
        "--administrative",
        type=Path,
        default=Path("data/knowledge/sources/geonames/admin1CodesASCII.txt"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/knowledge/gazetteer/places.sqlite3"),
    )

    args = parser.parse_args()

    importer = GeoNamesImporter(
        cities_path=args.cities,
        administrative_path=args.administrative,
    )

    print("=== GAZETTEER BUILD ===")

    for key, value in importer.source_metadata.items():
        print(f"{key}: {value}")

    start = perf_counter()

    statistics = Gazetteer.build(
        importer=importer,
        database_path=args.output,
    )

    elapsed = perf_counter() - start

    print()
    print("=== BUILD SUMMARY ===")

    for key, value in statistics.items():
        print(f"{key}: {value:,}")

    size_mb = args.output.stat().st_size / (1024 * 1024)

    print(f"Database size: {size_mb:.2f} MiB")
    print(f"Build time: {elapsed:.2f} seconds")
    print(f"Output: {args.output}")

    with Gazetteer(args.output) as gazetteer:
        if gazetteer.place_count != statistics["places"]:
            raise RuntimeError("Gazetteer place count mismatch")

        if gazetteer.indexed_name_count != statistics["indexed_names"]:
            raise RuntimeError("Gazetteer name count mismatch")

    print("Database validation: PASSED")


if __name__ == "__main__":
    main()
