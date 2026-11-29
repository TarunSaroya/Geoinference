import argparse
from collections import Counter
from pathlib import Path

from src.knowledge.country_importer import (
    CountryKnowledgeImporter,
)
from src.knowledge.knowledge_repository import (
    KnowledgeRepository,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import geographic country knowledge")

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/knowledge/sources/countries.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/knowledge/countries"),
    )

    args = parser.parse_args()

    importer = CountryKnowledgeImporter(args.source)

    profiles = importer.load_profiles()

    coverage = Counter(
        attribute.name for profile in profiles for attribute in profile.attributes
    )

    count = importer.export(args.output)

    repository = KnowledgeRepository.from_directory(args.output)

    if repository.country_count != count:
        raise RuntimeError("Exported repository count mismatch")

    print("=== COUNTRY KNOWLEDGE IMPORT ===")
    print(f"Source: {importer.source.name}")
    print(f"Version: {importer.source.version}")
    print(f"Profiles imported: {count}")

    print()
    print("=== ATTRIBUTE COVERAGE ===")

    for name, available in sorted(coverage.items()):
        percentage = available / count * 100

        print(f"{name:26} {available:3}/{count} ({percentage:.2f}%)")

    print()
    print(f"Output: {args.output}")
    print("Repository validation: PASSED")


if __name__ == "__main__":
    main()
