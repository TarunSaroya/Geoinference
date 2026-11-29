import argparse
from collections import Counter
from pathlib import Path

from src.knowledge.candidate_enricher import CandidateEnricher
from src.knowledge.geographic_resolver import GeographicResolver
from src.knowledge.knowledge_repository import KnowledgeRepository
from src.services.geoclip_service import GeoCLIPService


def main() -> None:
    parser = argparse.ArgumentParser(description="Test geographic candidate enrichment")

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

    resolver = GeographicResolver.from_shapefile(
        "data/knowledge/boundaries/countries.zip"
    )

    repository = KnowledgeRepository.from_directory("data/knowledge/countries")

    print("=== KNOWLEDGE INITIALIZATION ===")
    print(f"Boundaries: {resolver.boundary_count}")
    print(f"Country profiles: {repository.country_count}")

    if repository.country_count == 0:
        raise RuntimeError("Country knowledge repository is empty")

    service = GeoCLIPService()

    prediction = service.predict(
        args.image,
        top_k=args.top_k,
    )

    enricher = CandidateEnricher(
        resolver=resolver,
        repository=repository,
    )

    result = enricher.enrich(prediction)

    countries = Counter(item.country_name or "Unresolved" for item in result.candidates)

    print()
    print("=== ENRICHED CANDIDATES ===")

    for item in result.candidates[:10]:
        candidate = item.candidate

        print(
            f"Rank {candidate.rank:3} | "
            f"{candidate.latitude:10.6f}, "
            f"{candidate.longitude:11.6f} | "
            f"Score: {candidate.score:.6f} | "
            f"{item.country_name or 'Unresolved'} | "
            f"Attributes: {len(item.profile.attributes)}"
        )

    print()
    print("=== COUNTRY DISTRIBUTION ===")

    for country, count in countries.most_common():
        print(f"{country:25} {count}")

    if result.candidates:
        best = result.candidates[0]

        print()
        print("=== TOP CANDIDATE KNOWLEDGE ===")
        print(f"Country: {best.country_name}")

        for attribute in best.profile.attributes:
            print(f"{attribute.name}: {attribute.value}")

    print()
    print("=== ENRICHMENT SUMMARY ===")
    print(f"Candidates: {result.candidate_count}")
    print(f"Resolved: {result.resolved_count}")
    print(f"Unresolved: {result.unresolved_count}")
    print(f"With knowledge: {result.knowledge_count}")

    print(f"Enrichment time: {result.execution_time_ms:.2f} ms")

    original = tuple(item.candidate for item in result.candidates)

    if original != prediction.candidates:
        raise RuntimeError("Original prediction was modified")

    print("Original candidate preservation: PASSED")


if __name__ == "__main__":
    main()
