import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from src.knowledge.administrative_resolver import AdministrativeResolver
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

    parser.add_argument(
        "--country-only",
        action="store_true",
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")

    start = perf_counter()

    resolver = GeographicResolver.from_shapefile(
        "data/knowledge/boundaries/countries.zip"
    )

    repository = KnowledgeRepository.from_directory("data/knowledge/countries")

    administrative_resolver = None

    if not args.country_only:
        administrative_resolver = AdministrativeResolver.from_shapefile(
            "data/knowledge/boundaries/admin1.zip"
        )

    loading_time = (perf_counter() - start) * 1000

    print("=== KNOWLEDGE INITIALIZATION ===")
    print(f"Country boundaries: {resolver.boundary_count}")
    print(f"Country profiles: {repository.country_count}")

    if administrative_resolver is not None:
        print(f"Administrative boundaries: {administrative_resolver.boundary_count}")

    print(f"Knowledge loading time: {loading_time:.2f} ms")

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
        administrative_resolver=administrative_resolver,
    )

    result = enricher.enrich(prediction)

    countries = Counter(item.country_name or "Unresolved" for item in result.candidates)

    regions = Counter(
        (
            item.country_name or "Unresolved",
            item.region_name or "Unresolved",
        )
        for item in result.candidates
    )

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
            f"{item.region_name or 'Unresolved'}"
        )

    print()
    print("=== COUNTRY DISTRIBUTION ===")

    for country, count in countries.most_common():
        print(f"{country:25} {count}")

    print()
    print("=== REGIONAL DISTRIBUTION ===")

    for (country, region), count in regions.most_common():
        print(f"{country:20} | {region:30} | {count}")

    if result.candidates:
        best = result.candidates[0]

        print()
        print("=== TOP CANDIDATE KNOWLEDGE ===")
        print(f"Country: {best.country_name}")
        print(f"Region: {best.region_name}")

        if best.administrative_region is not None:
            region = best.administrative_region

            print(f"Region ID: {region.region_id}")
            print(f"ISO code: {region.iso_code}")
            print(f"Region type: {region.region_type}")
            print(f"GeoNames ID: {region.geonames_id}")

            print(f"GeoNames admin code: {region.geonames_admin_code}")

            print(f"Wikidata ID: {region.wikidata_id}")

        for attribute in best.profile.attributes:
            print(f"{attribute.name}: {attribute.value}")

    print()
    print("=== ENRICHMENT SUMMARY ===")
    print(f"Candidates: {result.candidate_count}")
    print(f"Countries resolved: {result.resolved_count}")
    print(f"Unresolved: {result.unresolved_count}")
    print(f"With knowledge: {result.knowledge_count}")
    print(f"Regions resolved: {result.region_resolved_count}")

    print(f"Enrichment time: {result.execution_time_ms:.2f} ms")

    original = tuple(item.candidate for item in result.candidates)

    if original != prediction.candidates:
        raise RuntimeError("Original prediction was modified")

    print("Original candidate preservation: PASSED")


if __name__ == "__main__":
    main()
