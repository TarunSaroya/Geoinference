from time import perf_counter

from src.knowledge.administrative_resolver import (
    AdministrativeResolver,
)
from src.knowledge.geographic_resolver import GeographicResolver


def main() -> None:
    start = perf_counter()

    country_resolver = GeographicResolver.from_shapefile(
        "data/knowledge/boundaries/countries.zip"
    )

    administrative_resolver = AdministrativeResolver.from_shapefile(
        "data/knowledge/boundaries/admin1.zip"
    )

    loading_time = (perf_counter() - start) * 1000

    print("=== ADMINISTRATIVE RESOLUTION ===")

    print(f"Country boundaries: {country_resolver.boundary_count}")

    print(f"Administrative boundaries: {administrative_resolver.boundary_count}")

    print(f"Loading time: {loading_time:.2f} ms")

    locations = [
        ("Jaipur", 26.9124, 75.7873, "IN", "IN-RJ"),
        ("Mumbai", 19.0760, 72.8777, "IN", "IN-MH"),
        ("Bengaluru", 12.9716, 77.5946, "IN", "IN-KA"),
        ("Recife", -8.0476, -34.8770, "BR", "BR-PE"),
        ("Toronto", 43.6532, -79.3832, "CA", "CA-ON"),
        ("Seattle", 47.6062, -122.3321, "US", "US-WA"),
        ("Perth", -31.9505, 115.8605, "AU", "AU-WA"),
        ("Munich", 48.1351, 11.5820, "DE", "DE-BY"),
        ("Tokyo", 35.6762, 139.6503, "JP", "JP-13"),
        ("Atlantic Ocean", 0, -30, None, None),
    ]

    passed = 0

    start = perf_counter()

    for (
        name,
        latitude,
        longitude,
        expected_country,
        expected_region,
    ) in locations:
        country = country_resolver.resolve(
            latitude,
            longitude,
        )

        region = None

        if country.is_resolved:
            region = administrative_resolver.resolve(
                latitude,
                longitude,
                country.country_code,
            )

        actual_region = region.iso_code if region else None

        success = (
            country.country_code == expected_country
            and actual_region == expected_region
        )

        if success:
            passed += 1

        status = "PASS" if success else "FAIL"

        print(
            f"{status} | {name:16} | "
            f"{country.country_code or 'None':4} | "
            f"{actual_region or 'None':8} | "
            f"{region.display_name if region else 'Unresolved'}"
        )

        if not success:
            print(f"  Expected: {expected_country}, {expected_region}")

        if region is not None:
            print(
                f"  GeoNames ID: {region.geonames_id} | "
                f"Admin code: {region.geonames_admin_code}"
            )

    elapsed = (perf_counter() - start) * 1000

    print()
    print(f"Passed: {passed}/{len(locations)}")
    print(f"Resolution time: {elapsed:.2f} ms")

    if passed != len(locations):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
