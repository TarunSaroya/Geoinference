from pathlib import Path

from src.knowledge.geographic_resolver import (
    GeographicResolver,
)


def main() -> None:
    path = Path("data/knowledge/boundaries/countries.zip")

    resolver = GeographicResolver.from_shapefile(path)

    print("=== GEOGRAPHIC RESOLUTION ===")
    print(f"Loaded boundaries: {resolver.boundary_count}")

    locations = [
        ("Delhi", 28.6139, 77.2090, "IN"),
        ("Tokyo", 35.6762, 139.6503, "JP"),
        ("Recife", -8.0476, -34.8770, "BR"),
        ("Paris", 48.8566, 2.3522, "FR"),
        ("Nairobi", -1.2921, 36.8219, "KE"),
        ("Auckland", -36.8509, 174.7645, "NZ"),
        ("Toronto", 43.6532, -79.3832, "CA"),
        ("Atlantic Ocean", 0.0, -30.0, None),
    ]

    passed = 0

    for name, latitude, longitude, expected in locations:
        result = resolver.resolve(
            latitude=latitude,
            longitude=longitude,
        )

        success = result.country_code == expected

        if success:
            passed += 1

        status = "PASS" if success else "FAIL"

        print(f"{status} | {name:16} | {result.country_code} | {result.country_name}")

    print()
    print(f"Passed: {passed}/{len(locations)}")

    if passed != len(locations):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
