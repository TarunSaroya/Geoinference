import argparse
from pathlib import Path
from time import perf_counter

from src.knowledge.gazetteer import Gazetteer
from src.knowledge.place_name_matcher import PlaceNameMatcher


def main() -> None:
    parser = argparse.ArgumentParser(description="Test offline geographic gazetteer")

    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/knowledge/gazetteer/places.sqlite3"),
    )

    parser.add_argument(
        "--text",
        default="PEIXE CAPIM GROSSO",
    )

    args = parser.parse_args()

    with Gazetteer(args.database) as gazetteer:
        print("=== GAZETTEER INITIALIZATION ===")

        print(f"Places: {gazetteer.place_count:,}")

        print(f"Indexed names: {gazetteer.indexed_name_count:,}")

        searches = [
            ("Capim Grosso", "BR", 3467272),
            ("Jaipur", "IN", 1269515),
            ("São Paulo", "BR", 3448439),
            ("Sao Paulo", "BR", 3448439),
            ("Tokyo", "JP", 1850147),
        ]

        print()
        print("=== PLACE SEARCH VALIDATION ===")

        passed = 0

        for name, country, expected_id in searches:
            start = perf_counter()

            places = gazetteer.search(
                name=name,
                country_code=country,
            )

            elapsed = (perf_counter() - start) * 1000

            success = any(place.geonames_id == expected_id for place in places)

            passed += int(success)

            status = "PASS" if success else "FAIL"

            print(f"{status} | {name:18} | {len(places):3} matches | {elapsed:.3f} ms")

        print()
        print(f"Passed: {passed}/{len(searches)}")

        print()
        print("=== AMBIGUOUS PLACE NAME ===")

        for place in gazetteer.search(
            "Springfield",
            limit=10,
        ):
            print(
                f"{place.name:20} | "
                f"{place.country_code} | "
                f"{place.admin1_code} | "
                f"Population: {place.population:,}"
            )

        matcher = PlaceNameMatcher(gazetteer)

        print()
        print("=== OCR-STYLE TEXT MATCHING ===")
        print(f"Input: {args.text}")

        start = perf_counter()

        matches = matcher.match(args.text)

        elapsed = (perf_counter() - start) * 1000

        for match in matches:
            print()
            print(f"Matched text: {match.matched_text}")

            print(f"Possible places: {match.match_count}")

            print(f"Ambiguous: {match.is_ambiguous}")

            for place in match.places[:5]:
                region = None

                if place.administrative_key:
                    region = gazetteer.get_administrative_region(
                        place.administrative_key
                    )

                print(
                    f"  {place.name} | "
                    f"{place.country_code} | "
                    f"{region.name if region else 'Unknown'} | "
                    f"{place.latitude:.5f}, "
                    f"{place.longitude:.5f}"
                )

                print(f"  Source: {place.source_url}")

        print()
        print(f"Text matching time: {elapsed:.3f} ms")

        if passed != len(searches):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
