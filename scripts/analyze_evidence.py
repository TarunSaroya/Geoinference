import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from src.evaluation.distance import haversine_distance
from src.knowledge.geographic_text_evidence import (
    GeographicName,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.relevance import EvidenceRelevanceEvaluator


def restore_configuration(
    report: dict,
) -> ReasoningConfiguration:
    parameters = dict(report["reasoning_configuration"])

    # Reports generated before entity-aware reliability was
    # introduced must retain their original scoring behavior.
    parameters.setdefault(
        "enable_entity_aware_reliability",
        False,
    )

    return ReasoningConfiguration(**parameters)


def restore_observation(
    data: dict,
) -> GeographicTextEvidence:
    matches = []

    for item in data["matches"]:
        places = tuple(
            GeographicPlace(
                **{
                    **place,
                    "alternate_names": tuple(place.get("alternate_names", ())),
                }
            )
            for place in item.get("places", ())
        )

        names = tuple(
            GeographicName(**name) for name in item.get("geographic_names", ())
        )

        matches.append(
            GeographicTextMatch(
                matched_text=item["matched_text"],
                entity_type=item["entity_type"],
                places=places,
                geographic_names=names,
                truncated=item.get("truncated", False),
            )
        )

    return GeographicTextEvidence(
        evidence_index=data["evidence_index"],
        original_text=data["original_text"],
        ocr_confidence=data["ocr_confidence"],
        matches=tuple(matches),
        classification=data["classification"],
        geographic_relevance=data.get(
            "geographic_relevance",
            "unassessed",
        ),
        source_evidence_indices=tuple(data.get("source_evidence_indices", ())),
        source_texts=tuple(data.get("source_texts", ())),
        source_confidences=tuple(data.get("source_confidences", ())),
    )


def collect_interpretations(
    match: GeographicTextMatch,
) -> list[
    tuple[
        str,
        str,
        tuple[str, ...],
        GeographicPlace | None,
        str,
    ]
]:
    interpretations = [
        (
            place.name,
            place.country_code,
            (place.name, place.ascii_name),
            place,
            "populated_place",
        )
        for place in match.places
    ]

    interpretations.extend(
        (
            name.name,
            name.country_code,
            (name.name,),
            None,
            name.entity_type,
        )
        for name in match.geographic_names
    )

    return interpretations


def nearest_candidate(
    candidates: list[dict],
    latitude: float,
    longitude: float,
) -> tuple[int, float]:
    distances = [
        (
            candidate["rank"],
            haversine_distance(
                candidate["latitude"],
                candidate["longitude"],
                latitude,
                longitude,
            ),
        )
        for candidate in candidates
    ]

    return min(
        distances,
        key=lambda item: item[1],
    )


def analyze_report(
    report: dict,
    verbose: bool,
) -> None:
    configuration = restore_configuration(report)

    evaluator = EvidenceRelevanceEvaluator(configuration)

    counts = Counter()
    rejection_reasons = Counter()
    exclusion_reasons = Counter()
    entity_type_counts = Counter()
    accepted_entity_types = Counter()

    raw_reliabilities = []
    accepted_reliabilities = []
    rejected_reliabilities = []

    matched_image_summaries = []

    print("=== EVIDENCE DIAGNOSTIC CONFIGURATION ===")

    print(f"Entity-aware reliability: {configuration.enable_entity_aware_reliability}")

    print(f"Minimum reliability: {configuration.minimum_reliability}")

    print(f"Locality decay: {configuration.locality_decay_km} km")

    print(f"Primary name factor: {configuration.primary_name_factor}")

    print(f"Alternate name factor: {configuration.alternate_name_factor}")

    print(f"Single-word factor: {configuration.single_word_factor}")

    print(f"Country single-word factor: {configuration.country_single_word_factor}")

    print(
        "Administrative single-word factor: "
        f"{configuration.administrative_single_word_factor}"
    )

    print(f"Truncation factor: {configuration.truncated_match_factor}")

    for record in report["records"]:
        counts["images"] += 1

        evidence = record["evidence"]
        text_analysis = evidence["text_analysis"]

        candidates = record["prediction"]["candidates"]
        ground_truth = record["ground_truth"]

        observations = [
            restore_observation(item) for item in text_analysis["observations"]
        ]

        excluded = text_analysis.get(
            "excluded_observations",
            (),
        )

        counts["eligible_observations"] += len(observations)

        counts["excluded_observations"] += len(excluded)

        for item in excluded:
            exclusion_reasons[item["reason"]] += 1

        if observations:
            counts["images_with_eligible_text"] += 1

        if evidence["has_usable_support"]:
            counts["images_with_usable_support"] += 1

        matched = [observation for observation in observations if observation.matches]

        if not matched:
            continue

        counts["matched_images"] += 1

        image_counts = Counter()
        image_max_reliability = 0.0

        print()
        print("=" * 72)

        print(f"Image: {record['image_id']}")

        print(
            f"Ground truth: "
            f"{ground_truth['country']} | "
            f"{ground_truth['latitude']:.6f}, "
            f"{ground_truth['longitude']:.6f}"
        )

        print(f"Baseline country: {record['baseline']['country_name']}")

        print(
            f"Baseline error: "
            f"{record['baseline']['evaluation']['top_1_error_km']:.2f} km"
        )

        print(f"Eligible observations: {len(observations)}")

        print(f"Excluded observations: {len(excluded)}")

        print(f"Matched observations: {len(matched)}")

        print(
            "Recorded maximum support: "
            f"{evidence['maximum_unit_strength_support']:.12g}"
        )

        if verbose:
            print("\nAll eligible text:")

            for observation in observations:
                print(
                    f"    {observation.original_text!r} | "
                    f"confidence="
                    f"{observation.ocr_confidence:.4f} | "
                    f"matches={len(observation.matches)}"
                )

            print("\nExcluded text:")

            for item in excluded:
                print(f"    {item['original_text']!r} | {item['reason']}")

        for observation in matched:
            counts["matched_observations"] += 1

            print()
            print(f"Text: {observation.original_text!r}")

            print(f"OCR confidence: {observation.ocr_confidence:.6f}")

            print(f"Evidence indices: {observation.evidence_indices}")

            for match in observation.matches:
                counts["geographic_matches"] += 1

                if match.truncated:
                    counts["truncated_matches"] += 1

                print(
                    f"  Match: {match.matched_text!r} | "
                    f"type={match.entity_type} | "
                    f"entities={match.match_count} | "
                    f"truncated={match.truncated}"
                )

                interpretations = collect_interpretations(match)

                results = []

                for (
                    name,
                    country,
                    primary_names,
                    place,
                    entity_type,
                ) in interpretations:
                    reliability = evaluator.evaluate(
                        observation,
                        match,
                        primary_names=primary_names,
                        entity_type=entity_type,
                    )

                    counts["interpretations"] += 1
                    image_counts["interpretations"] += 1

                    entity_type_counts[entity_type] += 1

                    raw_reliabilities.append(reliability.reliability)

                    image_max_reliability = max(
                        image_max_reliability,
                        reliability.reliability,
                    )

                    if reliability.accepted:
                        counts["accepted"] += 1
                        image_counts["accepted"] += 1

                        accepted_entity_types[entity_type] += 1

                        accepted_reliabilities.append(reliability.reliability)

                    else:
                        counts["rejected"] += 1
                        image_counts["rejected"] += 1

                        rejected_reliabilities.append(reliability.reliability)

                        if reliability.reliability < configuration.minimum_reliability:
                            rejection_reasons["Below reliability threshold"] += 1

                        else:
                            rejection_reasons["Ineligible observation"] += 1

                    distance = None
                    rank = None
                    truth_distance = None

                    if place is not None:
                        rank, distance = nearest_candidate(
                            candidates,
                            place.latitude,
                            place.longitude,
                        )

                        truth_distance = haversine_distance(
                            ground_truth["latitude"],
                            ground_truth["longitude"],
                            place.latitude,
                            place.longitude,
                        )

                    results.append(
                        (
                            name,
                            country,
                            reliability,
                            rank,
                            distance,
                            truth_distance,
                            entity_type,
                        )
                    )

                results.sort(
                    key=lambda item: (
                        -item[2].reliability,
                        (item[4] if item[4] is not None else float("inf")),
                    )
                )

                displayed = results if verbose else results[:3]

                for (
                    name,
                    country,
                    reliability,
                    rank,
                    distance,
                    truth_distance,
                    entity_type,
                ) in displayed:
                    status = "ACCEPTED" if reliability.accepted else "REJECTED"

                    print(f"    [{status}] {name} ({country})")

                    print(f"      Entity type: {entity_type}")

                    print(f"      Reliability: {reliability.reliability:.8f}")

                    print(
                        f"      Factors: "
                        f"OCR={reliability.ocr_confidence:.4f}, "
                        f"ambiguity="
                        f"{reliability.ambiguity_factor:.4f}, "
                        f"name={reliability.name_factor:.4f}, "
                        f"phrase={reliability.phrase_factor:.4f}, "
                        f"truncation="
                        f"{reliability.truncated_match_factor:.4f}"
                        if hasattr(
                            reliability,
                            "truncated_match_factor",
                        )
                        else (
                            f"      Factors: "
                            f"OCR={reliability.ocr_confidence:.4f}, "
                            f"ambiguity="
                            f"{reliability.ambiguity_factor:.4f}, "
                            f"name={reliability.name_factor:.4f}, "
                            f"phrase={reliability.phrase_factor:.4f}, "
                            f"truncation="
                            f"{reliability.truncation_factor:.4f}"
                        )
                    )

                    print(f"      Reason: {reliability.reason}")

                    if distance is not None:
                        print(
                            f"      Nearest candidate: rank {rank}, {distance:.2f} km"
                        )

                        print(
                            f"      Distance to ground truth: {truth_distance:.2f} km"
                        )

                hidden = len(results) - len(displayed)

                if hidden:
                    print(f"    ... {hidden} additional interpretations")

        if image_counts["accepted"]:
            counts["images_with_accepted_interpretations"] += 1

        if image_counts["accepted"] and not evidence["has_usable_support"]:
            counts["accepted_but_no_usable_support"] += 1

        if evidence["has_usable_support"] and not image_counts["accepted"]:
            counts["support_without_accepted_interpretation"] += 1

        print("\nRecorded scorer decisions:")

        configuration_result = record["configurations"].get("1.0")

        if configuration_result is not None:
            for contribution in configuration_result["contributions"]:
                print(
                    f"    {contribution['matched_text']!r} | "
                    f"applied={contribution['applied']} | "
                    f"delta="
                    f"{contribution['score_delta']:.12g} | "
                    f"{contribution['reason']}"
                )

        matched_image_summaries.append(
            {
                "image_id": record["image_id"],
                "interpretations": image_counts["interpretations"],
                "accepted": image_counts["accepted"],
                "rejected": image_counts["rejected"],
                "max_reliability": image_max_reliability,
                "max_support": evidence["maximum_unit_strength_support"],
            }
        )

    print()
    print("=== MATCHED IMAGE SUMMARY ===")

    for item in matched_image_summaries:
        print(
            f"{item['image_id']} | "
            f"entities={item['interpretations']} | "
            f"accepted={item['accepted']} | "
            f"rejected={item['rejected']} | "
            f"max reliability="
            f"{item['max_reliability']:.6f} | "
            f"max support={item['max_support']:.6g}"
        )

    print()
    print("=== EVIDENCE DIAGNOSTIC SUMMARY ===")

    summary_fields = (
        ("images", "Images analyzed"),
        (
            "images_with_eligible_text",
            "Images with eligible text",
        ),
        (
            "eligible_observations",
            "Eligible observations",
        ),
        (
            "excluded_observations",
            "Excluded observations",
        ),
        ("matched_images", "Images with matches"),
        (
            "matched_observations",
            "Matched observations",
        ),
        (
            "geographic_matches",
            "Geographic matches",
        ),
        (
            "truncated_matches",
            "Truncated matches",
        ),
        (
            "interpretations",
            "Total interpretations",
        ),
        (
            "accepted",
            "Accepted interpretations",
        ),
        (
            "rejected",
            "Rejected interpretations",
        ),
        (
            "images_with_accepted_interpretations",
            "Images with accepted interpretations",
        ),
        (
            "images_with_usable_support",
            "Images with usable support",
        ),
        (
            "accepted_but_no_usable_support",
            "Images accepted but without usable support",
        ),
        (
            "support_without_accepted_interpretation",
            "Matched images with support but no accepted interpretation",
        ),
    )

    for key, label in summary_fields:
        print(f"{label}: {counts[key]}")

    print()
    print("=== ENTITY TYPE SUMMARY ===")

    for entity_type in sorted(entity_type_counts):
        total = entity_type_counts[entity_type]
        accepted = accepted_entity_types[entity_type]

        print(
            f"{entity_type} | "
            f"total={total} | "
            f"accepted={accepted} | "
            f"rejected={total - accepted}"
        )

    if raw_reliabilities:
        print()
        print("=== RELIABILITY DISTRIBUTION ===")

        print(f"Minimum: {min(raw_reliabilities):.8f}")

        print(f"Mean: {mean(raw_reliabilities):.8f}")

        print(f"Maximum: {max(raw_reliabilities):.8f}")

        if accepted_reliabilities:
            print(f"Mean accepted reliability: {mean(accepted_reliabilities):.8f}")

        if rejected_reliabilities:
            print(f"Mean rejected reliability: {mean(rejected_reliabilities):.8f}")

            print(f"Maximum rejected reliability: {max(rejected_reliabilities):.8f}")

        print()
        print("=== RELIABILITY THRESHOLD SENSITIVITY ===")

        print("Counts only; no scoring parameters have been changed.")

        for threshold in (
            0.001,
            0.005,
            0.01,
            0.02,
            0.03,
            0.05,
            0.10,
        ):
            passing = sum(value >= threshold for value in raw_reliabilities)

            print(
                f"Threshold {threshold:.3f} | "
                f"{passing}/{len(raw_reliabilities)} "
                f"({passing / len(raw_reliabilities):.2%})"
            )

    print()
    print("=== RELIABILITY REJECTION REASONS ===")

    for reason, count in rejection_reasons.most_common():
        print(f"{reason}: {count}")

    print()
    print("=== TEXT EXCLUSION REASONS ===")

    for reason, count in exclusion_reasons.most_common():
        print(f"{reason}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Diagnose geographic evidence reliability")
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.report.is_file():
        parser.error(f"Report does not exist: {args.report}")

    report = json.loads(args.report.read_text(encoding="utf-8"))

    print(f"Report: {args.report}")

    analyze_report(
        report,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
