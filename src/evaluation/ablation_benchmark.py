from collections import Counter
from dataclasses import asdict, replace
from statistics import mean, median
from time import perf_counter
from typing import Any

from src.evaluation.ablation import (
    ABLATION_CONFIGURATIONS,
    ABLATION_FUSION_STRENGTH,
    calculate_top_k_recall,
    compare_evaluations,
)
from src.evaluation.ablation_runner import AblationRunner
from src.evaluation.dataset import EvaluationSample
from src.evaluation.fusion_benchmark import (
    FusionApplication,
    compare_errors,
    country_matches,
)
from src.evaluation.metrics import (
    ImageEvaluation,
    evaluate_dataset,
    evaluate_prediction,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.reasoning_result import ReasoningResult
from src.utils.image_loader import ImageLoader

SUPPORT_TOLERANCE = 1e-12

EXPERIMENT_IDS = tuple(
    experiment.experiment_id for experiment in ABLATION_CONFIGURATIONS
)

COMPARISON_PAIRS = (
    ("baseline", "text_only"),
    ("baseline", "text_scripts"),
    ("baseline", "full_supported"),
    ("text_only", "text_scripts"),
    ("text_scripts", "full_supported"),
)


def summarize_contributions(
    reasoning: ReasoningResult,
) -> dict[str, Any]:
    text_count = 0
    applied_text_count = 0

    eligible_attributes = set()
    compatible_attributes = set()
    applied_attributes = set()

    attribute_counts: Counter[str] = Counter()
    applied_attribute_counts: Counter[str] = Counter()
    attribute_decisions: Counter[str] = Counter()

    maximum_text_support = 0.0
    maximum_attribute_support = 0.0
    maximum_total_support = 0.0

    for hypothesis in reasoning.hypotheses:
        maximum_text_support = max(
            maximum_text_support,
            hypothesis.text_support,
        )

        maximum_attribute_support = max(
            maximum_attribute_support,
            hypothesis.attribute_support,
        )

        maximum_total_support = max(
            maximum_total_support,
            hypothesis.evidence_support,
        )

        for contribution in hypothesis.contributions:
            text_count += 1

            if contribution.applied:
                applied_text_count += 1

        for contribution in hypothesis.attribute_contributions:
            key = (
                contribution.observation_id,
                contribution.attribute,
                contribution.value,
            )

            eligible_attributes.add(key)

            attribute_counts[contribution.attribute] += 1

            attribute_decisions[contribution.reason] += 1

            if contribution.compatibility > 0:
                compatible_attributes.add(key)

            if contribution.applied:
                applied_attributes.add(key)

                applied_attribute_counts[contribution.attribute] += 1

    return {
        "text_candidate_contribution_count": text_count,
        "applied_text_candidate_contribution_count": (applied_text_count),
        "eligible_attribute_clue_count": len(eligible_attributes),
        "compatible_attribute_clue_count": len(compatible_attributes),
        "applied_attribute_clue_count": len(applied_attributes),
        "attribute_candidate_contribution_counts": dict(attribute_counts),
        "applied_attribute_candidate_contribution_counts": dict(
            applied_attribute_counts
        ),
        "attribute_candidate_decisions": dict(attribute_decisions),
        "maximum_text_support": maximum_text_support,
        "maximum_attribute_support": maximum_attribute_support,
        "maximum_total_support": maximum_total_support,
        "has_usable_text_support": (maximum_text_support > SUPPORT_TOLERANCE),
        "has_usable_attribute_support": (maximum_attribute_support > SUPPORT_TOLERANCE),
        "has_usable_support": (maximum_total_support > SUPPORT_TOLERANCE),
    }


def validate_records(
    records: list[dict[str, Any]],
) -> None:
    identifiers = [record["image_id"] for record in records]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate benchmark image IDs")

    for record in records:
        if set(record["experiments"]) != set(EXPERIMENT_IDS):
            raise ValueError(f"Incomplete experiments for {record['image_id']}")


def summarize_experiment(
    records: list[dict[str, Any]],
    experiment_id: str,
) -> dict[str, Any] | None:
    if experiment_id not in EXPERIMENT_IDS:
        raise ValueError("Unknown experiment ID")

    if not records:
        return None

    validate_records(records)

    experiments = [record["experiments"][experiment_id] for record in records]

    evaluations = [
        ImageEvaluation(**experiment["evaluation"]) for experiment in experiments
    ]

    country_experiments = [
        record["experiments"][experiment_id]
        for record in records
        if record["ground_truth"]["country"].strip()
    ]

    diagnostics = [experiment["evidence"] for experiment in experiments]

    attribute_decisions: Counter[str] = Counter()

    attribute_counts: Counter[str] = Counter()

    applied_attribute_counts: Counter[str] = Counter()

    for diagnostic in diagnostics:
        attribute_decisions.update(diagnostic["attribute_candidate_decisions"])

        attribute_counts.update(diagnostic["attribute_candidate_contribution_counts"])

        applied_attribute_counts.update(
            diagnostic["applied_attribute_candidate_contribution_counts"]
        )

    eligible_images = sum(
        item["eligible_attribute_clue_count"] > 0 for item in diagnostics
    )

    compatible_images = sum(
        item["compatible_attribute_clue_count"] > 0 for item in diagnostics
    )

    applied_images = sum(
        item["applied_attribute_clue_count"] > 0 for item in diagnostics
    )

    usable_attribute_images = sum(
        item["has_usable_attribute_support"] for item in diagnostics
    )

    usable_text_images = sum(item["has_usable_text_support"] for item in diagnostics)

    usable_images = sum(item["has_usable_support"] for item in diagnostics)

    reasoning_times = [experiment["reasoning_time_ms"] for experiment in experiments]

    return {
        "experiment_id": experiment_id,
        "sample_count": len(records),
        "metrics": asdict(evaluate_dataset(evaluations)),
        "top_k_recall": calculate_top_k_recall(evaluations),
        "country_sample_count": len(country_experiments),
        "country_accuracy": (
            sum(experiment["country_correct"] for experiment in country_experiments)
            / len(country_experiments)
            if country_experiments
            else None
        ),
        "top_candidate_changes": sum(
            experiment["top_candidate_changed"] for experiment in experiments
        ),
        "evidence_coverage": {
            "eligible_attribute_images": eligible_images,
            "compatible_attribute_images": compatible_images,
            "applied_attribute_images": applied_images,
            "usable_attribute_images": usable_attribute_images,
            "usable_text_images": usable_text_images,
            "usable_support_images": usable_images,
            "eligible_attribute_fraction": (eligible_images / len(records)),
            "usable_attribute_fraction": (usable_attribute_images / len(records)),
            "usable_text_fraction": (usable_text_images / len(records)),
            "usable_support_fraction": (usable_images / len(records)),
            "attribute_candidate_decisions": dict(attribute_decisions),
            "attribute_candidate_contribution_counts": dict(attribute_counts),
            "applied_attribute_candidate_contribution_counts": dict(
                applied_attribute_counts
            ),
        },
        "mean_reasoning_time_ms": mean(reasoning_times),
        "median_reasoning_time_ms": median(reasoning_times),
    }


def summarize_comparison(
    records: list[dict[str, Any]],
    reference_id: str,
    experiment_id: str,
) -> dict[str, Any] | None:
    if reference_id not in EXPERIMENT_IDS:
        raise ValueError("Unknown reference experiment")

    if experiment_id not in EXPERIMENT_IDS:
        raise ValueError("Unknown comparison experiment")

    if not records:
        return None

    validate_records(records)

    reference = [
        ImageEvaluation(**record["experiments"][reference_id]["evaluation"])
        for record in records
    ]

    experiment = [
        ImageEvaluation(**record["experiments"][experiment_id]["evaluation"])
        for record in records
    ]

    comparison = compare_evaluations(
        reference,
        experiment,
    )

    changed_images = []

    for record, before, after in zip(
        records,
        reference,
        experiment,
        strict=True,
    ):
        reference_result = record["experiments"][reference_id]

        experiment_result = record["experiments"][experiment_id]

        change = compare_errors(
            before.top_1_error_km,
            after.top_1_error_km,
        )

        if reference_result["original_rank"] != experiment_result["original_rank"]:
            changed_images.append(
                {
                    "image_id": record["image_id"],
                    "change": change,
                    "reference_error_km": (before.top_1_error_km),
                    "experiment_error_km": (after.top_1_error_km),
                    "error_reduction_km": (
                        before.top_1_error_km - after.top_1_error_km
                    ),
                    "reference_original_rank": (reference_result["original_rank"]),
                    "experiment_original_rank": (experiment_result["original_rank"]),
                }
            )

    attribute_records = [
        record
        for record in records
        if (
            record["experiments"][experiment_id]["evidence"][
                "has_usable_attribute_support"
            ]
            or record["experiments"][reference_id]["evidence"][
                "has_usable_attribute_support"
            ]
        )
    ]

    conditional_comparison = None

    if attribute_records:
        conditional_reference = [
            ImageEvaluation(**record["experiments"][reference_id]["evaluation"])
            for record in attribute_records
        ]

        conditional_experiment = [
            ImageEvaluation(**record["experiments"][experiment_id]["evaluation"])
            for record in attribute_records
        ]

        conditional_comparison = asdict(
            compare_evaluations(
                conditional_reference,
                conditional_experiment,
            )
        )

    return {
        "reference_id": reference_id,
        "experiment_id": experiment_id,
        "comparison": asdict(comparison),
        "top_candidate_changes": len(changed_images),
        "changed_images": changed_images,
        "conditional_attribute_comparison": (conditional_comparison),
    }


class AblationBenchmarkRunner:
    def __init__(
        self,
        application: FusionApplication,
        configuration: ReasoningConfiguration | None = None,
        top_k: int = 100,
    ) -> None:
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100")

        self.application = application

        self.configuration = configuration or ReasoningConfiguration()

        self.top_k = top_k

        self.ablation_runner = AblationRunner(
            base_configuration=self.configuration,
        )

    def evaluate_sample(
        self,
        sample: EvaluationSample,
    ) -> dict[str, Any]:
        image = ImageLoader.load(str(sample.image_path))

        result = self.application.run(
            image,
            top_k=self.top_k,
        )

        if result.reasoning_result is not None:
            raise ValueError("Shared application must have reasoning disabled")

        prediction = result.geographic_prediction

        if prediction.candidate_count != self.top_k:
            raise ValueError("Unexpected geographic candidate count")

        ablation = self.ablation_runner.run(result)

        experiments = {}

        original_evaluation = evaluate_prediction(
            prediction,
            sample.latitude,
            sample.longitude,
        )

        for run in ablation.runs:
            reasoning = run.reasoning_result

            best = reasoning.best_hypothesis

            if best is None:
                raise RuntimeError("Experiment produced no hypotheses")

            ranked_prediction = replace(
                prediction,
                candidates=tuple(
                    replace(
                        hypothesis.candidate,
                        rank=index,
                    )
                    for index, hypothesis in enumerate(
                        reasoning.hypotheses,
                        start=1,
                    )
                ),
            )

            evaluation = evaluate_prediction(
                ranked_prediction,
                sample.latitude,
                sample.longitude,
            )

            if (
                evaluation.best_candidate_error_km
                != original_evaluation.best_candidate_error_km
            ):
                raise RuntimeError("Candidate oracle changed after reranking")

            if run.experiment_id == "baseline" and evaluation != original_evaluation:
                raise RuntimeError("Baseline evaluation changed")

            experiments[run.experiment_id] = {
                "candidate": asdict(best.candidate),
                "original_rank": best.original_rank,
                "reranked_rank": best.reranked_rank,
                "country_code": (best.enriched_candidate.country_code),
                "country_name": best.country_name,
                "region_name": best.region_name,
                "country_correct": country_matches(
                    sample.country,
                    best.enriched_candidate.country_code,
                    best.country_name,
                ),
                "evaluation": asdict(evaluation),
                "baseline_log_score": (best.baseline_log_score),
                "text_support": best.text_support,
                "attribute_support": best.attribute_support,
                "evidence_support": best.evidence_support,
                "fused_score": best.fused_score,
                "score_type": reasoning.score_type,
                "top_candidate_changed": (reasoning.top_candidate_changed),
                "changed_candidate_count": (reasoning.changed_candidate_count),
                "reasoning_time_ms": (reasoning.execution_time_ms),
                "evidence": summarize_contributions(reasoning),
                "text_contributions": [
                    asdict(contribution) for contribution in best.contributions
                ],
                "attribute_contributions": [
                    asdict(contribution)
                    for contribution in best.attribute_contributions
                ],
                "ranking": [
                    {
                        "original_rank": hypothesis.original_rank,
                        "reranked_rank": hypothesis.reranked_rank,
                        "baseline_log_score": (hypothesis.baseline_log_score),
                        "text_support": hypothesis.text_support,
                        "attribute_support": (hypothesis.attribute_support),
                        "evidence_support": (hypothesis.evidence_support),
                        "fused_score": hypothesis.fused_score,
                    }
                    for hypothesis in reasoning.hypotheses
                ],
            }

        return {
            "image_id": sample.image_id,
            "source": sample.source,
            "source_id": sample.source_id,
            "ground_truth": {
                "latitude": sample.latitude,
                "longitude": sample.longitude,
                "country": sample.country,
            },
            "prediction": asdict(prediction),
            "observations": asdict(result.geographic_observations),
            "geographic_text_analysis": asdict(result.geographic_text_analysis),
            "extractors": [
                {
                    "name": extractor.extractor,
                    "success": extractor.success,
                    "execution_time_ms": (extractor.execution_time_ms),
                    "warnings": extractor.warnings,
                }
                for extractor in result.extractor_results
            ],
            "timings": {
                "shared_pipeline_ms": (result.execution_time_ms),
                "geoclip_loading_ms": (prediction.model_loading_time_ms),
                "geoclip_inference_ms": (prediction.execution_time_ms),
                "knowledge_loading_ms": (result.knowledge_loading_time_ms),
                "total_ablation_reasoning_ms": (ablation.total_reasoning_time_ms),
            },
            "experiments": experiments,
        }

    def run(
        self,
        samples: tuple[EvaluationSample, ...],
    ) -> dict[str, Any]:
        if not samples:
            raise ValueError("Benchmark dataset is empty")

        identifiers = [sample.image_id for sample in samples]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate dataset image IDs")

        start = perf_counter()

        records = []
        failures = []

        for index, sample in enumerate(
            samples,
            start=1,
        ):
            print(f"\n[{index}/{len(samples)}] {sample.image_id}")

            try:
                record = self.evaluate_sample(sample)

                validate_records([record])

                records.append(record)

                for experiment_id in EXPERIMENT_IDS:
                    experiment = record["experiments"][experiment_id]

                    error = experiment["evaluation"]["top_1_error_km"]

                    print(
                        f"    {experiment_id:16} | "
                        f"{error:10.2f} km | "
                        f"original rank "
                        f"{experiment['original_rank']}"
                    )

            except Exception as error:
                failures.append(
                    {
                        "image_id": sample.image_id,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )

                print(f"    FAILED: {error}")

        validate_records(records)

        summaries = {
            experiment_id: summarize_experiment(
                records,
                experiment_id,
            )
            for experiment_id in EXPERIMENT_IDS
        }

        comparisons = {
            f"{reference_id}_vs_{experiment_id}": (
                summarize_comparison(
                    records,
                    reference_id,
                    experiment_id,
                )
            )
            for reference_id, experiment_id in COMPARISON_PAIRS
        }

        warm_times = [
            record["timings"]["shared_pipeline_ms"]
            for record in records
            if (
                record["timings"]["geoclip_loading_ms"] == 0
                and record["timings"]["knowledge_loading_ms"] == 0
            )
        ]

        return {
            "schema_version": 1,
            "total_samples": len(samples),
            "successful_samples": len(records),
            "failed_samples": len(failures),
            "candidate_count": self.top_k,
            "fusion_strength": ABLATION_FUSION_STRENGTH,
            "reasoning_configuration": asdict(self.configuration),
            "experiment_configurations": [
                asdict(experiment) for experiment in ABLATION_CONFIGURATIONS
            ],
            "metrics": summaries,
            "comparisons": comparisons,
            "runtime": {
                "mean_shared_pipeline_ms": (
                    mean(record["timings"]["shared_pipeline_ms"] for record in records)
                    if records
                    else None
                ),
                "warm_sample_count": len(warm_times),
                "mean_warm_pipeline_ms": (mean(warm_times) if warm_times else None),
                "median_warm_pipeline_ms": (median(warm_times) if warm_times else None),
                "mean_total_ablation_reasoning_ms": (
                    mean(
                        record["timings"]["total_ablation_reasoning_ms"]
                        for record in records
                    )
                    if records
                    else None
                ),
            },
            "execution_time_ms": (perf_counter() - start) * 1000,
            "records": records,
            "failures": failures,
        }
