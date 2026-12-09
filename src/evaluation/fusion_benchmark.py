from dataclasses import asdict, replace
from math import isfinite
from statistics import mean, median
from time import perf_counter
from typing import Any, Protocol

from src.core.application_result import ApplicationResult
from src.core.image import ImageData
from src.evaluation.dataset import EvaluationSample
from src.evaluation.metrics import (
    DISTANCE_THRESHOLDS_KM,
    ImageEvaluation,
    evaluate_dataset,
    evaluate_prediction,
)
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.reranker import CandidateReranker
from src.utils.image_loader import ImageLoader

FUSION_STRENGTHS = (
    0.0,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
)

ERROR_TOLERANCE_KM = 1e-6


class FusionApplication(Protocol):
    def run(
        self,
        image: ImageData,
        top_k: int = 100,
    ) -> ApplicationResult: ...


def country_matches(
    actual: str,
    predicted_code: str | None,
    predicted_name: str | None,
) -> bool:
    actual = actual.strip().casefold()

    if not actual:
        return False

    alternatives = {
        value.strip().casefold() for value in (predicted_code, predicted_name) if value
    }

    return actual in alternatives


def compare_errors(
    baseline: float,
    fused: float,
) -> str:
    difference = baseline - fused

    if difference > ERROR_TOLERANCE_KM:
        return "improved"

    if difference < -ERROR_TOLERANCE_KM:
        return "degraded"

    return "unchanged"


def summarize_configuration(
    records: list[dict[str, Any]],
    strength: float,
) -> dict[str, Any] | None:
    if not records:
        return None

    key = str(strength)

    evaluations = [
        ImageEvaluation(**record["configurations"][key]["evaluation"])
        for record in records
    ]

    metrics = asdict(evaluate_dataset(evaluations))

    baseline_errors = [
        record["baseline"]["evaluation"]["top_1_error_km"] for record in records
    ]

    fused_errors = [evaluation.top_1_error_km for evaluation in evaluations]

    configurations = [record["configurations"][key] for record in records]

    changes = [
        compare_errors(baseline, fused)
        for baseline, fused in zip(
            baseline_errors,
            fused_errors,
            strict=True,
        )
    ]

    threshold_changes = {}

    for threshold in DISTANCE_THRESHOLDS_KM:
        recovered = sum(
            baseline > threshold and fused <= threshold
            for baseline, fused in zip(
                baseline_errors,
                fused_errors,
                strict=True,
            )
        )

        introduced = sum(
            baseline <= threshold and fused > threshold
            for baseline, fused in zip(
                baseline_errors,
                fused_errors,
                strict=True,
            )
        )

        threshold_changes[threshold] = {
            "recovered_failures": recovered,
            "introduced_failures": introduced,
            "net_recovered": recovered - introduced,
        }

    evidence_records = [
        record for record in records if record["evidence"]["has_usable_support"]
    ]

    conditional_metrics = None

    if evidence_records:
        conditional_baseline = [
            ImageEvaluation(**record["baseline"]["evaluation"])
            for record in evidence_records
        ]

        conditional_fused = [
            ImageEvaluation(**record["configurations"][key]["evaluation"])
            for record in evidence_records
        ]

        conditional_metrics = {
            "sample_count": len(evidence_records),
            "baseline": asdict(evaluate_dataset(conditional_baseline)),
            "fused": asdict(evaluate_dataset(conditional_fused)),
        }

    country_records = [
        record for record in records if record["ground_truth"]["country"].strip()
    ]

    country_accuracy = None
    baseline_country_accuracy = None

    if country_records:
        country_accuracy = sum(
            record["configurations"][key]["country_correct"]
            for record in country_records
        ) / len(country_records)

        baseline_country_accuracy = sum(
            record["baseline"]["country_correct"] for record in country_records
        ) / len(country_records)

    reasoning_times = [
        configuration["reasoning_time_ms"] for configuration in configurations
    ]

    baseline_mean = mean(baseline_errors)
    fused_mean = mean(fused_errors)

    return {
        "fusion_strength": strength,
        "metrics": metrics,
        "baseline_mean_error_km": baseline_mean,
        "baseline_median_error_km": median(baseline_errors),
        "mean_error_reduction_km": baseline_mean - fused_mean,
        "mean_error_reduction_fraction": (
            (baseline_mean - fused_mean) / baseline_mean if baseline_mean > 0 else None
        ),
        "improved_predictions": changes.count("improved"),
        "degraded_predictions": changes.count("degraded"),
        "unchanged_predictions": changes.count("unchanged"),
        "top_candidate_changes": sum(
            configuration["top_candidate_changed"] for configuration in configurations
        ),
        "threshold_changes": threshold_changes,
        "country_sample_count": len(country_records),
        "country_accuracy": country_accuracy,
        "baseline_country_accuracy": baseline_country_accuracy,
        "conditional_metrics": conditional_metrics,
        "mean_reasoning_time_ms": mean(reasoning_times),
        "median_reasoning_time_ms": median(reasoning_times),
    }


class FusionBenchmarkRunner:
    def __init__(
        self,
        application: FusionApplication,
        configuration: ReasoningConfiguration | None = None,
        strengths: tuple[float, ...] = FUSION_STRENGTHS,
        top_k: int = 100,
    ) -> None:
        if not strengths:
            raise ValueError("At least one fusion strength is required")

        if any(not isfinite(strength) or strength < 0 for strength in strengths):
            raise ValueError("Fusion strengths must be finite and nonnegative")

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        self.application = application
        self.configuration = configuration or ReasoningConfiguration()

        self.strengths = tuple(
            sorted(
                {
                    0.0,
                    *(float(strength) for strength in strengths),
                }
            )
        )

        self.top_k = top_k

        self.rerankers = {
            strength: CandidateReranker(
                configuration=self.configuration,
                fusion_strength=strength,
            )
            for strength in self.strengths
        }

    def evaluate_sample(
        self,
        sample: EvaluationSample,
    ) -> dict[str, Any]:
        image = ImageLoader.load(str(sample.image_path))

        result = self.application.run(
            image,
            top_k=self.top_k,
        )

        prediction = result.geographic_prediction
        enrichment = result.candidate_enrichment
        analysis = result.geographic_text_analysis

        if enrichment is None or analysis is None:
            raise RuntimeError("Geographic knowledge results unavailable")

        if prediction.candidate_count != self.top_k:
            raise ValueError("Unexpected geographic candidate count")

        if (
            tuple(item.candidate for item in enrichment.candidates)
            != prediction.candidates
        ):
            raise RuntimeError("Candidate enrichment changed original predictions")

        baseline_candidate = prediction.best_candidate

        if baseline_candidate is None:
            raise ValueError("No baseline candidate available")

        baseline_enriched = enrichment.candidates[0]

        baseline_evaluation = evaluate_prediction(
            prediction,
            sample.latitude,
            sample.longitude,
        )

        baseline = {
            "candidate": asdict(baseline_candidate),
            "country_code": baseline_enriched.country_code,
            "country_name": baseline_enriched.country_name,
            "region_name": baseline_enriched.region_name,
            "country_correct": country_matches(
                sample.country,
                baseline_enriched.country_code,
                baseline_enriched.country_name,
            ),
            "evaluation": asdict(baseline_evaluation),
        }

        configurations = {}

        has_usable_support = False
        maximum_evidence_support = 0.0

        for strength, reranker in self.rerankers.items():
            reasoning = reranker.rerank(
                enrichment,
                analysis,
            )

            restored = tuple(
                hypothesis.candidate
                for hypothesis in sorted(
                    reasoning.hypotheses,
                    key=lambda item: item.original_rank,
                )
            )

            if restored != prediction.candidates:
                raise RuntimeError("Reasoning changed original candidate pool")

            if strength == 0.0:
                if (
                    tuple(hypothesis.candidate for hypothesis in reasoning.hypotheses)
                    != prediction.candidates
                ):
                    raise RuntimeError("Zero-strength control changed ranking")

            best = reasoning.best_hypothesis

            if best is None:
                raise RuntimeError("Reasoning produced no hypotheses")

            # Evaluation-only representation.
            # Original candidate objects remain unchanged.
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
                != baseline_evaluation.best_candidate_error_km
            ):
                raise RuntimeError("Candidate oracle changed after reranking")

            if strength > 0:
                support = max(
                    hypothesis.evidence_support / strength
                    for hypothesis in reasoning.hypotheses
                )

                maximum_evidence_support = max(
                    maximum_evidence_support,
                    support,
                )

                if support > 1e-12:
                    has_usable_support = True

            configurations[str(strength)] = {
                "fusion_strength": strength,
                "score_type": reasoning.score_type,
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
                "baseline_log_score": best.baseline_log_score,
                "evidence_support": best.evidence_support,
                "fused_score": best.fused_score,
                "top_candidate_changed": (reasoning.top_candidate_changed),
                "changed_candidate_count": (reasoning.changed_candidate_count),
                "reasoning_time_ms": reasoning.execution_time_ms,
                "evaluation": asdict(evaluation),
                "contributions": [
                    asdict(contribution) for contribution in best.contributions
                ],
                "ranking": [
                    {
                        "original_rank": hypothesis.original_rank,
                        "reranked_rank": hypothesis.reranked_rank,
                        "fused_score": hypothesis.fused_score,
                        "evidence_support": (hypothesis.evidence_support),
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
            "baseline": baseline,
            "evidence": {
                "evidence_count": result.evidence_count,
                "meta_count": result.meta_count,
                "text_observation_count": (analysis.observation_count),
                "matched_observation_count": (analysis.matched_observation_count),
                "geographic_match_count": analysis.total_matches,
                "excluded_observation_count": (analysis.excluded_observation_count),
                "reconstructed_observation_count": (
                    analysis.reconstructed_observation_count
                ),
                "has_usable_support": has_usable_support,
                "maximum_unit_strength_support": (maximum_evidence_support),
                "text_analysis": asdict(analysis),
            },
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
                "pipeline_ms": result.execution_time_ms,
                "geoclip_loading_ms": (prediction.model_loading_time_ms),
                "geoclip_inference_ms": (prediction.execution_time_ms),
                "knowledge_loading_ms": (result.knowledge_loading_time_ms),
                "candidate_enrichment_ms": (enrichment.execution_time_ms),
                "text_analysis_ms": analysis.execution_time_ms,
            },
            "configurations": configurations,
        }

    def run(
        self,
        samples: tuple[EvaluationSample, ...],
    ) -> dict[str, Any]:
        if not samples:
            raise ValueError("Benchmark dataset is empty")

        start = perf_counter()

        records = []
        failures = []

        for index, sample in enumerate(samples, start=1):
            print(f"\n[{index}/{len(samples)}] {sample.image_id}")

            try:
                record = self.evaluate_sample(sample)

                records.append(record)

                baseline_error = record["baseline"]["evaluation"]["top_1_error_km"]

                print(f"    Baseline: {baseline_error:.2f} km")

                for strength in self.strengths:
                    configuration = record["configurations"][str(strength)]

                    error = configuration["evaluation"]["top_1_error_km"]

                    print(
                        f"    Strength {strength:4.2f}: "
                        f"{error:10.2f} km | "
                        f"original rank "
                        f"{configuration['original_rank']}"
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

        baseline_metrics = None

        if records:
            baseline_metrics = asdict(
                evaluate_dataset(
                    [
                        ImageEvaluation(**record["baseline"]["evaluation"])
                        for record in records
                    ]
                )
            )

        metrics = {
            str(strength): summarize_configuration(
                records,
                strength,
            )
            for strength in self.strengths
        }

        matched_images = sum(
            record["evidence"]["geographic_match_count"] > 0 for record in records
        )

        usable_images = sum(
            record["evidence"]["has_usable_support"] for record in records
        )

        warm_times = [
            record["timings"]["pipeline_ms"]
            for record in records
            if (
                record["timings"]["geoclip_loading_ms"] == 0
                and record["timings"]["knowledge_loading_ms"] == 0
            )
        ]

        return {
            "total_samples": len(samples),
            "successful_samples": len(records),
            "failed_samples": len(failures),
            "candidate_count": self.top_k,
            "fusion_strengths": list(self.strengths),
            "reasoning_configuration": asdict(self.configuration),
            "execution_time_ms": (perf_counter() - start) * 1000,
            "baseline_metrics": baseline_metrics,
            "metrics": metrics,
            "evidence_coverage": {
                "matched_images": matched_images,
                "usable_support_images": usable_images,
                "matched_fraction": (
                    matched_images / len(records) if records else None
                ),
                "usable_support_fraction": (
                    usable_images / len(records) if records else None
                ),
            },
            "runtime": {
                "mean_pipeline_ms": (
                    mean(record["timings"]["pipeline_ms"] for record in records)
                    if records
                    else None
                ),
                "warm_sample_count": len(warm_times),
                "mean_warm_pipeline_ms": (mean(warm_times) if warm_times else None),
                "median_warm_pipeline_ms": (median(warm_times) if warm_times else None),
            },
            "records": records,
            "failures": failures,
        }
