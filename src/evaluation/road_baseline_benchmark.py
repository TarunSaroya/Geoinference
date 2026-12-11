from collections import Counter
from dataclasses import dataclass
from statistics import mean, median
from time import perf_counter

from src.evaluation.road_annotation import RoadAnnotationDataset
from src.evaluation.road_baseline_adapter import (
    BASELINE_NAME,
    UNSUPPORTED_FEATURES,
    RoadBaselineImageEvaluation,
    adapt_road_baseline,
    evaluate_road_baseline,
)
from src.evaluation.road_candidate_aggregation import (
    DatasetRoadCandidateEvaluation,
    evaluate_dataset_road_candidates,
)
from src.evaluation.road_candidate_metrics import (
    ImageRoadCandidateEvaluation,
    RoadCandidateConfiguration,
    evaluate_road_candidates,
    extract_road_marking_candidates,
)
from src.evaluation.road_categorical_metrics import (
    DatasetRoadCategoricalEvaluation,
    RoadCategoricalConfiguration,
    evaluate_dataset_road_categorical,
)
from src.evaluation.road_spatial_metrics import ImageDimensions
from src.extractors.road import RoadExtractor
from src.utils.image_loader import ImageLoader


@dataclass(frozen=True, slots=True)
class RoadBenchmarkFailure:
    image_id: str
    stage: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class RoadBaselineBenchmarkResult:
    source_split: str
    configuration: RoadCategoricalConfiguration
    requested_image_count: int
    evaluations: tuple[RoadBaselineImageEvaluation, ...]
    failures: tuple[RoadBenchmarkFailure, ...]
    execution_time_ms: float
    candidate_configuration: RoadCandidateConfiguration
    candidate_evaluations: tuple[ImageRoadCandidateEvaluation, ...]

    def __post_init__(self) -> None:
        if self.requested_image_count <= 0:
            raise ValueError("Benchmark requires at least one image")

        if len(self.evaluations) + len(self.failures) != self.requested_image_count:
            raise ValueError("Benchmark image accounting is inconsistent")

        identifiers = [evaluation.image_id for evaluation in self.evaluations]

        identifiers.extend(failure.image_id for failure in self.failures)

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate benchmark image identities")

        for evaluation in self.evaluations:
            if evaluation.categorical.configuration != self.configuration:
                raise ValueError("Benchmark configuration mismatch")

        baseline_ids = tuple(evaluation.image_id for evaluation in self.evaluations)

        candidate_ids = tuple(
            evaluation.image_id for evaluation in self.candidate_evaluations
        )

        if baseline_ids != candidate_ids:
            raise ValueError("Candidate evaluation image identities mismatch")

        for baseline, candidate in zip(
            self.evaluations,
            self.candidate_evaluations,
            strict=True,
        ):
            if candidate.configuration != self.candidate_configuration:
                raise ValueError("Candidate configuration mismatch")

            if baseline.spatial.dimensions != candidate.dimensions:
                raise ValueError("Candidate image dimensions mismatch")

            if (
                baseline.prediction.diagnostics.marking_candidate_count
                != candidate.candidate_count
            ):
                raise ValueError("Candidate diagnostic count mismatch")

    @property
    def source(self) -> str:
        return BASELINE_NAME

    @property
    def unsupported_features(self) -> tuple[str, ...]:
        return UNSUPPORTED_FEATURES

    @property
    def successful_image_count(self) -> int:
        return len(self.evaluations)

    @property
    def failed_image_count(self) -> int:
        return len(self.failures)

    @property
    def completion_rate(self) -> float:
        return self.successful_image_count / self.requested_image_count

    @property
    def is_complete(self) -> bool:
        return self.failed_image_count == 0

    @property
    def categorical(
        self,
    ) -> DatasetRoadCategoricalEvaluation | None:
        if not self.evaluations:
            return None

        return evaluate_dataset_road_categorical(
            tuple(evaluation.categorical for evaluation in self.evaluations)
        )

    @property
    def candidates(
        self,
    ) -> DatasetRoadCandidateEvaluation | None:
        if not self.candidate_evaluations:
            return None

        return evaluate_dataset_road_candidates(self.candidate_evaluations)

    @property
    def road_status_counts(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    evaluation.spatial.road_status for evaluation in self.evaluations
                ).items()
            )
        )

    @property
    def marking_status_counts(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(
                    evaluation.spatial.marking_status for evaluation in self.evaluations
                ).items()
            )
        )

    @property
    def failure_stage_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(failure.stage for failure in self.failures).items()))

    @property
    def total_line_count(self) -> int:
        return sum(
            evaluation.prediction.diagnostics.line_count
            for evaluation in self.evaluations
        )

    @property
    def total_marking_candidate_count(self) -> int:
        return sum(
            evaluation.prediction.diagnostics.marking_candidate_count
            for evaluation in self.evaluations
        )

    @property
    def images_with_lines(self) -> int:
        return sum(
            evaluation.prediction.diagnostics.has_detected_lines
            for evaluation in self.evaluations
        )

    @property
    def images_with_marking_candidates(self) -> int:
        return sum(
            evaluation.prediction.diagnostics.has_marking_candidates
            for evaluation in self.evaluations
        )

    @property
    def extraction_times_ms(self) -> tuple[float, ...]:
        return tuple(evaluation.execution_time_ms for evaluation in self.evaluations)

    @property
    def total_extraction_time_ms(self) -> float:
        return sum(self.extraction_times_ms)

    @property
    def mean_extraction_time_ms(self) -> float | None:
        if not self.evaluations:
            return None

        return mean(self.extraction_times_ms)

    @property
    def median_extraction_time_ms(self) -> float | None:
        if not self.evaluations:
            return None

        return median(self.extraction_times_ms)


class RoadBaselineBenchmark:
    """Execute and evaluate the isolated legacy road extractor."""

    def __init__(
        self,
        configuration: RoadCategoricalConfiguration | None = None,
        extractor: RoadExtractor | None = None,
        candidate_configuration: RoadCandidateConfiguration | None = None,
    ) -> None:
        self.configuration = configuration or RoadCategoricalConfiguration()

        self.candidate_configuration = (
            candidate_configuration or RoadCandidateConfiguration()
        )

        self.extractor = extractor if extractor is not None else RoadExtractor()

    def run(
        self,
        dataset: RoadAnnotationDataset,
    ) -> RoadBaselineBenchmarkResult:
        records = dataset.require_verified_records()

        evaluations: list[RoadBaselineImageEvaluation] = []

        candidate_evaluations: list[ImageRoadCandidateEvaluation] = []

        failures: list[RoadBenchmarkFailure] = []

        benchmark_start = perf_counter()

        for annotation in records:
            stage = "image_loading"

            try:
                image = ImageLoader.load(str(annotation.image_path))

                dimensions = ImageDimensions(
                    width=image.width,
                    height=image.height,
                )

                stage = "extraction"

                extraction_start = perf_counter()

                result = self.extractor.extract(image)

                extraction_time_ms = (perf_counter() - extraction_start) * 1000.0

                if not result.success:
                    message = "; ".join(result.warnings)

                    failures.append(
                        RoadBenchmarkFailure(
                            image_id=annotation.image_id,
                            stage=stage,
                            error_type="UnsuccessfulExtraction",
                            message=(
                                message or "Road extractor returned success=False"
                            ),
                        )
                    )

                    continue

                stage = "adaptation"

                prediction = adapt_road_baseline(
                    result,
                    execution_time_ms=extraction_time_ms,
                )

                stage = "evaluation"

                evaluation = evaluate_road_baseline(
                    annotation=annotation,
                    dimensions=dimensions,
                    prediction=prediction,
                    configuration=self.configuration,
                )

                stage = "candidate_adaptation"

                candidates = extract_road_marking_candidates(
                    result,
                    dimensions,
                )

                if len(candidates) != prediction.diagnostics.marking_candidate_count:
                    raise ValueError("Candidate diagnostic count mismatch")

                stage = "candidate_evaluation"

                candidate_evaluation = evaluate_road_candidates(
                    annotation=annotation,
                    dimensions=dimensions,
                    candidates=candidates,
                    configuration=self.candidate_configuration,
                )

                if candidate_evaluation.image_id != evaluation.image_id:
                    raise ValueError("Candidate evaluation image identity mismatch")

                evaluations.append(evaluation)
                candidate_evaluations.append(candidate_evaluation)

            except Exception as error:
                failures.append(
                    RoadBenchmarkFailure(
                        image_id=annotation.image_id,
                        stage=stage,
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )

        execution_time_ms = (perf_counter() - benchmark_start) * 1000.0

        return RoadBaselineBenchmarkResult(
            source_split=dataset.source_split,
            configuration=self.configuration,
            requested_image_count=len(records),
            evaluations=tuple(evaluations),
            failures=tuple(failures),
            execution_time_ms=execution_time_ms,
            candidate_configuration=self.candidate_configuration,
            candidate_evaluations=tuple(candidate_evaluations),
        )
