from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from src.evaluation.road_candidate_metrics import (
    ImageRoadCandidateEvaluation,
    RoadCandidateConfiguration,
)


def _ratio(
    numerator: float,
    denominator: float,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


@dataclass(frozen=True, slots=True)
class DatasetRoadCandidateEvaluation:
    configuration: RoadCandidateConfiguration
    evaluations: tuple[ImageRoadCandidateEvaluation, ...]

    def __post_init__(self) -> None:
        if not self.evaluations:
            raise ValueError("Candidate aggregation requires at least one image")

        identifiers = [evaluation.image_id for evaluation in self.evaluations]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate candidate evaluation image IDs")

        for evaluation in self.evaluations:
            if evaluation.configuration != self.configuration:
                raise ValueError("Candidate evaluation configuration mismatch")

    @property
    def image_count(self) -> int:
        return len(self.evaluations)

    @property
    def evaluated_images(
        self,
    ) -> tuple[ImageRoadCandidateEvaluation, ...]:
        return tuple(
            evaluation for evaluation in self.evaluations if evaluation.is_evaluated
        )

    @property
    def evaluated_image_count(self) -> int:
        return len(self.evaluated_images)

    @property
    def excluded_image_count(self) -> int:
        return self.image_count - self.evaluated_image_count

    @property
    def evaluation_coverage(self) -> float:
        return self.evaluated_image_count / self.image_count

    @property
    def status_counts(self) -> dict[str, int]:
        return dict(
            sorted(
                Counter(evaluation.status for evaluation in self.evaluations).items()
            )
        )

    @property
    def total_candidate_count(self) -> int:
        return sum(evaluation.candidate_count for evaluation in self.evaluations)

    @property
    def evaluated_candidate_count(self) -> int:
        return sum(evaluation.candidate_count for evaluation in self.evaluated_images)

    @property
    def excluded_candidate_count(self) -> int:
        return self.total_candidate_count - self.evaluated_candidate_count

    @property
    def supported_candidate_count(self) -> int:
        return sum(
            evaluation.supported_candidate_count or 0
            for evaluation in self.evaluated_images
        )

    @property
    def unsupported_candidate_count(self) -> int:
        return self.evaluated_candidate_count - self.supported_candidate_count

    @property
    def candidate_precision(self) -> float | None:
        return _ratio(
            self.supported_candidate_count,
            self.evaluated_candidate_count,
        )

    @property
    def annotation_marking_count(self) -> int:
        return sum(
            evaluation.annotation_marking_count or 0
            for evaluation in self.evaluated_images
        )

    @property
    def recalled_marking_count(self) -> int:
        return sum(
            evaluation.recalled_marking_count or 0
            for evaluation in self.evaluated_images
        )

    @property
    def missed_marking_count(self) -> int:
        return self.annotation_marking_count - self.recalled_marking_count

    @property
    def marking_instance_recall(self) -> float | None:
        return _ratio(
            self.recalled_marking_count,
            self.annotation_marking_count,
        )

    @property
    def annotation_length_pixels(self) -> float:
        return sum(
            evaluation.annotation_length_pixels for evaluation in self.evaluated_images
        )

    @property
    def covered_length_pixels(self) -> float:
        return sum(
            evaluation.covered_length_pixels for evaluation in self.evaluated_images
        )

    @property
    def centerline_coverage(self) -> float | None:
        return _ratio(
            self.covered_length_pixels,
            self.annotation_length_pixels,
        )

    @property
    def mean_image_centerline_coverage(self) -> float | None:
        values = [
            coverage
            for evaluation in self.evaluated_images
            if (coverage := evaluation.centerline_coverage) is not None
        ]

        if not values:
            return None

        return mean(values)

    @property
    def mean_candidate_image_coverage(self) -> float:
        return mean(
            evaluation.candidate_image_coverage for evaluation in self.evaluations
        )

    @property
    def mean_evaluated_candidate_image_coverage(
        self,
    ) -> float | None:
        if not self.evaluated_images:
            return None

        return mean(
            evaluation.candidate_image_coverage for evaluation in self.evaluated_images
        )

    @property
    def images_with_candidates(self) -> int:
        return sum(evaluation.candidate_count > 0 for evaluation in self.evaluations)

    @property
    def positive_reference_image_count(self) -> int:
        return sum(
            (evaluation.annotation_marking_count or 0) > 0
            for evaluation in self.evaluated_images
        )

    @property
    def negative_reference_image_count(self) -> int:
        return self.evaluated_image_count - self.positive_reference_image_count

    @property
    def correctly_empty_image_count(self) -> int:
        return sum(
            evaluation.is_correctly_empty for evaluation in self.evaluated_images
        )

    @property
    def negative_images_with_candidates(self) -> int:
        return sum(
            evaluation.annotation_marking_count == 0 and evaluation.candidate_count > 0
            for evaluation in self.evaluated_images
        )

    @property
    def positive_images_without_candidates(self) -> int:
        return sum(
            (evaluation.annotation_marking_count or 0) > 0
            and evaluation.candidate_count == 0
            for evaluation in self.evaluated_images
        )

    @property
    def correctly_empty_rate(self) -> float | None:
        return _ratio(
            self.correctly_empty_image_count,
            self.negative_reference_image_count,
        )


def evaluate_dataset_road_candidates(
    evaluations: Sequence[ImageRoadCandidateEvaluation],
) -> DatasetRoadCandidateEvaluation:
    evaluations = tuple(evaluations)

    if not evaluations:
        raise ValueError("Candidate aggregation requires at least one image")

    return DatasetRoadCandidateEvaluation(
        configuration=evaluations[0].configuration,
        evaluations=evaluations,
    )
