from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.knowledge.text_normalizer import normalize_place_name


@dataclass(frozen=True, slots=True)
class BinaryClassificationMetrics:
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    def __post_init__(self) -> None:
        counts = (
            self.true_positives,
            self.false_positives,
            self.false_negatives,
            self.true_negatives,
        )

        if any(count < 0 for count in counts):
            raise ValueError("Classification counts must be non-negative")

    @property
    def sample_count(self) -> int:
        return (
            self.true_positives
            + self.false_positives
            + self.false_negatives
            + self.true_negatives
        )

    @property
    def precision(self) -> float | None:
        denominator = self.true_positives + self.false_positives

        return self.true_positives / denominator if denominator else None

    @property
    def recall(self) -> float | None:
        denominator = self.true_positives + self.false_negatives

        return self.true_positives / denominator if denominator else None

    @property
    def specificity(self) -> float | None:
        denominator = self.true_negatives + self.false_positives

        return self.true_negatives / denominator if denominator else None

    @property
    def false_positive_rate(self) -> float | None:
        denominator = self.false_positives + self.true_negatives

        return self.false_positives / denominator if denominator else None

    @property
    def false_negative_rate(self) -> float | None:
        denominator = self.false_negatives + self.true_positives

        return self.false_negatives / denominator if denominator else None

    @property
    def accuracy(self) -> float | None:
        if not self.sample_count:
            return None

        return (self.true_positives + self.true_negatives) / self.sample_count

    @property
    def f1(self) -> float | None:
        denominator = (
            2 * self.true_positives + self.false_positives + self.false_negatives
        )

        return 2 * self.true_positives / denominator if denominator else None


def evaluate_binary_classification(
    references: Sequence[bool],
    predictions: Sequence[bool],
) -> BinaryClassificationMetrics:
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction counts must match")

    counts = Counter(zip(references, predictions, strict=True))

    return BinaryClassificationMetrics(
        true_positives=counts[(True, True)],
        false_positives=counts[(False, True)],
        false_negatives=counts[(True, False)],
        true_negatives=counts[(False, False)],
    )


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]

    @property
    def sample_count(self) -> int:
        return sum(sum(row) for row in self.counts)

    @property
    def correct_count(self) -> int:
        return sum(self.counts[index][index] for index in range(len(self.labels)))

    @property
    def accuracy(self) -> float | None:
        if not self.sample_count:
            return None

        return self.correct_count / self.sample_count

    def metrics_for_label(
        self,
        label: str,
    ) -> BinaryClassificationMetrics:
        if label not in self.labels:
            raise ValueError(f"Unknown label: {label}")

        index = self.labels.index(label)

        true_positives = self.counts[index][index]

        false_negatives = sum(self.counts[index]) - true_positives

        false_positives = sum(row[index] for row in self.counts) - true_positives

        true_negatives = (
            self.sample_count - true_positives - false_negatives - false_positives
        )

        return BinaryClassificationMetrics(
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            true_negatives=true_negatives,
        )


def build_confusion_matrix(
    references: Sequence[str],
    predictions: Sequence[str],
    labels: Sequence[str],
) -> ConfusionMatrix:
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction counts must match")

    ordered_labels = tuple(labels)

    if not ordered_labels:
        raise ValueError("At least one label is required")

    if len(set(ordered_labels)) != len(ordered_labels):
        raise ValueError("Labels must be unique")

    indices = {label: index for index, label in enumerate(ordered_labels)}

    matrix = [[0] * len(ordered_labels) for _ in ordered_labels]

    for reference, prediction in zip(
        references,
        predictions,
        strict=True,
    ):
        if reference not in indices:
            raise ValueError(f"Unknown reference label: {reference}")

        if prediction not in indices:
            raise ValueError(f"Unknown prediction label: {prediction}")

        matrix[indices[reference]][indices[prediction]] += 1

    return ConfusionMatrix(
        labels=ordered_labels,
        counts=tuple(tuple(row) for row in matrix),
    )


@dataclass(frozen=True, slots=True)
class GeographicEntityKey:
    entity_type: str
    country_code: str
    name: str
    entity_id: str | None = None

    def __post_init__(self) -> None:
        if self.entity_type not in {
            "country",
            "administrative_region",
            "populated_place",
        }:
            raise ValueError("Unsupported geographic entity type")

        country_code = self.country_code.strip().upper()

        if (
            len(country_code) != 2
            or not country_code.isascii()
            or not country_code.isalpha()
        ):
            raise ValueError("Invalid country code")

        normalized_name = normalize_place_name(self.name)

        if not normalized_name:
            raise ValueError("Entity name must not be empty")

        object.__setattr__(
            self,
            "country_code",
            country_code,
        )

        object.__setattr__(
            self,
            "name",
            normalized_name,
        )

        if self.entity_id is not None:
            entity_id = self.entity_id.strip()

            if not entity_id:
                raise ValueError("Entity ID must not be empty")

            object.__setattr__(
                self,
                "entity_id",
                entity_id,
            )


def entities_match(
    reference: GeographicEntityKey,
    prediction: GeographicEntityKey,
) -> bool:
    if reference.entity_type != prediction.entity_type:
        return False

    if reference.country_code != prediction.country_code:
        return False

    if reference.entity_type == "country":
        return True

    if reference.entity_id is not None and prediction.entity_id is not None:
        return reference.entity_id == prediction.entity_id

    return reference.name == prediction.name


def _identity_key(
    entity: GeographicEntityKey,
) -> tuple[str, str, str, str]:
    if entity.entity_type == "country":
        return (
            entity.entity_type,
            entity.country_code,
            "country",
            entity.country_code,
        )

    if entity.entity_id is not None:
        return (
            entity.entity_type,
            entity.country_code,
            "id",
            entity.entity_id,
        )

    return (
        entity.entity_type,
        entity.country_code,
        "name",
        entity.name,
    )


def unique_entities(
    entities: Sequence[GeographicEntityKey],
) -> tuple[GeographicEntityKey, ...]:
    unique: dict[
        tuple[str, str, str, str],
        GeographicEntityKey,
    ] = {}

    for entity in entities:
        unique.setdefault(
            _identity_key(entity),
            entity,
        )

    return tuple(unique.values())


@dataclass(frozen=True, slots=True)
class GeographicEntityEvaluation:
    matched_pairs: tuple[
        tuple[GeographicEntityKey, GeographicEntityKey],
        ...,
    ]
    false_positive_entities: tuple[GeographicEntityKey, ...]
    false_negative_entities: tuple[GeographicEntityKey, ...]

    @property
    def true_positives(self) -> int:
        return len(self.matched_pairs)

    @property
    def false_positives(self) -> int:
        return len(self.false_positive_entities)

    @property
    def false_negatives(self) -> int:
        return len(self.false_negative_entities)

    @property
    def precision(self) -> float | None:
        denominator = self.true_positives + self.false_positives

        return self.true_positives / denominator if denominator else None

    @property
    def recall(self) -> float | None:
        denominator = self.true_positives + self.false_negatives

        return self.true_positives / denominator if denominator else None

    @property
    def f1(self) -> float | None:
        denominator = (
            2 * self.true_positives + self.false_positives + self.false_negatives
        )

        return 2 * self.true_positives / denominator if denominator else None


def evaluate_geographic_entities(
    references: Sequence[GeographicEntityKey],
    predictions: Sequence[GeographicEntityKey],
) -> GeographicEntityEvaluation:
    references = unique_entities(references)
    predictions = unique_entities(predictions)

    adjacency = {
        reference_index: [
            prediction_index
            for prediction_index, prediction in enumerate(predictions)
            if entities_match(reference, prediction)
        ]
        for reference_index, reference in enumerate(references)
    }

    owners: dict[int, int] = {}

    def augment(
        reference_index: int,
        visited: set[int],
    ) -> bool:
        for prediction_index in adjacency[reference_index]:
            if prediction_index in visited:
                continue

            visited.add(prediction_index)

            owner = owners.get(prediction_index)

            if owner is None or augment(owner, visited):
                owners[prediction_index] = reference_index
                return True

        return False

    for reference_index in sorted(
        range(len(references)),
        key=lambda index: (len(adjacency[index]), index),
    ):
        augment(reference_index, set())

    pairs = tuple(
        (
            references[reference_index],
            predictions[prediction_index],
        )
        for prediction_index, reference_index in sorted(
            owners.items(),
            key=lambda item: item[1],
        )
    )

    matched_references = set(owners.values())
    matched_predictions = set(owners)

    return GeographicEntityEvaluation(
        matched_pairs=pairs,
        false_positive_entities=tuple(
            entity
            for index, entity in enumerate(predictions)
            if index not in matched_predictions
        ),
        false_negative_entities=tuple(
            entity
            for index, entity in enumerate(references)
            if index not in matched_references
        ),
    )
