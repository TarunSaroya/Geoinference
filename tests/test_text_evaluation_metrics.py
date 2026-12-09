import pytest

from src.evaluation.text_evaluation_metrics import (
    BinaryClassificationMetrics,
    GeographicEntityKey,
    build_confusion_matrix,
    entities_match,
    evaluate_binary_classification,
    evaluate_geographic_entities,
    unique_entities,
)


def entity(
    name="India",
    country_code="IN",
    entity_type="country",
    entity_id=None,
):
    return GeographicEntityKey(
        entity_type=entity_type,
        country_code=country_code,
        name=name,
        entity_id=entity_id,
    )


def test_binary_classification_counts():
    result = evaluate_binary_classification(
        [True, False, True, False],
        [True, True, False, False],
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.true_negatives == 1
    assert result.sample_count == 4


def test_binary_classification_metrics():
    result = BinaryClassificationMetrics(
        true_positives=8,
        false_positives=2,
        false_negatives=2,
        true_negatives=8,
    )

    assert result.precision == 0.8
    assert result.recall == 0.8
    assert result.f1 == 0.8
    assert result.accuracy == 0.8
    assert result.specificity == 0.8
    assert result.false_positive_rate == 0.2
    assert result.false_negative_rate == 0.2


def test_empty_binary_classification():
    result = evaluate_binary_classification([], [])

    assert result.sample_count == 0
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None
    assert result.accuracy is None


def test_no_predicted_positives():
    result = evaluate_binary_classification(
        [True, False],
        [False, False],
    )

    assert result.precision is None
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_no_actual_positives():
    result = evaluate_binary_classification(
        [False, False],
        [True, False],
    )

    assert result.precision == 0.0
    assert result.recall is None
    assert result.false_positive_rate == 0.5


def test_negative_classification_counts_rejected():
    with pytest.raises(ValueError):
        BinaryClassificationMetrics(-1, 0, 0, 0)


def test_binary_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_binary_classification(
            [True],
            [],
        )


def test_confusion_matrix():
    result = build_confusion_matrix(
        references=["direct", "none", "direct"],
        predictions=["direct", "direct", "none"],
        labels=["direct", "none"],
    )

    assert result.counts == ((1, 1), (1, 0))
    assert result.sample_count == 3
    assert result.correct_count == 1
    assert result.accuracy == pytest.approx(1 / 3)


def test_confusion_matrix_label_metrics():
    result = build_confusion_matrix(
        references=["direct", "none", "direct"],
        predictions=["direct", "direct", "none"],
        labels=["direct", "none"],
    )

    metrics = result.metrics_for_label("direct")

    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_negatives == 0


def test_multiclass_confusion_matrix():
    result = build_confusion_matrix(
        references=["direct", "indirect", "none"],
        predictions=["direct", "none", "none"],
        labels=["direct", "indirect", "none"],
    )

    assert result.counts == (
        (1, 0, 0),
        (0, 0, 1),
        (0, 0, 1),
    )

    assert result.accuracy == pytest.approx(2 / 3)


def test_empty_confusion_matrix():
    result = build_confusion_matrix(
        [],
        [],
        ["direct", "none"],
    )

    assert result.counts == ((0, 0), (0, 0))
    assert result.accuracy is None


def test_unknown_reference_label():
    with pytest.raises(ValueError):
        build_confusion_matrix(
            ["unknown"],
            ["direct"],
            ["direct", "none"],
        )


def test_unknown_prediction_label():
    with pytest.raises(ValueError):
        build_confusion_matrix(
            ["direct"],
            ["unknown"],
            ["direct", "none"],
        )


def test_duplicate_labels_rejected():
    with pytest.raises(ValueError):
        build_confusion_matrix(
            [],
            [],
            ["direct", "direct"],
        )


def test_empty_labels_rejected():
    with pytest.raises(ValueError):
        build_confusion_matrix([], [], [])


def test_confusion_matrix_length_mismatch():
    with pytest.raises(ValueError):
        build_confusion_matrix(
            ["direct"],
            [],
            ["direct"],
        )


def test_unknown_metrics_label():
    result = build_confusion_matrix(
        [],
        [],
        ["direct"],
    )

    with pytest.raises(ValueError):
        result.metrics_for_label("unknown")


def test_country_entity_matching():
    reference = entity("India", "IN")
    prediction = entity("भारत", "IN")

    assert entities_match(reference, prediction)


def test_country_code_normalization():
    assert entity(country_code=" in ").country_code == "IN"


def test_different_countries_do_not_match():
    assert not entities_match(
        entity("India", "IN"),
        entity("India", "GM"),
    )


def test_different_entity_types_do_not_match():
    assert not entities_match(
        entity("India", "IN", "country"),
        entity("India", "IN", "populated_place"),
    )


def test_locality_name_matching():
    assert entities_match(
        entity(
            "São Paulo",
            "BR",
            "populated_place",
        ),
        entity(
            "SAO PAULO",
            "BR",
            "populated_place",
        ),
    )


def test_locality_id_matching():
    assert entities_match(
        entity(
            "Capim Grosso",
            "BR",
            "populated_place",
            "3467272",
        ),
        entity(
            "Alternate Name",
            "BR",
            "populated_place",
            "3467272",
        ),
    )


def test_conflicting_ids_do_not_match():
    assert not entities_match(
        entity(
            "Springfield",
            "US",
            "populated_place",
            "1",
        ),
        entity(
            "Springfield",
            "US",
            "populated_place",
            "2",
        ),
    )


def test_missing_id_allows_name_fallback():
    assert entities_match(
        entity(
            "Capim Grosso",
            "BR",
            "populated_place",
            "3467272",
        ),
        entity(
            "Capim Grosso",
            "BR",
            "populated_place",
        ),
    )


@pytest.mark.parametrize(
    "country_code",
    ["", "IND", "12", "I", "भारत"],
)
def test_invalid_country_code(country_code):
    with pytest.raises(ValueError):
        entity(country_code=country_code)


def test_invalid_entity_type():
    with pytest.raises(ValueError):
        entity(entity_type="unknown")


def test_empty_entity_name():
    with pytest.raises(ValueError):
        entity(name="")


def test_empty_entity_id():
    with pytest.raises(ValueError):
        entity(entity_id=" ")


def test_country_deduplication():
    result = unique_entities(
        [
            entity("India", "IN"),
            entity("भारत", "IN"),
        ]
    )

    assert len(result) == 1


def test_locality_id_deduplication():
    result = unique_entities(
        [
            entity(
                "Capim Grosso",
                "BR",
                "populated_place",
                "3467272",
            ),
            entity(
                "Alternate Name",
                "BR",
                "populated_place",
                "3467272",
            ),
        ]
    )

    assert len(result) == 1


def test_distinct_same_name_localities_preserved():
    result = unique_entities(
        [
            entity(
                "Springfield",
                "US",
                "populated_place",
                "1",
            ),
            entity(
                "Springfield",
                "US",
                "populated_place",
                "2",
            ),
        ]
    )

    assert len(result) == 2


def test_perfect_entity_evaluation():
    result = evaluate_geographic_entities(
        [entity()],
        [entity()],
    )

    assert result.true_positives == 1
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0


def test_wrong_entity_evaluation():
    result = evaluate_geographic_entities(
        [entity("India", "IN")],
        [entity("India", "GM")],
    )

    assert result.true_positives == 0
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_empty_entity_evaluation():
    result = evaluate_geographic_entities([], [])

    assert result.true_positives == 0
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert result.precision is None
    assert result.recall is None
    assert result.f1 is None


def test_missing_entity_prediction():
    result = evaluate_geographic_entities(
        [entity()],
        [],
    )

    assert result.false_negatives == 1
    assert result.precision is None
    assert result.recall == 0.0


def test_spurious_entity_prediction():
    result = evaluate_geographic_entities(
        [],
        [
            entity(
                "Mulberry",
                "US",
                "populated_place",
            )
        ],
    )

    assert result.false_positives == 1
    assert result.precision == 0.0
    assert result.recall is None


def test_repeated_country_not_double_counted():
    result = evaluate_geographic_entities(
        [
            entity("India", "IN"),
            entity("भारत", "IN"),
        ],
        [
            entity("India", "IN"),
            entity("India", "IN"),
        ],
    )

    assert result.true_positives == 1
    assert result.false_positives == 0
    assert result.false_negatives == 0


def test_entity_alternatives_count_as_false_positives():
    result = evaluate_geographic_entities(
        [entity("India", "IN")],
        [
            entity("India", "IN"),
            entity("India", "GM", "populated_place"),
            entity("Indija", "RS", "populated_place"),
        ],
    )

    assert result.true_positives == 1
    assert result.false_positives == 2
    assert result.recall == 1.0
    assert result.precision == pytest.approx(1 / 3)
    assert result.f1 == pytest.approx(0.5)


def test_entity_matching_maximizes_cardinality():
    references = [
        entity(
            "Springfield",
            "US",
            "populated_place",
        ),
        entity(
            "Springfield",
            "US",
            "populated_place",
            "1",
        ),
    ]

    predictions = [
        entity(
            "Springfield",
            "US",
            "populated_place",
            "1",
        ),
        entity(
            "Springfield",
            "US",
            "populated_place",
            "2",
        ),
    ]

    result = evaluate_geographic_entities(
        references,
        predictions,
    )

    assert result.true_positives == 2
    assert result.false_positives == 0
    assert result.false_negatives == 0
