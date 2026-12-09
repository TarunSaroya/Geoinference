import json
from dataclasses import asdict, replace

import pytest

from src.reasoning.observation import (
    GeographicObservation,
    GeographicObservationSet,
    ObservationProvenance,
)


def provenance(**overrides):
    parameters = {
        "source": "semantic_scene",
        "extractor_result_index": 2,
        "evidence_indices": (5,),
        "meta_indices": (1,),
        "correlation_id": "extractor:2:semantic:vegetation",
    }

    parameters.update(overrides)

    return ObservationProvenance(**parameters)


def observation(**overrides):
    parameters = {
        "observation_id": "meta:1",
        "family": "environment",
        "feature_type": "vegetation_presence",
        "value": {"coverage": 0.4},
        "provenance": provenance(),
        "detection_confidence": 0.9,
        "confidence_status": "model_reported",
    }

    parameters.update(overrides)

    return GeographicObservation(**parameters)


def test_valid_observation():
    item = observation()

    assert item.detection_confidence == 0.9
    assert item.has_detection_confidence
    assert item.geographic_reliability is None
    assert not item.has_geographic_reliability
    assert not item.eligible_for_scoring


def test_unknown_detection_confidence():
    item = observation(
        detection_confidence=None,
        confidence_status="not_calibrated",
    )

    assert not item.has_detection_confidence
    assert item.detection_confidence is None


def test_zero_detection_confidence_is_numeric():
    item = observation(
        detection_confidence=0.0,
    )

    assert item.has_detection_confidence


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_detection_confidence(confidence):
    with pytest.raises(ValueError):
        observation(
            detection_confidence=confidence,
        )


@pytest.mark.parametrize(
    "reliability",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_geographic_reliability(reliability):
    with pytest.raises(ValueError):
        observation(
            geographic_reliability=reliability,
            status="eligible",
        )


@pytest.mark.parametrize(
    "status",
    ["not_calibrated", "unknown"],
)
def test_unknown_confidence_rejects_numeric_value(status):
    with pytest.raises(ValueError):
        observation(
            confidence_status=status,
            detection_confidence=0.0,
        )


def test_reported_confidence_requires_value():
    with pytest.raises(ValueError):
        observation(
            detection_confidence=None,
        )


def test_eligible_observation():
    item = observation(
        geographic_reliability=0.4,
        status="eligible",
    )

    assert item.eligible_for_scoring
    assert item.has_geographic_reliability


@pytest.mark.parametrize(
    "reliability",
    [None, 0.0],
)
def test_eligible_requires_positive_reliability(reliability):
    with pytest.raises(ValueError):
        observation(
            geographic_reliability=reliability,
            status="eligible",
        )


@pytest.mark.parametrize(
    "status",
    ["unassessed", "unsupported"],
)
def test_unassessed_reliability_must_be_unknown(status):
    with pytest.raises(ValueError):
        observation(
            geographic_reliability=0.4,
            status=status,
        )


def test_rejected_observation():
    item = observation(
        geographic_reliability=0.0,
        status="rejected",
    )

    assert not item.eligible_for_scoring
    assert item.has_geographic_reliability


@pytest.mark.parametrize(
    "overrides",
    [
        {"source": ""},
        {"extractor_result_index": -1},
        {"evidence_indices": (-1,)},
        {"meta_indices": (-1,)},
        {"evidence_indices": (1, 1)},
        {"meta_indices": (2, 2)},
        {"correlation_id": ""},
        {
            "evidence_indices": (),
            "meta_indices": (),
        },
    ],
)
def test_invalid_provenance(overrides):
    with pytest.raises(ValueError):
        provenance(**overrides)


@pytest.mark.parametrize(
    "field_name",
    [
        "observation_id",
        "family",
        "feature_type",
        "reason",
    ],
)
def test_required_observation_fields(field_name):
    with pytest.raises(ValueError):
        observation(**{field_name: ""})


def test_invalid_confidence_status():
    with pytest.raises(ValueError):
        observation(
            confidence_status="invalid",
        )


def test_invalid_observation_status():
    with pytest.raises(ValueError):
        observation(status="invalid")


def test_observation_set_counts():
    first = observation()

    second = replace(
        first,
        observation_id="meta:2",
        status="eligible",
        geographic_reliability=0.5,
    )

    third = replace(
        first,
        observation_id="meta:3",
        family="road",
        status="unsupported",
        provenance=provenance(
            correlation_id="extractor:3:road",
        ),
    )

    result = GeographicObservationSet(
        observations=(first, second, third),
    )

    assert result.observation_count == 3
    assert result.eligible_count == 1
    assert result.unassessed_count == 1
    assert result.unsupported_count == 1
    assert result.correlation_group_count == 2

    assert result.family_counts == {
        "environment": 2,
        "road": 1,
    }

    assert result.get_family("road") == (third,)

    assert result.eligible_observations == (second,)


def test_duplicate_observation_identifier():
    item = observation()

    with pytest.raises(ValueError):
        GeographicObservationSet(
            observations=(item, item),
        )


def test_empty_observation_set():
    result = GeographicObservationSet()

    assert result.observation_count == 0
    assert result.eligible_count == 0
    assert result.correlation_group_count == 0
    assert result.family_counts == {}


def test_serializable_observation():
    item = observation()

    serialized = json.dumps(
        asdict(item),
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored["family"] == "environment"

    assert restored["geographic_reliability"] is None

    assert restored["provenance"]["evidence_indices"] == [5]
