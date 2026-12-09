import json
from dataclasses import asdict

import numpy as np
import pytest

from src.core.meta import GeographicMeta
from src.reasoning.observation import (
    GeographicObservation,
    ObservationProvenance,
)
from src.reasoning.observation_builder import (
    GeographicObservationBuilder,
)
from src.utils.json_values import to_json_value


@pytest.mark.parametrize(
    ("value", "expected", "expected_type"),
    [
        (np.int32(12), 12, int),
        (np.int64(42), 42, int),
        (np.uint8(255), 255, int),
        (np.float32(0.5), 0.5, float),
        (np.float64(0.75), 0.75, float),
        (np.bool_(True), True, bool),
        (np.str_("road"), "road", str),
    ],
)
def test_numpy_scalar_conversion(
    value,
    expected,
    expected_type,
):
    result = to_json_value(value)

    assert result == expected

    assert type(result) is expected_type


@pytest.mark.parametrize(
    "value",
    [None, True, False, 12, 0.5, "road"],
)
def test_native_values_preserved(value):
    result = to_json_value(value)

    assert result == value

    assert type(result) is type(value)


def test_numpy_array_conversion():
    value = np.array(
        [[1, 2], [3, 4]],
        dtype=np.int32,
    )

    result = to_json_value(value)

    assert result == [[1, 2], [3, 4]]

    assert type(result[0][0]) is int


def test_zero_dimensional_array():
    value = np.array(
        7,
        dtype=np.int32,
    )

    result = to_json_value(value)

    assert result == 7

    assert type(result) is int


def test_nested_numpy_values():
    value = {
        "coordinates": (
            np.int32(12),
            np.int32(24),
        ),
        "measurements": [
            {
                "confidence": np.float32(0.5),
                "valid": np.bool_(True),
            }
        ],
    }

    result = to_json_value(value)

    assert result == {
        "coordinates": [12, 24],
        "measurements": [
            {
                "confidence": 0.5,
                "valid": True,
            }
        ],
    }

    json.dumps(
        result,
        allow_nan=False,
    )


def test_conversion_creates_independent_values():
    original = {
        "nested": {
            "values": [1, 2],
        },
    }

    result = to_json_value(original)

    original["nested"]["values"].append(3)

    assert result == {
        "nested": {
            "values": [1, 2],
        },
    }


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("nan"),
        np.float64("inf"),
    ],
)
def test_nonfinite_values_rejected(value):
    with pytest.raises(
        ValueError,
        match="Non-finite",
    ):
        to_json_value(value)


def test_nested_nonfinite_value_rejected():
    with pytest.raises(ValueError):
        to_json_value(
            {
                "values": [
                    np.float32("nan"),
                ],
            }
        )


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {1, 2},
        complex(1, 2),
    ],
)
def test_unsupported_values_rejected(value):
    with pytest.raises(TypeError):
        to_json_value(value)


def test_nonstring_mapping_key_rejected():
    with pytest.raises(
        TypeError,
        match="keys must be strings",
    ):
        to_json_value({1: "value"})


def test_observation_normalizes_numpy_payload():
    item = GeographicObservation(
        observation_id="meta:0",
        family="infrastructure",
        feature_type="overhead_wire_candidates",
        value={
            "length": np.float32(12.5),
            "count": np.int32(3),
        },
        provenance=ObservationProvenance(
            source="wiring",
            extractor_result_index=5,
            meta_indices=(0,),
            correlation_id="extractor:5:wiring",
        ),
        detection_confidence=None,
        confidence_status="not_calibrated",
        spatial={
            "start": (
                np.int32(10),
                np.int32(20),
            ),
            "end": np.array(
                [30, 40],
                dtype=np.int32,
            ),
        },
    )

    assert item.value == {
        "length": 12.5,
        "count": 3,
    }

    assert item.spatial == {
        "start": [10, 20],
        "end": [30, 40],
    }

    json.dumps(
        asdict(item),
        allow_nan=False,
    )


def test_observation_normalizes_confidence():
    item = GeographicObservation(
        observation_id="evidence:0",
        family="environment",
        feature_type="vegetation_presence",
        value=True,
        provenance=ObservationProvenance(
            source="semantic_scene",
            extractor_result_index=2,
            evidence_indices=(0,),
            correlation_id="extractor:2:semantic:vegetation",
        ),
        detection_confidence=np.float32(0.5),
        confidence_status="model_reported",
        geographic_reliability=np.float32(0.25),
        status="eligible",
    )

    assert type(item.detection_confidence) is float

    assert type(item.geographic_reliability) is float

    json.dumps(
        asdict(item),
        allow_nan=False,
    )


def test_realistic_wiring_meta_serialization():
    meta = GeographicMeta(
        meta_type="overhead_wire_candidates",
        observation="Potential overhead-line segment detected",
        confidence=0.0,
        geographic_relevance="high",
        source="wiring",
        spatial={
            "start": (
                np.int32(100),
                np.int32(200),
            ),
            "end": (
                np.int32(300),
                np.int32(400),
            ),
        },
        metadata={
            "length_pixels": np.float32(282.5),
            "angle_degrees": np.float64(45.0),
            "confidence_status": "not_calibrated",
        },
    )

    result = GeographicObservationBuilder().build(
        evidence=[],
        metas=[meta],
        extractor_result_index=5,
    )

    item = result.observations[0]

    assert item.detection_confidence is None

    serialized = json.dumps(
        asdict(result),
        allow_nan=False,
    )

    restored = json.loads(serialized)

    observation = restored["observations"][0]

    assert observation["spatial"]["start"] == [100, 200]

    assert observation["spatial"]["end"] == [300, 400]

    assert observation["value"]["measurements"]["length_pixels"] == 282.5

    assert observation["geographic_reliability"] is None
