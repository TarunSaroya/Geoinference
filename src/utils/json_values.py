from collections.abc import Mapping
from math import isfinite
from typing import Any

import numpy as np


def to_json_value(value: Any) -> Any:
    """
    Convert supported values into JSON-compatible Python values.

    NumPy scalars and arrays are converted without discarding
    their numeric meaning.

    Non-finite numbers and unsupported objects are rejected
    instead of silently producing invalid JSON.
    """

    if isinstance(value, np.ndarray):
        return to_json_value(value.tolist())

    if isinstance(value, np.generic):
        return to_json_value(value.item())

    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Non-finite numeric value cannot be serialized")

        return value

    if isinstance(value, str):
        return value

    if isinstance(value, Mapping):
        result = {}

        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")

            result[key] = to_json_value(item)

        return result

    if isinstance(value, (list, tuple)):
        return [to_json_value(item) for item in value]

    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")
