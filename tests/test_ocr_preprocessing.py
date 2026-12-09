import numpy as np
import pytest

from src.analysis.ocr_preprocessing import (
    preprocess_ocr_image,
)


def test_baseline_preserves_original_image():
    image = np.zeros(
        (100, 200, 3),
        dtype=np.uint8,
    )

    result = preprocess_ocr_image(
        image,
        "none",
    )

    assert result is image


def test_clahe_preserves_dimensions():
    image = np.full(
        (100, 200, 3),
        80,
        dtype=np.uint8,
    )

    result = preprocess_ocr_image(
        image,
        "clahe",
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_clahe_does_not_mutate_input():
    image = np.full(
        (100, 200, 3),
        80,
        dtype=np.uint8,
    )

    original = image.copy()

    preprocess_ocr_image(
        image,
        "clahe",
    )

    assert np.array_equal(
        image,
        original,
    )


def test_clahe_grayscale():
    image = np.full(
        (100, 200),
        80,
        dtype=np.uint8,
    )

    result = preprocess_ocr_image(
        image,
        "clahe",
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_clahe_changes_low_contrast_image():
    image = np.tile(
        np.arange(
            80,
            100,
            dtype=np.uint8,
        ),
        (100, 10),
    )

    result = preprocess_ocr_image(
        image,
        "clahe",
    )

    assert not np.array_equal(
        result,
        image,
    )


def test_invalid_method():
    image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        preprocess_ocr_image(
            image,
            "invalid",
        )


def test_empty_image():
    with pytest.raises(ValueError):
        preprocess_ocr_image(
            np.array([]),
            "none",
        )


def test_invalid_dtype():
    image = np.zeros(
        (10, 10),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        preprocess_ocr_image(
            image,
            "clahe",
        )


def test_invalid_channel_count():
    image = np.zeros(
        (10, 10, 4),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        preprocess_ocr_image(
            image,
            "clahe",
        )
