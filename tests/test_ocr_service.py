from unittest.mock import patch

import numpy as np

from src.services.ocr_configuration import (
    get_ocr_configuration,
)
from src.services.ocr_service import OCRService


def test_lazy_model_initialization():
    with patch("src.services.ocr_service.easyocr.Reader") as reader:
        OCRService(get_ocr_configuration("baseline"))

        reader.assert_not_called()


def test_baseline_reader_configuration():
    with patch("src.services.ocr_service.easyocr.Reader") as reader:
        service = OCRService(get_ocr_configuration("baseline"))

        service.reader

        reader.assert_called_once_with(
            ["en"],
            gpu=True,
        )


def test_multilingual_reader_configuration():
    with patch("src.services.ocr_service.easyocr.Reader") as reader:
        service = OCRService(get_ocr_configuration("hindi"))

        service.reader

        reader.assert_called_once_with(
            ["en", "hi"],
            gpu=True,
        )


def test_reader_reused():
    with patch("src.services.ocr_service.easyocr.Reader") as reader:
        service = OCRService()

        first = service.reader
        second = service.reader

        assert first is second

        reader.assert_called_once()


def test_read_preserves_output():
    expected = [
        (
            [
                [0, 0],
                [10, 0],
                [10, 10],
                [0, 10],
            ],
            "INDIA",
            0.9,
        )
    ]

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    with patch("src.services.ocr_service.easyocr.Reader") as reader:
        reader.return_value.readtext.return_value = expected

        service = OCRService(get_ocr_configuration("baseline"))

        result = service.read(image)

        assert result == expected

        reader.return_value.readtext.assert_called_once()

        passed_image = reader.return_value.readtext.call_args.args[0]

        assert passed_image is image


def test_enhanced_profile_preprocessing():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    with (
        patch("src.services.ocr_service.easyocr.Reader") as reader,
        patch("src.services.ocr_service.preprocess_ocr_image") as preprocess,
    ):
        enhanced = np.ones_like(image)

        preprocess.return_value = enhanced

        service = OCRService(get_ocr_configuration("enhanced"))

        service.read(image)

        preprocess.assert_called_once()

        assert preprocess.call_args.args[1] == "clahe"

        passed_image = reader.return_value.readtext.call_args.args[0]

        assert passed_image is enhanced
