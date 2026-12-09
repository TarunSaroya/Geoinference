from threading import Lock

import easyocr
import numpy as np

from src.analysis.ocr_preprocessing import (
    preprocess_ocr_image,
)
from src.services.ocr_configuration import (
    OCRConfiguration,
    load_ocr_configuration,
)


class OCRService:
    """
    Long-lived OCR service with configurable recognition.
    """

    def __init__(
        self,
        configuration: OCRConfiguration | None = None,
    ) -> None:
        self.configuration = configuration or load_ocr_configuration()

        self._reader = None
        self._lock = Lock()

    @property
    def reader(self):
        with self._lock:
            if self._reader is None:
                self._reader = easyocr.Reader(
                    list(self.configuration.languages),
                    gpu=self.configuration.gpu,
                )

            return self._reader

    def read(
        self,
        image: np.ndarray,
    ):
        prepared = preprocess_ocr_image(
            image,
            self.configuration.preprocessing,
        )

        return self.reader.readtext(prepared)

    def readtext(
        self,
        image: np.ndarray,
    ):
        return self.read(image)

    def extract(
        self,
        image: np.ndarray,
    ):
        return self.read(image)
