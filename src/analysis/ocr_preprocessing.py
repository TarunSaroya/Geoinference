import cv2
import numpy as np


def preprocess_ocr_image(
    image: np.ndarray,
    method: str = "none",
) -> np.ndarray:
    if image.size == 0:
        raise ValueError("OCR image cannot be empty")

    if method == "none":
        return image

    if method != "clahe":
        raise ValueError(f"Unsupported preprocessing method: {method}")

    if image.dtype != np.uint8:
        raise ValueError("CLAHE requires an unsigned 8-bit image")

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    if image.ndim == 2:
        return clahe.apply(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a grayscale or BGR image")

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB,
    )

    lightness, channel_a, channel_b = cv2.split(lab)

    enhanced_lightness = clahe.apply(lightness)

    enhanced = cv2.merge(
        (
            enhanced_lightness,
            channel_a,
            channel_b,
        )
    )

    return cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR,
    )
