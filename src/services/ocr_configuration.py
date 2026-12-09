from dataclasses import dataclass
from os import environ


@dataclass(frozen=True, slots=True)
class OCRConfiguration:
    profile: str = "baseline"
    languages: tuple[str, ...] = ("en",)
    preprocessing: str = "none"
    gpu: bool = True

    def __post_init__(self) -> None:
        if not self.languages:
            raise ValueError("OCR languages cannot be empty")

        if len(set(self.languages)) != len(self.languages):
            raise ValueError("Duplicate OCR languages")

        if self.preprocessing not in {"none", "clahe"}:
            raise ValueError("Unsupported OCR preprocessing")


OCR_PROFILES = {
    "baseline": OCRConfiguration(),
    "enhanced": OCRConfiguration(
        profile="enhanced",
        preprocessing="clahe",
    ),
    "hindi": OCRConfiguration(
        profile="hindi",
        languages=("en", "hi"),
    ),
    "thai": OCRConfiguration(
        profile="thai",
        languages=("en", "th"),
    ),
    "korean": OCRConfiguration(
        profile="korean",
        languages=("en", "ko"),
    ),
}


def get_ocr_configuration(
    profile: str,
) -> OCRConfiguration:
    normalized = profile.strip().lower()

    if normalized not in OCR_PROFILES:
        raise ValueError(
            f"Unknown OCR profile: {profile}. "
            f"Available profiles: {', '.join(OCR_PROFILES)}"
        )

    return OCR_PROFILES[normalized]


def load_ocr_configuration() -> OCRConfiguration:
    return get_ocr_configuration(
        environ.get(
            "GEOINFERENCE_OCR_PROFILE",
            "baseline",
        )
    )
