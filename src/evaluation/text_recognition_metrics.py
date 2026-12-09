import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


def normalize_transcription(
    text: str,
    case_sensitive: bool = True,
) -> str:
    normalized = unicodedata.normalize("NFC", text)

    if not case_sensitive:
        normalized = normalized.casefold()

    return " ".join(normalized.split())


def edit_distance(
    reference: Sequence[T],
    prediction: Sequence[T],
) -> int:
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference

    previous = list(range(len(prediction) + 1))

    for reference_index, reference_item in enumerate(
        reference,
        start=1,
    ):
        current = [reference_index]

        for prediction_index, prediction_item in enumerate(
            prediction,
            start=1,
        ):
            deletion = previous[prediction_index] + 1
            insertion = current[prediction_index - 1] + 1

            substitution = previous[prediction_index - 1] + int(
                reference_item != prediction_item
            )

            current.append(min(deletion, insertion, substitution))

        previous = current

    return previous[-1]


@dataclass(frozen=True, slots=True)
class TextRecognitionResult:
    reference: str
    prediction: str
    character_errors: int
    reference_character_count: int
    word_errors: int
    reference_word_count: int

    @property
    def character_error_rate(self) -> float | None:
        if not self.reference_character_count:
            return None

        return self.character_errors / self.reference_character_count

    @property
    def word_error_rate(self) -> float | None:
        if not self.reference_word_count:
            return None

        return self.word_errors / self.reference_word_count

    @property
    def exact_match(self) -> bool:
        return self.reference == self.prediction


@dataclass(frozen=True, slots=True)
class TextRecognitionSummary:
    sample_count: int
    exact_match_count: int
    character_errors: int
    reference_character_count: int
    word_errors: int
    reference_word_count: int

    @property
    def character_error_rate(self) -> float | None:
        if not self.reference_character_count:
            return None

        return self.character_errors / self.reference_character_count

    @property
    def word_error_rate(self) -> float | None:
        if not self.reference_word_count:
            return None

        return self.word_errors / self.reference_word_count

    @property
    def exact_match_accuracy(self) -> float | None:
        if not self.sample_count:
            return None

        return self.exact_match_count / self.sample_count


def evaluate_transcription(
    reference: str,
    prediction: str,
    case_sensitive: bool = True,
) -> TextRecognitionResult:
    reference = normalize_transcription(
        reference,
        case_sensitive=case_sensitive,
    )

    prediction = normalize_transcription(
        prediction,
        case_sensitive=case_sensitive,
    )

    reference_words = reference.split()
    prediction_words = prediction.split()

    return TextRecognitionResult(
        reference=reference,
        prediction=prediction,
        character_errors=edit_distance(
            reference,
            prediction,
        ),
        reference_character_count=len(reference),
        word_errors=edit_distance(
            reference_words,
            prediction_words,
        ),
        reference_word_count=len(reference_words),
    )


def summarize_recognition(
    results: Sequence[TextRecognitionResult],
) -> TextRecognitionSummary:
    return TextRecognitionSummary(
        sample_count=len(results),
        exact_match_count=sum(result.exact_match for result in results),
        character_errors=sum(result.character_errors for result in results),
        reference_character_count=sum(
            result.reference_character_count for result in results
        ),
        word_errors=sum(result.word_errors for result in results),
        reference_word_count=sum(result.reference_word_count for result in results),
    )
