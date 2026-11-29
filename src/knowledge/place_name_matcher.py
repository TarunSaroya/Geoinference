from dataclasses import dataclass

from src.knowledge.gazetteer import Gazetteer
from src.knowledge.place import GeographicPlace
from src.knowledge.text_normalizer import normalize_place_name


@dataclass(frozen=True, slots=True)
class PlaceNameMatch:
    original_text: str
    matched_text: str
    normalized_name: str
    places: tuple[GeographicPlace, ...]
    start_token: int
    end_token: int
    match_type: str
    truncated: bool = False

    @property
    def match_count(self) -> int:
        return len(self.places)

    @property
    def is_ambiguous(self) -> bool:
        return self.match_count > 1 or self.truncated


class PlaceNameMatcher:
    def __init__(
        self,
        gazetteer: Gazetteer,
        max_phrase_words: int = 5,
        min_name_length: int = 3,
        max_results: int = 20,
        max_tokens: int = 100,
    ) -> None:
        if max_phrase_words < 1:
            raise ValueError("max_phrase_words must be positive")

        if min_name_length < 1:
            raise ValueError("min_name_length must be positive")

        if not 1 <= max_results <= 999:
            raise ValueError("max_results must be between 1 and 999")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        self._gazetteer = gazetteer
        self._max_phrase_words = max_phrase_words
        self._min_name_length = min_name_length
        self._max_results = max_results
        self._max_tokens = max_tokens

    def match(
        self,
        text: str,
        country_code: str | None = None,
    ) -> tuple[PlaceNameMatch, ...]:
        normalized = normalize_place_name(text)
        tokens = normalized.split()

        if len(tokens) > self._max_tokens:
            raise ValueError("Text exceeds maximum token count")

        matches = []
        covered_tokens: set[int] = set()

        maximum = min(
            len(tokens),
            self._max_phrase_words,
        )

        for length in range(maximum, 0, -1):
            for start in range(len(tokens) - length + 1):
                end = start + length

                positions = set(range(start, end))

                if positions & covered_tokens:
                    continue

                phrase = " ".join(tokens[start:end])

                if len(phrase.replace(" ", "")) < (self._min_name_length):
                    continue

                if not any(character.isalpha() for character in phrase):
                    continue

                places = self._gazetteer.search(
                    name=phrase,
                    country_code=country_code,
                    limit=self._max_results + 1,
                )

                if not places:
                    continue

                truncated = len(places) > self._max_results

                matches.append(
                    PlaceNameMatch(
                        original_text=text,
                        matched_text=phrase,
                        normalized_name=phrase,
                        places=places[: self._max_results],
                        start_token=start,
                        end_token=end,
                        match_type="exact_normalized",
                        truncated=truncated,
                    )
                )

                covered_tokens.update(positions)

        return tuple(
            sorted(
                matches,
                key=lambda match: match.start_token,
            )
        )
