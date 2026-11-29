from collections.abc import Iterable
from time import perf_counter

from src.analysis.interface_filter import InterfaceFilter
from src.analysis.text_grouper import TextGroup, TextGrouper
from src.core.evidence import Evidence
from src.knowledge.gazetteer import Gazetteer
from src.knowledge.geographic_name_index import GeographicNameIndex
from src.knowledge.geographic_text_evidence import (
    ExcludedTextEvidence,
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.text_normalizer import normalize_place_name


class GeographicTextAnalyzer:
    def __init__(
        self,
        gazetteer: Gazetteer,
        name_index: GeographicNameIndex,
        max_phrase_words: int = 5,
        max_results: int = 20,
        max_tokens: int = 100,
    ) -> None:
        if max_phrase_words < 1:
            raise ValueError("max_phrase_words must be positive")

        if not 1 <= max_results <= 999:
            raise ValueError("max_results must be between 1 and 999")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        self._gazetteer = gazetteer
        self._name_index = name_index
        self._max_phrase_words = max_phrase_words
        self._max_results = max_results
        self._max_tokens = max_tokens

        self._interface_filter = InterfaceFilter()
        self._text_grouper = TextGrouper()

    def analyze(
        self,
        evidence_items: Iterable[Evidence],
    ) -> GeographicTextAnalysis:
        start = perf_counter()

        evidence_items = tuple(evidence_items)

        interface_exclusions = self._interface_filter.identify(evidence_items)

        eligible = []
        excluded = []

        for index, evidence in enumerate(evidence_items):
            if evidence.source != "ocr":
                continue

            if evidence.evidence_type != "text":
                continue

            classification = str(
                evidence.metadata.get(
                    "classification",
                    "unclassified",
                )
            )

            if classification != "possible_location_text":
                excluded.append(
                    ExcludedTextEvidence(
                        evidence_index=index,
                        original_text=str(evidence.value),
                        ocr_confidence=evidence.confidence,
                        reason=str(
                            evidence.metadata.get(
                                "reason",
                                classification,
                            )
                        ),
                    )
                )
                continue

            if index in interface_exclusions:
                excluded.append(
                    ExcludedTextEvidence(
                        evidence_index=index,
                        original_text=str(evidence.value),
                        ocr_confidence=evidence.confidence,
                        reason=interface_exclusions[index],
                    )
                )
                continue

            eligible.append((index, evidence))

        groups = self._text_grouper.group(eligible)

        observations = []

        for group in groups:
            matches = self._match_text(group.text)

            if group.is_reconstructed and not self._has_cross_fragment_match(
                group,
                matches,
            ):
                for fragment in group.fragments:
                    singleton = TextGroup(fragments=(fragment,))

                    observations.append(
                        self._build_observation(
                            singleton,
                            self._match_text(fragment.text),
                        )
                    )

                continue

            observations.append(self._build_observation(group, matches))

        observations.sort(key=lambda observation: min(observation.evidence_indices))

        return GeographicTextAnalysis(
            observations=tuple(observations),
            execution_time_ms=(perf_counter() - start) * 1000,
            excluded_observations=tuple(excluded),
        )

    @staticmethod
    def _build_observation(
        group: TextGroup,
        matches: tuple[GeographicTextMatch, ...],
    ) -> GeographicTextEvidence:
        return GeographicTextEvidence(
            evidence_index=group.evidence_indices[0],
            original_text=group.text,
            ocr_confidence=group.confidence,
            matches=matches,
            classification="possible_location_text",
            source_evidence_indices=group.evidence_indices,
            source_texts=tuple(fragment.text for fragment in group.fragments),
            source_confidences=tuple(
                fragment.confidence for fragment in group.fragments
            ),
        )

    @staticmethod
    def _has_cross_fragment_match(
        group: TextGroup,
        matches: tuple[GeographicTextMatch, ...],
    ) -> bool:
        tokens = []
        owners = []

        for index, fragment in enumerate(group.fragments):
            fragment_tokens = normalize_place_name(fragment.text).split()

            tokens.extend(fragment_tokens)
            owners.extend([index] * len(fragment_tokens))

        for match in matches:
            phrase = match.matched_text.split()
            length = len(phrase)

            for start in range(len(tokens) - length + 1):
                end = start + length

                if tokens[start:end] != phrase:
                    continue

                if len(set(owners[start:end])) > 1:
                    return True

        return False

    def _match_text(
        self,
        text: str,
    ) -> tuple[GeographicTextMatch, ...]:
        tokens = normalize_place_name(text).split()

        if len(tokens) > self._max_tokens:
            return ()

        matches = []
        covered: set[int] = set()

        maximum = min(
            len(tokens),
            self._max_phrase_words,
        )

        for length in range(maximum, 0, -1):
            for start in range(len(tokens) - length + 1):
                end = start + length

                positions = set(range(start, end))

                if positions & covered:
                    continue

                phrase = " ".join(tokens[start:end])

                if len(phrase.replace(" ", "")) < 3:
                    continue

                if not any(character.isalpha() for character in phrase):
                    continue

                places = self._gazetteer.search(
                    phrase,
                    limit=self._max_results + 1,
                )

                names = self._name_index.search(phrase)

                if not places and not names:
                    continue

                truncated = (
                    len(places) > self._max_results or len(names) > self._max_results
                )

                if places and names:
                    entity_type = "mixed"
                elif places:
                    entity_type = "populated_place"
                else:
                    entity_type = "geographic_name"

                matches.append(
                    (
                        start,
                        GeographicTextMatch(
                            matched_text=phrase,
                            entity_type=entity_type,
                            places=places[: self._max_results],
                            geographic_names=names[: self._max_results],
                            truncated=truncated,
                        ),
                    )
                )

                covered.update(positions)

        return tuple(
            match
            for _, match in sorted(
                matches,
                key=lambda item: item[0],
            )
        )
