from collections import Counter
from dataclasses import dataclass
from unicodedata import category, name

SCRIPT_PREFIXES = (
    ("LATIN", "Latin"),
    ("DEVANAGARI", "Devanagari"),
    ("THAI", "Thai"),
    ("HANGUL", "Hangul"),
    ("CJK", "Han"),
    ("HIRAGANA", "Hiragana"),
    ("KATAKANA", "Katakana"),
    ("CYRILLIC", "Cyrillic"),
    ("ARABIC", "Arabic"),
    ("HEBREW", "Hebrew"),
    ("GREEK", "Greek"),
    ("BENGALI", "Bengali"),
    ("TAMIL", "Tamil"),
    ("TELUGU", "Telugu"),
    ("GUJARATI", "Gujarati"),
    ("GURMUKHI", "Gurmukhi"),
    ("KANNADA", "Kannada"),
    ("MALAYALAM", "Malayalam"),
    ("ORIYA", "Odia"),
    ("SINHALA", "Sinhala"),
    ("KHMER", "Khmer"),
    ("LAO", "Lao"),
    ("MYANMAR", "Myanmar"),
    ("GEORGIAN", "Georgian"),
    ("ETHIOPIC", "Ethiopic"),
    ("ARMENIAN", "Armenian"),
)


@dataclass(frozen=True, slots=True)
class ScriptDistribution:
    script: str
    character_count: int
    fraction: float


@dataclass(frozen=True, slots=True)
class ScriptAnalysis:
    letter_count: int
    distributions: tuple[ScriptDistribution, ...]

    @property
    def dominant_script(self) -> str | None:
        if not self.distributions:
            return None

        return self.distributions[0].script

    @property
    def is_mixed(self) -> bool:
        return len(self.distributions) > 1


def identify_character_script(
    character: str,
) -> str | None:
    if len(character) != 1:
        raise ValueError("Expected exactly one character")

    if not category(character).startswith("L"):
        return None

    unicode_name = name(character, "")

    for prefix, script in SCRIPT_PREFIXES:
        if unicode_name.startswith(prefix):
            return script

    return "Other"


def analyze_text_script(
    text: str,
) -> ScriptAnalysis:
    counts: Counter[str] = Counter()

    for character in text:
        script = identify_character_script(character)

        if script is not None:
            counts[script] += 1

    total = sum(counts.values())

    distributions = tuple(
        ScriptDistribution(
            script=script,
            character_count=count,
            fraction=count / total,
        )
        for script, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )

    return ScriptAnalysis(
        letter_count=total,
        distributions=distributions,
    )
