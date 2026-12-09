from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LanguageScriptAssociation:
    language_code: str
    scripts: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.language_code.strip():
            raise ValueError("Language code is required")

        if not self.scripts:
            raise ValueError("At least one script is required")

        if any(not script.strip() for script in self.scripts):
            raise ValueError("Script names cannot be empty")

        if len(self.scripts) != len(set(self.scripts)):
            raise ValueError("Duplicate scripts")


# Initial linguistic reference mapping.
#
# This mapping is intentionally incomplete.
# It does not describe script frequency, regional prevalence,
# official status, or exclusive language-script relationships.
#
# Script names follow the conventions used by
# src/analysis/text_script.py.

LANGUAGE_SCRIPTS: dict[str, tuple[str, ...]] = {
    # Latin
    "eng": ("Latin",),
    "fra": ("Latin",),
    "deu": ("Latin",),
    "spa": ("Latin",),
    "por": ("Latin",),
    "ita": ("Latin",),
    "nld": ("Latin",),
    "afr": ("Latin",),
    "dan": ("Latin",),
    "swe": ("Latin",),
    "nor": ("Latin",),
    "nob": ("Latin",),
    "nno": ("Latin",),
    "fin": ("Latin",),
    "isl": ("Latin",),
    "pol": ("Latin",),
    "ces": ("Latin",),
    "slk": ("Latin",),
    "slv": ("Latin",),
    "hrv": ("Latin",),
    "hun": ("Latin",),
    "ron": ("Latin",),
    "est": ("Latin",),
    "lav": ("Latin",),
    "lit": ("Latin",),
    "tur": ("Latin",),
    "vie": ("Latin",),
    "ind": ("Latin",),
    "tgl": ("Latin",),
    "fil": ("Latin",),
    "swa": ("Latin",),
    "zul": ("Latin",),
    "xho": ("Latin",),
    "sot": ("Latin",),
    "tsn": ("Latin",),
    "som": ("Latin",),
    "sqi": ("Latin",),
    "cat": ("Latin",),
    "eus": ("Latin",),
    "glg": ("Latin",),
    "gle": ("Latin",),
    "cym": ("Latin",),
    "mlt": ("Latin",),
    "ltz": ("Latin",),
    "mri": ("Latin",),
    "fij": ("Latin",),
    "smo": ("Latin",),
    "ton": ("Latin",),
    "hat": ("Latin",),
    "kin": ("Latin",),
    "run": ("Latin",),
    "lin": ("Latin",),
    "yor": ("Latin",),
    "ibo": ("Latin",),
    "nya": ("Latin",),
    "sna": ("Latin",),
    "mlg": ("Latin",),
    # Cyrillic
    "rus": ("Cyrillic",),
    "ukr": ("Cyrillic",),
    "bel": ("Cyrillic",),
    "bul": ("Cyrillic",),
    "mkd": ("Cyrillic",),
    # Arabic
    "ara": ("Arabic",),
    "fas": ("Arabic",),
    "urd": ("Arabic",),
    "pus": ("Arabic",),
    # South Asian scripts
    "hin": ("Devanagari",),
    "mar": ("Devanagari",),
    "nep": ("Devanagari",),
    "ben": ("Bengali",),
    "asm": ("Bengali",),
    "tam": ("Tamil",),
    "tel": ("Telugu",),
    "kan": ("Kannada",),
    "mal": ("Malayalam",),
    "guj": ("Gujarati",),
    "ori": ("Odia",),
    "sin": ("Sinhala",),
    # East Asian scripts
    "zho": ("Han",),
    "cmn": ("Han",),
    "yue": ("Han",),
    "jpn": ("Han", "Hiragana", "Katakana"),
    "kor": ("Hangul", "Han"),
    # Southeast Asian scripts
    "tha": ("Thai",),
    "khm": ("Khmer",),
    "lao": ("Lao",),
    "mya": ("Myanmar",),
    # Other scripts
    "ell": ("Greek",),
    "heb": ("Hebrew",),
    "hye": ("Armenian",),
    "kat": ("Georgian",),
    "amh": ("Ethiopic",),
    "tir": ("Ethiopic",),
    # Languages with multiple writing systems
    "srp": ("Cyrillic", "Latin"),
    "bos": ("Latin", "Cyrillic"),
    "cnr": ("Latin", "Cyrillic"),
    "kaz": ("Cyrillic", "Latin", "Arabic"),
    "kir": ("Cyrillic", "Arabic"),
    "uzb": ("Latin", "Cyrillic", "Arabic"),
    "tgk": ("Cyrillic", "Arabic"),
    "aze": ("Latin", "Cyrillic", "Arabic"),
    "kur": ("Latin", "Arabic", "Cyrillic"),
    "pan": ("Gurmukhi", "Arabic"),
    "msa": ("Latin", "Arabic"),
    "may": ("Latin", "Arabic"),
    "hau": ("Latin", "Arabic"),
    "mon": ("Cyrillic", "Mongolian"),
}


LANGUAGE_CODE_ALIASES: dict[str, str] = {
    "fre": "fra",
    "ger": "deu",
    "dut": "nld",
    "chi": "zho",
    "cze": "ces",
    "slo": "slk",
    "rum": "ron",
    "gre": "ell",
    "per": "fas",
    "arm": "hye",
    "geo": "kat",
    "bur": "mya",
    "alb": "sqi",
    "baq": "eus",
    "ice": "isl",
    "mao": "mri",
    "wel": "cym",
}


def normalize_language_code(code: str) -> str:
    normalized = code.strip().lower()

    return LANGUAGE_CODE_ALIASES.get(
        normalized,
        normalized,
    )


def get_language_scripts(
    language_code: str,
) -> LanguageScriptAssociation | None:
    normalized = normalize_language_code(language_code)

    scripts = LANGUAGE_SCRIPTS.get(normalized)

    if scripts is None:
        return None

    return LanguageScriptAssociation(
        language_code=normalized,
        scripts=scripts,
    )
