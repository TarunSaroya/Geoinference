import unicodedata


def normalize_place_name(text: str) -> str:
    text = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    characters = []
    latin_base = False

    for character in text:
        category = unicodedata.category(character)

        if category.startswith("L"):
            latin_base = "LATIN" in unicodedata.name(character, "")

            if latin_base:
                decomposed = unicodedata.normalize(
                    "NFD",
                    character,
                )

                characters.extend(
                    part
                    for part in decomposed
                    if not unicodedata.category(part).startswith("M")
                )
            else:
                characters.append(character)

        elif category.startswith("M"):
            if not latin_base:
                characters.append(character)

        elif category.startswith("N"):
            characters.append(character)
            latin_base = False

        else:
            characters.append(" ")
            latin_base = False

    normalized = "".join(characters)

    return " ".join(normalized.split())
