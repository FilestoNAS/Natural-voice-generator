"""Language code normalization for nl / fr / en."""

from __future__ import annotations

SUPPORTED_LANGUAGES: dict[str, str] = {"nl": "Dutch", "fr": "French", "en": "English"}

_ALIASES: dict[str, str] = {
    "nl": "nl", "nld": "nl", "dut": "nl", "dutch": "nl", "nederlands": "nl",
    "vlaams": "nl", "flemish": "nl", "néerlandais": "nl", "neerlandais": "nl",
    "fr": "fr", "fra": "fr", "fre": "fr", "french": "fr", "français": "fr",
    "francais": "fr", "frans": "fr",
    "en": "en", "eng": "en", "english": "en", "engels": "en", "anglais": "en",
}  # fmt: skip


class LanguageError(ValueError):
    """Raised when a language value can't be mapped to nl/fr/en."""


def normalize_language(value: object) -> str:
    """Map values like 'NL', 'nl-BE', 'fr_FR', 'Dutch', 'Français' to 'nl'/'fr'/'en'."""
    if value is None:
        raise LanguageError("language is empty")
    text = str(value).strip().lower()
    if not text or text == "nan":
        raise LanguageError("language is empty")
    if text in _ALIASES:
        return _ALIASES[text]
    base = text.replace("_", "-").split("-")[0]
    if base in _ALIASES:
        return _ALIASES[base]
    raise LanguageError(f"unsupported language '{value}' (use nl, fr or en)")
