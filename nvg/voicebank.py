"""Voice bank: character profiles loaded from voices/<category>/<id>/profile.json."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from nvg.languages import LanguageError, normalize_language

CATEGORIES = ("boys", "girls", "men", "women", "animation")
CHARACTER_ID = re.compile(r"^[a-z0-9_]+$")

# (min, max, default) for every tunable parameter
RANGES: dict[str, tuple[float, float, float]] = {
    "exaggeration": (0.25, 2.0, 0.5),
    "cfg_weight": (0.0, 1.0, 0.5),
    "pace": (0.7, 1.3, 1.0),
    "temperature": (0.05, 2.0, 0.8),
}

MIN_REFERENCE_SECONDS = 3.0
RECOMMENDED_REFERENCE_SECONDS = (5.0, 15.0)


def clamp(name: str, value: float) -> float:
    low, high, _ = RANGES[name]
    return max(low, min(high, float(value)))


@dataclass
class Character:
    id: str
    folder: Path
    display_name: str
    category: str
    native_language: str
    reference_audio: Path
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    pace: float = 1.0
    temperature: float = 0.8
    description: str = ""
    tags: list[str] = field(default_factory=list)
    reference_seconds: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class UnavailableCharacter:
    id: str
    folder: Path
    reason: str


@dataclass
class VoiceBank:
    characters: dict[str, Character] = field(default_factory=dict)
    unavailable: list[UnavailableCharacter] = field(default_factory=list)

    def find(self, name: object) -> Character | None:
        """Match by id or display name, case-insensitively; spaces/dashes count as '_'."""
        if name is None:
            return None
        key = str(name).strip().lower()
        if key in self.characters:
            return self.characters[key]
        slug = re.sub(r"[\s\-]+", "_", key)
        if slug in self.characters:
            return self.characters[slug]
        for character in self.characters.values():
            if character.display_name.strip().lower() == key:
                return character
        return None

    def suggest(self, name: object) -> str | None:
        """Closest known character id for a 'did you mean' hint."""
        names = list(self.characters)
        matches = difflib.get_close_matches(str(name).strip().lower(), names, n=1, cutoff=0.6)
        return matches[0] if matches else None

    def unavailable_reason(self, name: object) -> str | None:
        key = str(name).strip().lower()
        for item in self.unavailable:
            if item.id == key:
                return item.reason
        return None

    def by_category(self) -> dict[str, list[Character]]:
        grouped: dict[str, list[Character]] = {c: [] for c in CATEGORIES}
        for character in sorted(self.characters.values(), key=lambda c: c.display_name.lower()):
            grouped.setdefault(character.category, []).append(character)
        return grouped


def _audio_seconds(path: Path) -> float | None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.frames / float(info.samplerate)
    except Exception:  # noqa: BLE001 - unreadable formats are reported, not fatal
        return None


def load_character(folder: Path, category: str) -> Character:
    """Load one character folder; raises ValueError with a readable reason."""
    char_id = folder.name.lower()
    if not CHARACTER_ID.match(char_id):
        raise ValueError("folder name must use only a-z, 0-9 and _")
    profile_path = folder / "profile.json"
    if not profile_path.exists():
        raise ValueError("profile.json missing")
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"profile.json is not valid JSON (line {exc.lineno})") from exc
    if not isinstance(data, dict):
        raise ValueError("profile.json must contain an object")
    try:
        native = normalize_language(data.get("native_language"))
    except LanguageError as exc:
        raise ValueError(f"native_language: {exc}") from exc

    ref = folder / str(data.get("reference_audio") or "reference.wav")
    if not ref.exists():
        raise ValueError(f"reference audio missing ({ref.name})")

    warnings: list[str] = []
    params: dict[str, float] = {}
    for name, (low, high, default) in RANGES.items():
        raw = data.get(name, default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            warnings.append(f"{name} '{raw}' is not a number, using {default}")
            value = default
        if not low <= value <= high:
            warnings.append(f"{name} {value} outside {low}–{high}, clamped")
        params[name] = clamp(name, value)

    seconds = _audio_seconds(ref)
    if seconds is None:
        raise ValueError(f"reference audio unreadable ({ref.name})")
    if seconds < MIN_REFERENCE_SECONDS:
        raise ValueError(f"reference audio too short ({seconds:.1f}s, need at least 3s)")
    low_s, high_s = RECOMMENDED_REFERENCE_SECONDS
    if seconds < low_s:
        warnings.append(f"reference is {seconds:.1f}s; 5–10s gives better quality")
    elif seconds > high_s:
        warnings.append(f"reference is {seconds:.1f}s; only the first 10s will be used")

    declared = str(data.get("category") or category).strip().lower()
    tags = data.get("tags") or []
    return Character(
        id=char_id,
        folder=folder,
        display_name=str(data.get("display_name") or char_id.replace("_", " ").title()),
        category=declared if declared in CATEGORIES else category,
        native_language=native,
        reference_audio=ref,
        description=str(data.get("description") or ""),
        tags=[str(t) for t in tags] if isinstance(tags, list) else [],
        reference_seconds=seconds,
        warnings=warnings,
        **params,
    )


def load_voice_bank(voices_dir: Path) -> VoiceBank:
    """Scan voices_dir. Broken characters are listed as unavailable, never raised."""
    bank = VoiceBank()
    if not voices_dir.is_dir():
        return bank
    for category_dir in sorted(p for p in voices_dir.iterdir() if p.is_dir()):
        category = category_dir.name.lower()
        if category not in CATEGORIES:
            continue
        for folder in sorted(p for p in category_dir.iterdir() if p.is_dir()):
            if folder.name.startswith((".", "_")):
                continue
            char_id = folder.name.lower()
            try:
                character = load_character(folder, category)
            except ValueError as exc:
                bank.unavailable.append(UnavailableCharacter(char_id, folder, str(exc)))
                continue
            if character.id in bank.characters:
                other = bank.characters[character.id].folder
                bank.unavailable.append(
                    UnavailableCharacter(char_id, folder, f"duplicate id, already used by {other}")
                )
                continue
            bank.characters[character.id] = character
    return bank
