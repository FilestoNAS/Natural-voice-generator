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
    "max_rate": (3.0, 10.0, 4.5),  # syllables per second; 10 = no limit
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
    max_rate: float = 4.5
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


def clip_seconds(path: Path, ffmpeg: str | None = None) -> float | None:
    """Length of any audio file: soundfile first, FFmpeg for formats it can't read."""
    seconds = _audio_seconds(path)
    if seconds is None and ffmpeg:
        try:
            from nvg.audio_export import decode_audio

            seconds = decode_audio(Path(path), ffmpeg).size / 16000
        except Exception:  # noqa: BLE001 - unreadable: the caller shows "unknown"
            return None
    return seconds


CLIP_KEEP_SECONDS = 30  # the New voice player scrolls above ~38 s (Gradio draws 20 px/s)
_SHORTENED = re.compile(r"_was(\d+)s_first(\d+)s$")


def shorten_clip(
    source: Path, out_dir: Path, ffmpeg: str | None, keep: float = CLIP_KEEP_SECONDS
) -> Path:
    """Copy the first `keep` seconds of a clip to a mono WAV; the name records both lengths."""
    import uuid

    source = Path(source)
    total = clip_seconds(source, ffmpeg) or 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w-]+", "_", source.stem)[:40] or "clip"
    dst = out_dir / f"{uuid.uuid4().hex[:6]}_{stem}_was{int(round(total))}s_first{int(keep)}s.wav"
    if ffmpeg:
        import subprocess

        cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(source), "-t", str(keep), "-ac", "1",
               str(dst)]  # fmt: skip
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(cmd, check=True, capture_output=True, creationflags=flags)
    else:
        import soundfile as sf

        data, sr = sf.read(str(source), always_2d=True)
        sf.write(str(dst), data[: int(keep * sr)].mean(axis=1), sr, subtype="PCM_16")
    return dst


def shortened_from(path: Path) -> float | None:
    """Original length of a clip made by shorten_clip(), else None."""
    match = _SHORTENED.search(Path(path).stem)
    return float(match.group(1)) if match else None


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


def slugify(name: str) -> str:
    """'Bubbles the Fox!' -> 'bubbles_the_fox'."""
    import unicodedata

    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def create_character(
    voices_dir: Path,
    display_name: str,
    category: str,
    native_language: str,
    source_audio: Path,
    ffmpeg: str | None = None,
    description: str = "",
) -> Character:
    """Create voices/<category>/<id>/ with reference.wav and profile.json.

    The clip is converted to mono WAV and cut to its first 15 seconds. Raises ValueError
    with a readable reason; nothing is left behind on failure.
    """
    import shutil
    import subprocess

    import soundfile as sf

    char_id = slugify(display_name)
    if not char_id:
        raise ValueError("give the voice a name with at least one letter or digit")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    native = normalize_language(native_language)
    existing = [p for c in CATEGORIES if (p := voices_dir / c / char_id).exists()]
    if existing:
        raise ValueError(f"a voice called '{char_id}' already exists")

    folder = voices_dir / category / char_id
    folder.mkdir(parents=True)
    try:
        ref = folder / "reference.wav"
        if ffmpeg:
            cmd = [ffmpeg, "-hide_banner", "-y", "-i", str(source_audio), "-t", "15",
                   "-ac", "1", "-c:a", "pcm_s16le", str(ref)]  # fmt: skip
            proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            if proc.returncode != 0:
                raise ValueError("could not read that audio file")
        else:
            try:
                data, sr = sf.read(str(source_audio), always_2d=True)
            except Exception as exc:  # noqa: BLE001
                raise ValueError("could not read that audio file (try a .wav)") from exc
            sf.write(str(ref), data[: int(15 * sr)].mean(axis=1), sr, subtype="PCM_16")
        profile = {
            "display_name": display_name.strip(),
            "category": category,
            "native_language": native,
            "reference_audio": "reference.wav",
            "exaggeration": 0.5,
            "cfg_weight": 0.5,
            "pace": 1.0,
            "temperature": 0.8,
            "max_rate": RANGES["max_rate"][2],
            "description": description.strip(),
            "tags": [],
        }
        (folder / "profile.json").write_text(
            json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return load_character(folder, category)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def save_profile_settings(character: Character, **values: float) -> None:
    """Write tuned settings (exaggeration, cfg_weight, pace, ...) back to profile.json."""
    path = character.folder / "profile.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    for key, value in values.items():
        if key in RANGES:
            data[key] = round(clamp(key, value), 3)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


TRASH_DIR = "_deleted"  # inside voices/; ignored by the loader


def move_character(voices_dir: Path, character: Character, new_category: str) -> Character:
    """Move a voice to another category folder and update its profile.json."""
    import shutil

    if new_category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    if new_category == character.category and character.folder.parent.name == new_category:
        return character
    target = voices_dir / new_category / character.folder.name
    if target.exists():
        raise ValueError(f"there is already a voice folder '{target.name}' in {new_category}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(character.folder), str(target))
    profile_path = target / "profile.json"
    data = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    data["category"] = new_category
    profile_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return load_character(target, new_category)


def delete_character(voices_dir: Path, character: Character) -> Path:
    """Move a voice to voices/_deleted/<id>_<timestamp> (restorable by moving it back)."""
    import shutil
    import time

    trash = voices_dir / TRASH_DIR
    trash.mkdir(parents=True, exist_ok=True)
    target = trash / f"{character.folder.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.move(str(character.folder), str(target))
    return target
