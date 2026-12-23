"""Sound library: the user's own sound files (animal sounds, effects) in `sounds/`.

A sheet row names a sound in its `sound` column ("koe", "dieren/koe.wav"). The batch
turns it into an output file like a voiceline: same name pattern, loudness, format
and channels. No Gradio here.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

SOUND_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".aiff", ".aif", ".opus")


@dataclass(frozen=True)
class Sound:
    name: str  # path inside the sounds folder without extension, with "/" ("dieren/koe")
    path: Path


class SoundLibrary:
    """All sound files under one folder (sub folders included)."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.sounds: list[Sound] = []
        if self.folder.is_dir():
            for path in sorted(self.folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in SOUND_EXTENSIONS:
                    rel = path.relative_to(self.folder).with_suffix("")
                    self.sounds.append(Sound("/".join(rel.parts), path))

    def __len__(self) -> int:
        return len(self.sounds)

    def find(self, name: object) -> Sound | None:
        """Match "koe", "koe.wav", "dieren/koe" or "dieren\\koe.mp3", ignoring case.
        A bare name also matches a file in a sub folder when only one has that name."""
        key = _key(name)
        if not key:
            return None
        for sound in self.sounds:
            if _key(sound.name) == key or _key(sound.path.relative_to(self.folder)) == key:
                return sound
        if "/" not in key:
            stem = key.rsplit(".", 1)[0] if Path(key).suffix in SOUND_EXTENSIONS else key
            matches = [s for s in self.sounds if s.path.stem.lower() == stem]
            if len(matches) == 1:
                return matches[0]
        return None

    def suggest(self, name: object) -> str | None:
        """Closest sound name, for "did you mean …?" (matches on the file name too)."""
        options = {}
        for sound in self.sounds:
            options[sound.name.lower()] = sound.name
            options.setdefault(sound.path.stem.lower(), sound.name)
        close = difflib.get_close_matches(_key(name), list(options), n=1)
        return options[close[0]] if close else None


def _key(name: object) -> str:
    text = "" if name is None else str(name).strip()
    if text.lower() == "nan":
        return ""
    return text.replace("\\", "/").strip("/").lower()
