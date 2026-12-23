"""Application settings loaded from config/settings.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.toml"


@dataclass
class EngineSettings:
    name: str = "auto"  # auto | chatterbox | pocket | fake
    chatterbox_model: str = "v3"


@dataclass
class TextSettings:
    max_chunk_chars: int = 250
    min_chunk_chars: int = 80  # smallest chunk size tried after CUDA out-of-memory
    chunk_silence_ms: int = 120


@dataclass
class AudioSettings:
    sample_rate: int = 44100
    loudness_lufs: float = -16.0
    true_peak_db: float = -1.5
    loudness_range: float = 11.0
    ffmpeg_path: str = ""


@dataclass
class VerifySettings:
    enabled: bool = True
    model: str = "openai/whisper-large-v3-turbo"
    max_attempts: int = 4  # generations per line before keeping the best one
    max_wer: float = 0.15  # allowed word error rate for lines longer than 3 words


@dataclass
class PathSettings:
    voices_dir: str = "voices"
    output_dir: str = "output"
    sounds_dir: str = "sounds"  # your own sound files (animal sounds, effects)


@dataclass
class UISettings:
    host: str = "127.0.0.1"
    port: int = 7860


@dataclass
class Settings:
    engine: EngineSettings = field(default_factory=EngineSettings)
    text: TextSettings = field(default_factory=TextSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    verify: VerifySettings = field(default_factory=VerifySettings)
    paths: PathSettings = field(default_factory=PathSettings)
    ui: UISettings = field(default_factory=UISettings)
    root: Path = PROJECT_ROOT

    @property
    def voices_dir(self) -> Path:
        return self._resolve(self.paths.voices_dir)

    @property
    def output_dir(self) -> Path:
        return self._resolve(self.paths.output_dir)

    @property
    def sounds_dir(self) -> Path:
        return self._resolve(self.paths.sounds_dir)

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path


def _fill(cls: type, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def load_settings(path: Path | None = None) -> Settings:
    """Load settings; a missing file or section falls back to defaults."""
    path = path or DEFAULT_SETTINGS_PATH
    data: dict[str, Any] = {}
    if path.exists():
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    return Settings(
        engine=_fill(EngineSettings, data.get("engine", {})),
        text=_fill(TextSettings, data.get("text", {})),
        audio=_fill(AudioSettings, data.get("audio", {})),
        verify=_fill(VerifySettings, data.get("verify", {})),
        paths=_fill(PathSettings, data.get("paths", {})),
        ui=_fill(UISettings, data.get("ui", {})),
        root=path.resolve().parent.parent if path.exists() else PROJECT_ROOT,
    )
