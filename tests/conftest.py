from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nvg.settings import Settings
from nvg.voicebank import load_voice_bank

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")


def write_wav(path: Path, seconds: float = 6.0, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    return path


def make_character(
    voices: Path, category: str, char_id: str, native: str = "en", seconds: float = 6.0, **extra
) -> Path:
    folder = voices / category / char_id
    write_wav(folder / "reference.wav", seconds)
    profile = {"display_name": char_id.replace("_", " ").title(), "native_language": native}
    profile.update(extra)
    (folder / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    return folder


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(root=tmp_path)
    s.paths.voices_dir = "voices"
    s.paths.output_dir = "output"
    return s


@pytest.fixture
def bank(settings: Settings):
    voices = settings.voices_dir
    make_character(voices, "boys", "tim", native="nl", exaggeration=0.6)
    make_character(voices, "women", "emma", native="nl")
    make_character(voices, "girls", "lily", native="en")
    make_character(voices, "men", "captain_jack", native="en")
    make_character(voices, "animation", "bubbles_the_fox", native="en", exaggeration=0.7,
                   cfg_weight=0.3)  # fmt: skip
    return load_voice_bank(voices)
