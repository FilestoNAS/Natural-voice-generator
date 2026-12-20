import json

import pytest
from conftest import HAS_FFMPEG, write_wav

from nvg.voicebank import create_character, load_voice_bank, save_profile_settings, slugify


def test_slugify():
    assert slugify("Bubbles the Fox!") == "bubbles_the_fox"
    assert slugify("Professeur Hibou") == "professeur_hibou"
    assert slugify("Zoë & Cléo") == "zoe_cleo"
    assert slugify("!!!") == ""


@pytest.mark.parametrize("use_ffmpeg", [False, True])
def test_create_character(tmp_path, use_ffmpeg):
    if use_ffmpeg and not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    import shutil

    src = write_wav(tmp_path / "upload.wav", seconds=20)
    voices = tmp_path / "voices"
    c = create_character(voices, "Robo Kat", "animation", "Nederlands", src,
                         ffmpeg=shutil.which("ffmpeg") if use_ffmpeg else None)  # fmt: skip
    assert c.id == "robo_kat" and c.native_language == "nl"
    assert c.reference_seconds is not None and c.reference_seconds <= 15.01
    assert "robo_kat" in load_voice_bank(voices).characters
    with pytest.raises(ValueError, match="already exists"):
        create_character(voices, "robo kat", "men", "en", src)


def test_create_character_failures_leave_nothing(tmp_path):
    voices = tmp_path / "voices"
    short = write_wav(tmp_path / "short.wav", seconds=1)
    with pytest.raises(ValueError, match="too short"):
        create_character(voices, "Tiny", "boys", "en", short)
    assert not (voices / "boys" / "tiny").exists()
    with pytest.raises(ValueError):
        create_character(voices, "???", "boys", "en", short)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="could not read"):
        create_character(voices, "Bad", "boys", "en", bad)


def test_save_profile_settings(bank):
    tim = bank.characters["tim"]
    save_profile_settings(tim, exaggeration=0.9, cfg_weight=5, pace=1.1, other=3)
    data = json.loads((tim.folder / "profile.json").read_text())
    assert data["exaggeration"] == 0.9 and data["cfg_weight"] == 1.0 and "other" not in data
