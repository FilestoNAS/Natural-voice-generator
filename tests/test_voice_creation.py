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


def test_move_character(bank, settings):
    from nvg.voicebank import move_character

    tim = bank.characters["tim"]
    moved = move_character(settings.voices_dir, tim, "animation")
    assert moved.category == "animation" and moved.folder.parent.name == "animation"
    assert not tim.folder.exists()
    reloaded = load_voice_bank(settings.voices_dir)
    assert reloaded.characters["tim"].category == "animation"
    assert json.loads((moved.folder / "profile.json").read_text())["category"] == "animation"
    with pytest.raises(ValueError):
        move_character(settings.voices_dir, moved, "aliens")


def test_move_refuses_to_overwrite(bank, settings):
    from nvg.voicebank import move_character

    (settings.voices_dir / "men" / "tim").mkdir(parents=True)
    with pytest.raises(ValueError, match="already a voice folder"):
        move_character(settings.voices_dir, bank.characters["tim"], "men")


def test_delete_character_goes_to_trash(bank, settings):
    from nvg.voicebank import TRASH_DIR, delete_character

    trash_path = delete_character(settings.voices_dir, bank.characters["lily"])
    assert trash_path.parent.name == TRASH_DIR and (trash_path / "profile.json").exists()
    reloaded = load_voice_bank(settings.voices_dir)
    assert "lily" not in reloaded.characters
    assert all(u.id != "lily" for u in reloaded.unavailable)


def test_long_clip_is_shortened_for_the_player(tmp_path):
    from conftest import needs_ffmpeg  # noqa: F401
    from conftest import write_wav

    from nvg.ui import html
    from nvg.voicebank import clip_seconds, shorten_clip, shortened_from

    src = write_wav(tmp_path / "long take.wav", seconds=50.0, sr=16000)
    out = shorten_clip(src, tmp_path / "clips", ffmpeg=None)
    assert abs(clip_seconds(out) - 30.0) < 0.05
    assert shortened_from(out) == 50.0
    assert shortened_from(src) is None
    assert "was <b>50 s</b>" in html.clip_length(30.0, 50.0)
