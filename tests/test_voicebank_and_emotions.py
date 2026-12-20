import json

from conftest import make_character, write_wav

from nvg.emotions import normalize_emotion, resolve_line_settings
from nvg.voicebank import load_voice_bank


def test_loads_characters(bank):
    assert set(bank.characters) == {"tim", "emma", "lily", "captain_jack", "bubbles_the_fox"}
    assert bank.characters["tim"].category == "boys"
    assert bank.characters["tim"].native_language == "nl"
    assert bank.unavailable == []


def test_find_by_display_name_and_variants(bank):
    assert bank.find("TIM").id == "tim"
    assert bank.find("Bubbles The Fox").id == "bubbles_the_fox"
    assert bank.find("captain-jack").id == "captain_jack"
    assert bank.find("nobody") is None
    assert bank.suggest("emmma") == "emma"


def test_broken_characters_are_unavailable_not_fatal(tmp_path):
    voices = tmp_path / "voices"
    (voices / "men" / "no_audio").mkdir(parents=True)
    (voices / "men" / "no_audio" / "profile.json").write_text('{"native_language": "en"}')
    make_character(voices, "men", "too_short", seconds=1.0)
    make_character(voices, "men", "bad_lang", native="de")
    bad_json = voices / "women" / "bad_json"
    write_wav(bad_json / "reference.wav")
    (bad_json / "profile.json").write_text("{not json")
    make_character(voices, "women", "ok")
    bank = load_voice_bank(voices)
    reasons = {u.id: u.reason for u in bank.unavailable}
    assert set(bank.characters) == {"ok"}
    assert "reference audio missing" in reasons["no_audio"]
    assert "too short" in reasons["too_short"]
    assert "native_language" in reasons["bad_lang"]
    assert "not valid JSON" in reasons["bad_json"]


def test_out_of_range_values_are_clamped_with_warning(tmp_path):
    voices = tmp_path / "voices"
    make_character(voices, "animation", "wild", exaggeration=5, cfg_weight="x")
    c = load_voice_bank(voices).characters["wild"]
    assert c.exaggeration == 2.0 and c.cfg_weight == 0.5
    assert len(c.warnings) == 2


def test_missing_voices_dir_gives_empty_bank(tmp_path):
    assert load_voice_bank(tmp_path / "nope").characters == {}


def test_accent_guard_sets_cfg_zero(bank):
    tim = bank.characters["tim"]  # native Dutch
    same = resolve_line_settings(tim, "nl", "neutral")
    other = resolve_line_settings(tim, "fr", "neutral")
    assert not same.accent_guard and same.cfg_weight == tim.cfg_weight
    assert other.accent_guard and other.cfg_weight == 0.0


def test_emotion_presets_and_overrides(bank):
    fox = bank.characters["bubbles_the_fox"]
    excited = resolve_line_settings(fox, "en", "Excited")
    assert excited.exaggeration > fox.exaggeration and excited.pace > 1.0
    assert resolve_line_settings(fox, "en", "blij").emotion == "happy"
    unknown = resolve_line_settings(fox, "en", "sarcastic")
    assert unknown.emotion == "neutral" and unknown.warnings
    over = resolve_line_settings(fox, "en", "happy", {"exaggeration": 9, "pace": 1.0})
    assert over.exaggeration == 2.0 and over.pace == 1.0
    assert normalize_emotion(None) == ("neutral", None)


def test_profile_example_is_valid(tmp_path):
    from pathlib import Path

    example = Path(__file__).resolve().parent.parent / "voices" / "profile.example.json"
    folder = tmp_path / "voices" / "animation" / "bubbles_the_fox"
    write_wav(folder / "reference.wav")
    (folder / "profile.json").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    bank = load_voice_bank(tmp_path / "voices")
    assert "bubbles_the_fox" in bank.characters, [u.reason for u in bank.unavailable]
    assert json.loads(example.read_text())["native_language"] == "en"
