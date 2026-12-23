"""Own sound files (animal sounds) in the sheet's sound column."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from nvg.batch import plan_batch, run_batch
from nvg.engines.fake_engine import FakeEngine
from nvg.sounds import SoundLibrary


def _write_sound(path, seconds=0.5, rate=22050):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * rate)) / rate
    sf.write(str(path), (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), rate)


def test_library_finds_sounds_by_name_extension_or_sub_folder(tmp_path):
    _write_sound(tmp_path / "Koe.wav")
    _write_sound(tmp_path / "dieren" / "hond.wav")
    lib = SoundLibrary(tmp_path)
    assert len(lib) == 2
    assert lib.find("koe").path.name == "Koe.wav"
    assert lib.find("KOE.WAV").path.name == "Koe.wav"
    assert lib.find("dieren\\hond").path.name == "hond.wav"
    assert lib.find("hond").path.name == "hond.wav"  # only one "hond"
    assert lib.find("kat") is None
    assert lib.suggest("hondd") == "dieren/hond"
    assert SoundLibrary(tmp_path / "missing").sounds == []


def test_sheet_with_only_sound_columns_is_accepted(tmp_path, bank, settings):
    _write_sound(settings.sounds_dir / "koe.wav")
    sheet = tmp_path / "sounds.csv"
    sheet.write_text("id,sound\ns1,koe\ns2,koee\n")
    plan = plan_batch(sheet, bank, settings)
    first, second = plan.rows
    assert first.error is None and first.skip is None
    assert first.file_stem == "s1_koe"
    assert first.sound == settings.sounds_dir / "koe.wav"
    assert second.error == "unknown sound 'koee' (did you mean koe?)"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_sound_rows_are_exported_and_sound_plays_before_the_line(tmp_path, bank, settings):
    _write_sound(settings.sounds_dir / "koe.wav", seconds=0.5)
    sheet = tmp_path / "mixed.csv"
    sheet.write_text(
        "id,character,language,text,sound,format\n"
        "s1,,,,koe,wav\n"
        "s2,tim,nl,Dat is een koe.,koe,wav\n"
        "s3,tim,nl,Zonder geluid.,,wav\n"
    )
    engine = FakeEngine()
    engine.load()
    exported = {}

    def capture(audio, sr, dst, options, audio_settings, ffmpeg=None):
        dst = dst.with_suffix(f".{options.fmt}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"x")
        exported[dst.stem] = audio.size / sr
        return dst

    plan = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan, engine, settings, export=capture))
    assert [e.status for e in events] == ["done", "done", "done"]
    assert [r.text for r in engine.requests] == ["Dat is een koe.", "Zonder geluid."]
    assert exported["s1_koe"] == pytest.approx(0.5, abs=0.01)
    voice_only = exported["s3_tim_nl"]
    assert exported["s2_tim_nl"] > voice_only + 0.5 + 0.25  # sound + pause + voice
    assert plan.frame.loc[0, "check"] == ""
