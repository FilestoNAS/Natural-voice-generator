import numpy as np
import pandas as pd
import pytest
from conftest import needs_ffmpeg

from nvg.batch import plan_batch, run_batch
from nvg.emotions import resolve_line_settings
from nvg.engines.fake_engine import FakeEngine
from nvg.settings import TextSettings, VerifySettings
from nvg.synthesis import synthesize_verified
from nvg.verify import FakeVerifier, judge, normalize_words, word_error_rate


def test_normalize_words():
    assert normalize_words("Let’s go, Nona!") == ["lets", "go", "nona"]
    assert normalize_words("Ça va ? Très bien.") == ["ça", "va", "très", "bien"]
    assert normalize_words("well-known") == ["well", "known"]


def test_word_error_rate():
    assert word_error_rate(["the", "clock"], ["the", "clock"]) == 0.0
    assert word_error_rate(["the", "clock"], ["the", "cock"]) == 0.5
    assert word_error_rate(["found", "it"], ["found", "it", "i", "know"]) == 1.0
    assert word_error_rate([], []) == 0.0


def test_judge_short_lines_must_match_exactly():
    assert judge("the clock", "The clock.", 0.15).passed
    assert not judge("the clock", "The cock.", 0.15).passed
    assert not judge("Super!", "Oh, super!", 0.15).passed
    long = "Come on, Nona! Let's walk to our game now please."
    assert judge(long, "Come on, Nana! Let's walk to our game now please.", 0.15).passed
    assert not judge(long, "Come on. Let's go.", 0.15).passed


@pytest.fixture
def engine():
    e = FakeEngine()
    e.load()
    return e


def test_retries_until_words_match(bank, engine):
    tim = bank.characters["tim"]
    verifier = FakeVerifier(["The cock.", "Just stop.", "The clock."])
    line = resolve_line_settings(tim, "en", None)
    out = synthesize_verified(engine, verifier, tim, "en", "the clock", line, TextSettings(),
                              VerifySettings(max_attempts=4))  # fmt: skip
    assert out.attempts == 3 and out.verification.passed
    assert out.check == "ok after 3 tries"
    temps = [r.temperature for r in engine.requests]
    assert temps[0] > temps[1] > temps[2]  # lower temperature on retries


def test_keeps_best_attempt_when_nothing_passes(bank, engine):
    tim = bank.characters["tim"]
    verifier = FakeVerifier(["nothing like it", "found it i know", "found it"],
                            default="zzz")  # fmt: skip
    line = resolve_line_settings(tim, "en", None)
    out = synthesize_verified(engine, verifier, tim, "en", "Found it, now!", line,
                              TextSettings(), VerifySettings(max_attempts=3))  # fmt: skip
    assert out.attempts == 3 and not out.verification.passed
    assert out.verification.heard == "found it"
    assert out.check == "listen: best of 3"


def test_without_verifier_generates_once(bank, engine):
    tim = bank.characters["tim"]
    line = resolve_line_settings(tim, "nl", None)
    out = synthesize_verified(engine, None, tim, "nl", "Hoi", line, TextSettings(),
                              VerifySettings())  # fmt: skip
    assert out.attempts == 1 and out.verification is None and out.check == ""


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "lolo.xlsx"
    pd.DataFrame(
        [
            {"id": "a", "character": "lily", "language": "en", "text": "the clock"},
            {"id": "b", "character": "lily", "language": "en", "text": "Super!"},
        ]
    ).to_excel(path, index=False)
    return path


@needs_ffmpeg
def test_batch_with_check_and_recheck(sheet, bank, settings, engine):
    settings.verify.max_attempts = 2
    verifier = FakeVerifier(["the cock", "the clock", "oh super", "oh super"])
    plan = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan, engine, settings, verifier=verifier))
    assert [e.check for e in events] == ["ok after 2 tries", "listen: best of 2"]
    assert plan.frame.at[1, "heard"] == "oh super"

    # Check & fix: row a passes from its file, row b is regenerated and now passes.
    engine.requests.clear()
    verifier2 = FakeVerifier(["the clock", "oh super", "super"])
    plan2 = plan_batch(sheet, bank, settings)
    events2 = list(run_batch(plan2, engine, settings, verifier=verifier2, recheck=True))
    assert [e.status for e in events2] == ["checked ok", "done"]
    assert events2[1].check == "ok"
    assert len(engine.requests) == 1  # only row b was generated again


@needs_ffmpeg
def test_recheck_without_verifier_skips_done_rows(sheet, bank, settings, engine):
    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings))
    plan2 = plan_batch(sheet, bank, settings)
    assert [e.status for e in run_batch(plan2, engine, settings, recheck=True)] == [
        "already done",
        "already done",
    ]


def test_whisper_uses_long_form_for_audio_over_30_seconds(monkeypatch):
    import contextlib
    import sys
    import types

    import numpy as np

    stub = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "torch", stub)  # no GPU stack in tests

    from nvg.verify import WHISPER_SR, WhisperVerifier

    calls = []

    def fake_pipe(inputs, generate_kwargs, **kwargs):
        calls.append(kwargs)
        return {"text": " hallo "}

    v = WhisperVerifier()
    v._pipe = fake_pipe
    assert v.transcribe(np.zeros(5 * WHISPER_SR, np.float32), WHISPER_SR, "nl") == "hallo"
    v.transcribe(np.zeros(31 * WHISPER_SR, np.float32), WHISPER_SR, "nl")
    assert calls == [{}, {"return_timestamps": True}]


class RunawayEngine(FakeEngine):
    """First `runaways` generations babble on for 40 s, like Chatterbox on "drie"."""

    def __init__(self, runaways: int) -> None:
        super().__init__()
        self.runaways = runaways

    def generate(self, request):
        audio = super().generate(request)
        if self.runaways > 0:
            self.runaways -= 1
            return np.zeros(40 * self.sample_rate, np.float32) + 0.01
        return audio


def test_runaway_generation_is_retried_without_whisper(bank):
    engine = RunawayEngine(runaways=2)
    engine.load()
    tim = bank.characters["tim"]
    line = resolve_line_settings(tim, "nl", None)
    out = synthesize_verified(engine, None, tim, "nl", "drie", line, TextSettings(),
                              VerifySettings(max_attempts=4))  # fmt: skip
    assert out.attempts == 3 and not out.runaway
    assert out.result.audio.size / out.result.sample_rate < 4
    assert out.check == "ok after 3 tries"


def test_runaway_every_time_is_flagged(bank):
    engine = RunawayEngine(runaways=9)
    engine.load()
    tim = bank.characters["tim"]
    line = resolve_line_settings(tim, "nl", None)
    out = synthesize_verified(engine, FakeVerifier(default="drie"), tim, "nl", "drie", line,
                              TextSettings(), VerifySettings(max_attempts=3))  # fmt: skip
    assert out.runaway and out.check == "listen: too long, best of 3"
