import numpy as np
import pytest

from nvg.emotions import resolve_line_settings
from nvg.engines.base import TTSEngine, is_out_of_memory
from nvg.engines.factory import create_engine
from nvg.engines.fake_engine import FakeEngine
from nvg.settings import TextSettings
from nvg.synthesis import SynthesisError, synthesize_line


@pytest.fixture
def engine():
    e = FakeEngine()
    e.load()
    return e


def test_fake_engine_matches_protocol(engine):
    assert isinstance(engine, TTSEngine)


def test_long_text_is_chunked_and_joined(bank, engine):
    tim = bank.characters["tim"]
    text = " ".join(["Dit is een vrij lange zin over een vos in het bos."] * 12)
    line = resolve_line_settings(tim, "nl", "neutral")
    result = synthesize_line(engine, tim, "nl", text, line, TextSettings(max_chunk_chars=120))
    assert len(result.chunks) > 1
    assert len(engine.requests) == len(result.chunks)
    assert all(r.reference_audio == tim.reference_audio for r in engine.requests)
    assert result.audio.dtype == np.float32 and result.audio.ndim == 1


def test_accent_guard_reaches_engine(bank, engine):
    tim = bank.characters["tim"]
    line = resolve_line_settings(tim, "en", None)
    synthesize_line(engine, tim, "en", "Hello!", line, TextSettings())
    assert engine.requests[-1].cfg_weight == 0.0


def test_out_of_memory_retries_with_smaller_chunks(bank, engine):
    tim = bank.characters["tim"]
    engine.oom_above_chars = 100
    text = " ".join(["A sentence that is about fifty characters long ok."] * 8)
    line = resolve_line_settings(tim, "nl", None)
    result = synthesize_line(engine, tim, "nl", text, line, TextSettings(max_chunk_chars=250))
    assert all(len(c) <= 100 for c in result.chunks)


def test_out_of_memory_gives_up_at_minimum(bank, engine):
    tim = bank.characters["tim"]
    engine.oom_above_chars = 10
    line = resolve_line_settings(tim, "nl", None)
    with pytest.raises(SynthesisError, match="out of GPU memory"):
        synthesize_line(engine, tim, "nl", "x" * 400, line, TextSettings())


def test_empty_text_raises(bank, engine):
    tim = bank.characters["tim"]
    with pytest.raises(SynthesisError, match="empty text"):
        synthesize_line(engine, tim, "nl", "   ", resolve_line_settings(tim, "nl"), TextSettings())


def test_is_out_of_memory():
    class OutOfMemoryError(Exception):
        pass

    assert is_out_of_memory(OutOfMemoryError())
    assert is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not is_out_of_memory(ValueError("bad"))


def test_factory(settings):
    assert create_engine(settings, "fake").engine.name == "fake"
    with pytest.raises(ValueError):
        create_engine(settings, "elevenlabs")
    choice = create_engine(settings, "auto")  # no CUDA in CI → Pocket fallback, not loaded
    assert choice.engine.name in {"chatterbox", "pocket"} and choice.reason


def test_chatterbox_cache_follows_replaced_reference(tmp_path):
    """A voice deleted and recreated at the same path must not reuse the old voice."""
    import os

    from nvg.engines.chatterbox_engine import ChatterboxEngine

    class Model:
        def __init__(self):
            self.prepared = 0
            self.conds = None

        def prepare_conditionals(self, path, exaggeration):
            self.prepared += 1
            self.conds = f"conds-{self.prepared}"

    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"old voice")
    engine = ChatterboxEngine()
    engine._model = Model()
    engine._use_reference(ref, 0.5)
    engine._use_reference(ref, 0.5)
    assert engine._model.prepared == 1

    ref.write_bytes(b"a different, new voice")
    os.utime(ref, ns=(ref.stat().st_atime_ns, ref.stat().st_mtime_ns + 1_000_000_000))
    engine._use_reference(ref, 0.5)
    assert engine._model.prepared == 2
    assert engine._model.conds == "conds-2"
