"""A tiny deterministic engine for tests and UI work without a GPU."""

from __future__ import annotations

import numpy as np

from nvg.engines.base import GenerationRequest


class FakeEngine:
    name = "fake"
    supported_languages = frozenset({"nl", "fr", "en"})
    supports_style_controls = True

    def __init__(self, sample_rate: int = 24000, seconds_per_char: float = 0.02) -> None:
        self.sample_rate = sample_rate
        self.seconds_per_char = seconds_per_char
        self.loaded = False
        self.requests: list[GenerationRequest] = []
        #: raise this many fake out-of-memory errors for chunks longer than oom_above_chars
        self.oom_above_chars: int | None = None

    def load(self) -> None:
        self.loaded = True

    def generate(self, request: GenerationRequest) -> np.ndarray:
        if not self.loaded:
            raise RuntimeError("engine not loaded")
        if self.oom_above_chars is not None and len(request.text) > self.oom_above_chars:
            raise MemoryError("CUDA out of memory (fake)")
        self.requests.append(request)
        seconds = max(0.3, len(request.text) * self.seconds_per_char)
        t = np.arange(int(seconds * self.sample_rate)) / self.sample_rate
        freq = 180.0 + 40.0 * request.exaggeration
        tone = 0.3 * np.sin(2 * np.pi * freq * t) * np.hanning(t.size)
        return tone.astype(np.float32)

    supports_conversion = True

    def convert(self, source_audio, reference_audio) -> np.ndarray:
        """Voice conversion stand-in: a tone as long as the source recording."""
        import soundfile as sf

        info = sf.info(str(source_audio))
        seconds = max(0.3, info.frames / info.samplerate)
        t = np.arange(int(seconds * self.sample_rate)) / self.sample_rate
        return (0.3 * np.sin(2 * np.pi * 300 * t) * np.hanning(t.size)).astype(np.float32)

    def clear_cache(self) -> None:
        pass

    def device_description(self) -> str:
        return "Fake engine (no model)"
