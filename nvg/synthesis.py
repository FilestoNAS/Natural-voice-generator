"""Turn one line of text into audio: chunking, the engine lock and OOM retries."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from nvg.emotions import LineSettings
from nvg.engines.base import GenerationRequest, TTSEngine, is_out_of_memory
from nvg.settings import TextSettings
from nvg.text import chunk_text, clean_text
from nvg.voicebank import Character

#: One generation at a time on the GPU, shared by the Studio and batch jobs.
ENGINE_LOCK = threading.Lock()


class SynthesisError(RuntimeError):
    """A line could not be generated; the message is shown as the row status."""


@dataclass
class SynthesisResult:
    audio: np.ndarray  # mono float32
    sample_rate: int
    chunks: list[str]


def synthesize_line(
    engine: TTSEngine,
    character: Character,
    language: str,
    text: str,
    line: LineSettings,
    text_settings: TextSettings,
) -> SynthesisResult:
    """Generate the full line. Retries with smaller chunks on CUDA out-of-memory."""
    cleaned = clean_text(text)
    if not cleaned:
        raise SynthesisError("empty text")
    if language not in engine.supported_languages:
        raise SynthesisError(f"engine '{engine.name}' does not support '{language}'")

    max_chars = text_settings.max_chunk_chars
    while True:
        chunks = chunk_text(cleaned, max_chars)
        try:
            pieces = _generate_chunks(engine, character, language, chunks, line)
            break
        except Exception as exc:  # noqa: BLE001 - classify, then re-raise or retry
            engine.clear_cache()
            if not is_out_of_memory(exc):
                raise SynthesisError(f"generation failed: {exc}") from exc
            if max_chars <= text_settings.min_chunk_chars:
                raise SynthesisError("out of GPU memory") from exc
            max_chars = max(text_settings.min_chunk_chars, max_chars // 2)

    gap = np.zeros(int(engine.sample_rate * text_settings.chunk_silence_ms / 1000), np.float32)
    joined: list[np.ndarray] = []
    for i, piece in enumerate(pieces):
        if i:
            joined.append(gap)
        joined.append(piece)
    audio = np.concatenate(joined) if joined else np.zeros(0, np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise SynthesisError("engine returned no usable audio")
    return SynthesisResult(audio=audio, sample_rate=engine.sample_rate, chunks=chunks)


def _generate_chunks(
    engine: TTSEngine,
    character: Character,
    language: str,
    chunks: list[str],
    line: LineSettings,
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    with ENGINE_LOCK:
        for chunk in chunks:
            request = GenerationRequest(
                text=chunk,
                language=language,
                reference_audio=character.reference_audio,
                exaggeration=line.exaggeration,
                cfg_weight=line.cfg_weight,
                temperature=line.temperature,
            )
            audio = np.asarray(engine.generate(request), dtype=np.float32).reshape(-1)
            out.append(audio)
    return out
