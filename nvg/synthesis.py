"""Turn one line of text into audio: chunking, the engine lock and OOM retries."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import numpy as np

from nvg.emotions import LineSettings
from nvg.engines.base import GenerationRequest, TTSEngine, is_out_of_memory
from nvg.settings import TextSettings, VerifySettings
from nvg.text import chunk_text, clean_text
from nvg.verify import Verification, Verifier, judge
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


@dataclass
class VerifiedResult:
    result: SynthesisResult
    verification: Verification | None  # None when no verifier is used
    attempts: int

    @property
    def check(self) -> str:
        """Short text for the sheet's 'check' column."""
        if self.verification is None:
            return ""
        if not self.verification.passed:
            return f"listen: best of {self.attempts}"
        return "ok" if self.attempts == 1 else f"ok after {self.attempts} tries"


def verify_audio(
    verifier: Verifier, audio: np.ndarray, sample_rate: int, language: str, text: str,
    settings: VerifySettings,
) -> Verification:  # fmt: skip
    """Transcribe audio (under the engine lock: Whisper shares the GPU) and judge it."""
    with ENGINE_LOCK:
        heard = verifier.transcribe(audio, sample_rate, language)
    return judge(clean_text(text), heard, settings.max_wer)


def synthesize_verified(
    engine: TTSEngine,
    verifier: Verifier | None,
    character: Character,
    language: str,
    text: str,
    line: LineSettings,
    text_settings: TextSettings,
    verify_settings: VerifySettings,
    spoken: str | None = None,
) -> VerifiedResult:
    """Generate, check with Whisper, and retry with a slightly lower temperature until the
    words match or max_attempts is reached. Returns the attempt with the lowest error.

    `spoken` is a respelling to generate from (e.g. "paas-eieren"); the check still
    compares with `text`, the words the listener should hear.
    """
    say = spoken.strip() if spoken and spoken.strip() else text
    if verifier is None:
        result = synthesize_line(engine, character, language, say, line, text_settings)
        return VerifiedResult(result, None, 1)
    best: tuple[SynthesisResult, Verification] | None = None
    attempts = 0
    for attempt in range(max(1, verify_settings.max_attempts)):
        attempts = attempt + 1
        # Lower temperature on retries: fewer invented words and repetitions.
        tries_line = replace(line, temperature=max(0.3, line.temperature - 0.15 * attempt))
        result = synthesize_line(engine, character, language, say, tries_line, text_settings)
        check = verify_audio(verifier, result.audio, result.sample_rate, language, text,
                             verify_settings)  # fmt: skip
        if best is None or check.wer < best[1].wer:
            best = (result, check)
        if check.passed:
            break
    assert best is not None
    return VerifiedResult(best[0], best[1], attempts)
