"""Turn one line of text into audio: chunking, the engine lock and OOM retries."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import numpy as np

from nvg.emotions import LineSettings
from nvg.engines.base import GenerationRequest, TTSEngine, is_out_of_memory
from nvg.pacing import count_syllables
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
    if count_syllables(text, language) <= GHOST_MAX_SYLLABLES:
        audio = trim_ghost_tail(audio, engine.sample_rate)
    return SynthesisResult(audio=audio, sample_rate=engine.sample_rate, chunks=chunks)


# Very short lines ("L", "K", "drie") sometimes get a "ghost voice": the word, a pause,
# then babble that has nothing to do with the text. A short line has no real pause in
# it, so everything after the first clear silence is cut off.
GHOST_MAX_SYLLABLES = 3
GHOST_GAP_SECONDS = 0.3  # silence that ends the real word
GHOST_MIN_WORD_SECONDS = 0.1  # the word before it must be at least this long
_FRAME_SECONDS = 0.02
_SILENCE_DB = -30.0  # relative to the loudest frame


def trim_ghost_tail(audio: np.ndarray, rate: int) -> np.ndarray:
    """Cut what follows the first silence of GHOST_GAP_SECONDS after the first word,
    if more sound follows it. Keeps a short natural tail with a fade-out."""
    frame = max(1, int(rate * _FRAME_SECONDS))
    count = audio.size // frame
    if count < 3:
        return audio
    frames = audio[: count * frame].reshape(count, frame).astype(np.float64)
    rms = np.sqrt((frames**2).mean(axis=1))
    peak = rms.max()
    if peak <= 0:
        return audio
    loud = rms > peak * 10 ** (_SILENCE_DB / 20)
    voiced = np.flatnonzero(loud)
    first = int(voiced[0])
    gap_frames = int(round(GHOST_GAP_SECONDS / _FRAME_SECONDS))
    word_frames = int(round(GHOST_MIN_WORD_SECONDS / _FRAME_SECONDS))
    quiet = 0
    for i in range(first, count):
        if loud[i]:
            quiet = 0
            continue
        quiet += 1
        if quiet == gap_frames:
            gap_start = i - gap_frames + 1
            if gap_start - first < word_frames or not loud[i + 1 :].any():
                return audio  # no word before it, or nothing after it: nothing to cut
            cut = min(audio.size, (gap_start + int(0.12 / _FRAME_SECONDS)) * frame)
            out = audio[:cut].copy()
            fade = min(out.size, int(rate * 0.03))
            if fade:
                out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            return out
    return audio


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
    runaway: bool = False  # even the best try was far too long for the text

    @property
    def check(self) -> str:
        """Short text for the sheet's 'check' column."""
        if self.runaway:
            return f"listen: too long, best of {self.attempts}"
        if self.verification is None:
            return f"ok after {self.attempts} tries" if self.attempts > 1 else ""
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


def runaway_limit(text: str, language: str) -> float:
    """Longest plausible length (s) for a line. Chatterbox sometimes keeps going after
    a short line ("drie" became 30+ s of babble); anything longer counts as a failed try."""
    return max(4.0, count_syllables(text, language) / 1.5 + 2.0)


def is_runaway(result: SynthesisResult, text: str, language: str) -> bool:
    return result.audio.size / result.sample_rate > runaway_limit(text, language)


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
    """Generate, check, and retry with a slightly lower temperature until the line is
    right or max_attempts is reached. Returns the best attempt.

    A try fails when it runs away (far too long for the text, see runaway_limit) or,
    with a verifier, when Whisper hears other words. Without a verifier only runaways
    are retried. `spoken` is a respelling to generate from (e.g. "paas-eieren"); the
    check still compares with `text`, the words the listener should hear.
    """
    say = spoken.strip() if spoken and spoken.strip() else text
    best: tuple[float, SynthesisResult, Verification | None] | None = None
    attempts = 0
    for attempt in range(max(1, verify_settings.max_attempts)):
        attempts = attempt + 1
        # Lower temperature on retries: fewer invented words and repetitions.
        tries_line = replace(line, temperature=max(0.3, line.temperature - 0.15 * attempt))
        result = synthesize_line(engine, character, language, say, tries_line, text_settings)
        runaway = is_runaway(result, say, language)
        check = None
        if verifier is not None:
            check = verify_audio(verifier, result.audio, result.sample_rate, language, text,
                                 verify_settings)  # fmt: skip
            if runaway:
                check = replace(check, passed=False)
        # Rank: runaways last (shortest first among them), then by word error rate.
        seconds = result.audio.size / result.sample_rate
        score = (1000.0 + seconds) if runaway else (check.wer if check else 0.0)
        if best is None or score < best[0]:
            best = (score, result, check)
        if not runaway and (check is None or check.passed):
            break
    assert best is not None
    return VerifiedResult(best[1], best[2], attempts, runaway=best[0] >= 1000.0)
