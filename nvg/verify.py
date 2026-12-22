"""Pronunciation check: transcribe generated audio with Whisper and compare to the text.

Chatterbox sometimes adds words, repeats or swallows sounds, especially on very short
lines ("the clock" heard as "the cock"). The batch and the Studio use this to detect
that and generate the line again, keeping the best attempt.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from nvg.settings import VerifySettings

WHISPER_SR = 16000
_WHISPER_LANGUAGE = {"en": "english", "nl": "dutch", "fr": "french"}
SHORT_LINE_WORDS = 3  # lines this short must be heard exactly


@dataclass(frozen=True)
class Verification:
    heard: str
    wer: float  # word error rate, 0.0 = perfect
    passed: bool

    def summary(self) -> str:
        return "ok" if self.passed else f"listen (heard: {self.heard})"


@runtime_checkable
class Verifier(Protocol):
    name: str

    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str: ...


def normalize_words(text: str) -> list[str]:
    """Lowercase words without punctuation, accents kept; apostrophes dropped (let's = lets)."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = s.replace("’", "'").replace("‘", "'").replace("'", "")
    s = re.sub(r"[^\w\s-]", " ", s)
    s = s.replace("-", " ")
    return s.split()


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Levenshtein distance on words divided by the reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    prev = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, start=1):
        cur = [i] + [0] * len(hypothesis)
        for j, hyp_word in enumerate(hypothesis, start=1):
            cost = 0 if ref_word == hyp_word else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1] / len(reference)


def judge(intended: str, heard: str, max_wer: float) -> Verification:
    ref, hyp = normalize_words(intended), normalize_words(heard)
    wer = word_error_rate(ref, hyp)
    limit = 0.0 if len(ref) <= SHORT_LINE_WORDS else max_wer
    return Verification(heard=heard.strip(), wer=round(wer, 3), passed=wer <= limit)


def resample(audio: np.ndarray, sample_rate: int, target: int = WHISPER_SR) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate == target:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=sample_rate, target_sr=target).astype(np.float32)


WHISPER_MAX_SECONDS = 30  # one Whisper window


class WhisperVerifier:
    """Whisper via transformers (already installed with Chatterbox). Runs on CUDA if present."""

    name = "whisper"

    def __init__(self, model: str = "openai/whisper-large-v3-turbo") -> None:
        self.model = model
        self._pipe: Any = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from transformers import pipeline

        cuda = torch.cuda.is_available()
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            device="cuda:0" if cuda else "cpu",
            dtype=torch.float16 if cuda else torch.float32,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        import torch

        if self._pipe is None:
            self.load()
        samples = resample(audio, sample_rate)
        kwargs: dict[str, Any] = {}
        if samples.size > WHISPER_MAX_SECONDS * WHISPER_SR:
            # Whisper reads 30 s at a time; longer audio needs long-form (timestamp) mode.
            kwargs["return_timestamps"] = True
        with torch.inference_mode():
            out = self._pipe(
                {"raw": samples, "sampling_rate": WHISPER_SR},
                generate_kwargs={
                    "language": _WHISPER_LANGUAGE.get(language, "english"),
                    "task": "transcribe",
                },
                **kwargs,
            )
        return str(out.get("text", "")).strip()


class FakeVerifier:
    """Test double: returns scripted transcripts in order, then echoes `default`."""

    name = "fake"

    def __init__(self, heard: list[str] | None = None, default: str | None = None) -> None:
        self.heard = list(heard or [])
        self.default = default
        self.calls = 0

    def load(self) -> None:
        pass

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        self.calls += 1
        if self.heard:
            return self.heard.pop(0)
        return self.default or ""


def create_verifier(settings: VerifySettings) -> Verifier | None:
    """The configured verifier, or None when the check is turned off."""
    if not settings.enabled:
        return None
    return WhisperVerifier(settings.model)
