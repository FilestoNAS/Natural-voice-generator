"""Speaking speed: measure syllables per second and slow down lines that rush.

Chatterbox tends to speed up on longer lines. After generation we measure how fast
the line is spoken (syllables per second of speech, pauses left out) and, when it is
faster than the voice's `max_rate`, lower the export pace so it lands on max_rate.
FFmpeg's atempo then slows it down without changing the pitch.
"""

from __future__ import annotations

import re

import numpy as np

MAX_RATE_OFF = 10.0  # the top of the slider: no limit
MAX_SLOWDOWN = 0.8  # never slow a line by more than 20 %, it starts to sound dragged
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_VOWELS = re.compile(r"[aeiouyàáâäæèéêëìíîïòóôöœùúûüÿ]+", re.IGNORECASE)


def count_syllables(text: str, language: str = "nl") -> int:
    """Rough syllable count: vowel groups per word, with silent endings in fr/en."""
    total = 0
    for word in _WORD.findall(text.lower()):
        groups = len(_VOWELS.findall(word))
        if groups > 1:
            if language == "fr" and re.search(r"[^aeiouy](e|es|ent)$", word):
                groups -= 1  # parle, parles, parlent
            elif language == "en" and re.search(r"[^aeiouyl]e$", word):
                groups -= 1  # time, make (but not table)
        total += max(1, groups)
    return total


def speech_seconds(
    audio: np.ndarray, sample_rate: int, gap: float = 0.25, floor_db: float = -35.0
) -> float:
    """Seconds of speech: first to last sound, minus pauses longer than `gap`."""
    frame = max(1, int(sample_rate * 0.02))
    n = audio.size // frame
    if n == 0:
        return 0.0
    frames = np.asarray(audio[: n * frame], dtype=np.float32).reshape(n, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return 0.0
    voiced = rms > peak * 10 ** (floor_db / 20)
    idx = np.flatnonzero(voiced)
    span = voiced[idx[0] : idx[-1] + 1]
    seconds = span.size * 0.02
    run = 0
    for v in list(span) + [True]:
        if v:
            if run * 0.02 > gap:
                seconds -= run * 0.02
            run = 0
        else:
            run += 1
    return seconds


def speaking_rate(audio: np.ndarray, sample_rate: int, text: str, language: str) -> float | None:
    """Syllables per second, or None for lines too short to judge."""
    syllables = count_syllables(text, language)
    seconds = speech_seconds(audio, sample_rate)
    if syllables < 4 or seconds < 0.6:
        return None
    return syllables / seconds


def paced(pace: float, rate: float | None, max_rate: float, min_pace: float = 0.7) -> float:
    """Export pace so the line is spoken at most `max_rate` syllables per second.

    `rate` is measured on the raw audio (pace 1.0); after atempo it becomes rate × pace.
    """
    if rate is None or max_rate >= MAX_RATE_OFF or rate * pace <= max_rate:
        return pace
    floor = max(min_pace, pace * MAX_SLOWDOWN)
    return round(max(floor, max_rate / rate), 3)


def line_pace(
    audio: np.ndarray, sample_rate: int, text: str, language: str, pace: float, max_rate: float
) -> float:
    """The pace to export a generated line with (the voice's pace, slowed if it rushes)."""
    return paced(pace, speaking_rate(audio, sample_rate, text, language), max_rate)
