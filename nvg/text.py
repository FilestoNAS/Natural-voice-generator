"""Text cleaning and sentence chunking for TTS."""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "‚": "'", "«": '"',
                         "»": '"', "–": "-", "—": "-", "\u00a0": " "})  # fmt: skip
_SENTENCE_END = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"')\]]))\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")


def clean_text(text: object) -> str:
    """Normalize whitespace, quotes and ellipses; drop control characters."""
    if text is None:
        return ""
    s = str(text)
    if s.strip().lower() == "nan":
        return ""
    s = unicodedata.normalize("NFC", s).translate(_QUOTES)
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    s = re.sub(r"\.{3,}", "…", s)
    s = re.sub(r"\s+", " ", s)
    # French uses a space before ?!:; keep it, but drop spaces before , and .
    s = re.sub(r"\s+([,.])", r"\1", s)
    return s.strip()


def _split_long(piece: str, max_chars: int) -> list[str]:
    """Split a piece longer than max_chars at clause marks, then at words."""
    if len(piece) <= max_chars:
        return [piece]
    parts = _CLAUSE_END.split(piece)
    if len(parts) > 1:
        out: list[str] = []
        for part in _pack(parts, max_chars):
            out.extend(_split_long(part, max_chars) if len(part) > max_chars else [part])
        return out
    words, out, current = piece.split(" "), [], ""
    for word in words:
        while len(word) > max_chars:  # a single absurdly long "word"
            if current:
                out.append(current)
                current = ""
            out.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            out.append(current)
            current = word
        else:
            current = candidate
    if current:
        out.append(current)
    return out


def _pack(pieces: list[str], max_chars: int) -> list[str]:
    """Greedily join pieces into chunks of at most max_chars."""
    chunks: list[str] = []
    current = ""
    for piece in (p.strip() for p in pieces):
        if not piece:
            continue
        candidate = f"{current} {piece}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 250) -> list[str]:
    """Split cleaned text into sentence-aligned chunks no longer than max_chars."""
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20")
    text = text.strip()
    if not text:
        return []
    sentences: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        sentences.extend(_split_long(sentence.strip(), max_chars))
    return _pack(sentences, max_chars)
