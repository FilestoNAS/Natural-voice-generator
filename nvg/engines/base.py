"""Engine interface shared by Chatterbox, Pocket TTS and the fake test engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class GenerationRequest:
    text: str  # one chunk, already cleaned
    language: str  # nl / fr / en
    reference_audio: Path
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.8


@runtime_checkable
class TTSEngine(Protocol):
    name: str
    sample_rate: int
    supported_languages: frozenset[str]
    #: True when exaggeration / cfg_weight have an effect (the UI greys them out otherwise)
    supports_style_controls: bool

    def load(self) -> None:
        """Load model weights. Heavy; called once per process."""

    def generate(self, request: GenerationRequest) -> np.ndarray:
        """Return mono float32 audio in [-1, 1] at self.sample_rate."""

    # Optional: engines with `supports_conversion = True` also have
    # convert(source_audio: Path, reference_audio: Path) -> np.ndarray (voice conversion).

    def clear_cache(self) -> None:
        """Free cached accelerator memory (no-op on CPU)."""

    def device_description(self) -> str:
        """Short text for the UI header, e.g. 'NVIDIA GeForce RTX 5070 Ti (16 GB)'."""


def is_out_of_memory(exc: BaseException) -> bool:
    """Detect CUDA OOM without importing torch."""
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def reference_key(reference: Path) -> tuple[Path, int, int]:
    """Cache key for a reference clip that changes when the file is replaced.

    A deleted voice can be recreated under the same name and path; keying on the
    path alone would keep using the old voice.
    """
    path = reference.resolve()
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size
