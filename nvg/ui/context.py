"""Shared state for the UI: settings, the loaded engine, the voice bank, FFmpeg."""

from __future__ import annotations

from dataclasses import dataclass, field

from nvg.audio_export import find_ffmpeg
from nvg.engines.base import TTSEngine
from nvg.settings import Settings
from nvg.verify import Verifier
from nvg.voicebank import VoiceBank, load_voice_bank


@dataclass
class AppContext:
    settings: Settings
    engine: TTSEngine
    engine_reason: str = ""
    engine_error: str | None = None  # set when the preferred engine failed to load
    bank: VoiceBank = field(default_factory=VoiceBank)
    ffmpeg: str | None = None
    verifier: Verifier | None = None  # Whisper pronunciation check (None = off)
    verifier_error: str | None = None

    @classmethod
    def create(
        cls,
        settings: Settings,
        engine: TTSEngine,
        reason: str = "",
        error: str | None = None,
        verifier: Verifier | None = None,
        verifier_error: str | None = None,
    ) -> AppContext:
        ctx = cls(
            settings=settings,
            engine=engine,
            engine_reason=reason,
            engine_error=error,
            verifier=verifier,
            verifier_error=verifier_error,
        )
        ctx.reload()
        return ctx

    def reload(self) -> VoiceBank:
        """Rescan voices/ and look for FFmpeg again (both can change while running)."""
        self.bank = load_voice_bank(self.settings.voices_dir)
        self.ffmpeg = find_ffmpeg(self.settings.audio.ffmpeg_path)
        return self.bank
