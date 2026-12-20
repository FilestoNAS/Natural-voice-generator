"""Pocket TTS (Kyutai) on CPU: the fallback when no CUDA GPU is available."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from nvg.engines.base import GenerationRequest, reference_key

# Pocket TTS loads one model per language
POCKET_LANGUAGE = {"en": "english", "fr": "french", "nl": "dutch"}


class PocketEngine:
    name = "pocket"
    supported_languages = frozenset(POCKET_LANGUAGE)
    supports_style_controls = False  # no exaggeration / cfg_weight in Pocket TTS

    def __init__(self) -> None:
        self.sample_rate = 24000
        self._models: dict[str, Any] = {}
        self._voices: dict[tuple[str, Path, int, int], Any] = {}

    def load(self) -> None:
        self._model_for("en")  # load English eagerly so errors show at startup

    def _model_for(self, language: str) -> Any:
        if language not in self._models:
            from pocket_tts import TTSModel

            self._models[language] = TTSModel.load_model(language=POCKET_LANGUAGE[language])
            self.sample_rate = int(self._models[language].sample_rate)
        return self._models[language]

    def _voice_state(self, language: str, reference: Path) -> Any:
        key = (language, *reference_key(reference))
        if key not in self._voices:
            model = self._model_for(language)
            cached = reference.with_name(f"{reference.stem}.pocket-{language}.safetensors")
            if cached.exists() and cached.stat().st_mtime >= reference.stat().st_mtime:
                state = model.get_state_for_audio_prompt(str(cached))
            else:
                state = model.get_state_for_audio_prompt(str(reference))
                try:
                    from pocket_tts import export_model_state

                    export_model_state(state, str(cached))
                except Exception:  # noqa: BLE001 - the cache is an optimization only
                    pass
            self._voices[key] = state
        return self._voices[key]

    def generate(self, request: GenerationRequest) -> np.ndarray:
        if request.language not in POCKET_LANGUAGE:
            raise ValueError(f"Pocket TTS does not support '{request.language}'")
        model = self._model_for(request.language)
        state = self._voice_state(request.language, request.reference_audio)
        audio = model.generate_audio(state, request.text)
        return audio.detach().cpu().numpy().astype(np.float32).reshape(-1)

    def clear_cache(self) -> None:
        pass

    def device_description(self) -> str:
        return "CPU"
