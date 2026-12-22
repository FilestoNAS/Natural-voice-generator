"""Chatterbox Multilingual (Resemble AI) on CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from nvg.engines.base import GenerationRequest, reference_key


class ChatterboxEngine:
    name = "chatterbox"
    supported_languages = frozenset({"nl", "fr", "en"})
    supports_style_controls = True

    def __init__(self, device: str = "cuda", t3_model: str = "v3") -> None:
        self.device = device
        self.t3_model = t3_model
        self.sample_rate = 24000
        self._model: Any = None
        self._conds: dict[tuple[Path, int, int], Any] = {}  # reference clip -> conditionals

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available (is the CUDA build of PyTorch installed?)")
        import inspect

        kwargs = {"device": self.device}
        params = inspect.signature(ChatterboxMultilingualTTS.from_pretrained).parameters
        if "t3_model" in params:  # V3 needs the GitHub version; PyPI 0.1.7 only has V2
            kwargs["t3_model"] = self.t3_model
        else:
            self.t3_model = "v2"
        self._model = ChatterboxMultilingualTTS.from_pretrained(**kwargs)
        self.sample_rate = int(self._model.sr)

    def _use_reference(self, reference: Path, exaggeration: float) -> None:
        key = reference_key(reference)
        if key not in self._conds:
            self._model.prepare_conditionals(str(key[0]), exaggeration=exaggeration)
            self._conds[key] = self._model.conds
        self._model.conds = self._conds[key]

    def generate(self, request: GenerationRequest) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("engine not loaded")
        with torch.inference_mode():
            self._use_reference(request.reference_audio, request.exaggeration)
            wav = self._model.generate(
                request.text,
                language_id=request.language,
                exaggeration=request.exaggeration,
                cfg_weight=request.cfg_weight,
                temperature=request.temperature,
            )
        return wav.squeeze().detach().cpu().numpy().astype(np.float32)

    supports_conversion = True

    def convert(self, source_audio: Path, reference_audio: Path) -> np.ndarray:
        """Voice conversion: say the line in the character's voice, with the timing and
        pronunciation of `source_audio` (the user's own recording). Uses the S3Gen
        decoder of the already-loaded multilingual model, so no second model is loaded."""
        import librosa
        import torch
        from chatterbox.models.s3tokenizer import S3_SR

        if self._model is None:
            raise RuntimeError("engine not loaded")
        with torch.inference_mode():
            self._use_reference(reference_audio, 0.5)
            speech, _ = librosa.load(str(source_audio), sr=S3_SR)
            tokens, _ = self._model.s3gen.tokenizer(
                torch.from_numpy(speech).float().to(self.device)[None,]
            )
            wav, _ = self._model.s3gen.inference(
                speech_tokens=tokens, ref_dict=self._model.conds.gen
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
        wav = self._model.watermarker.apply_watermark(wav, sample_rate=self.sample_rate)
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    def clear_cache(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def device_description(self) -> str:
        import torch

        if self.device == "cuda" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return f"{props.name} ({props.total_memory / 1024**3:.0f} GB) · model {self.t3_model}"
        return self.device.upper()
