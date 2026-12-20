"""Pick and create the TTS engine."""

from __future__ import annotations

from dataclasses import dataclass

from nvg.engines.base import TTSEngine
from nvg.settings import Settings

ENGINE_NAMES = ("auto", "chatterbox", "pocket", "fake")


@dataclass
class EngineChoice:
    engine: TTSEngine
    reason: str  # shown in the UI, e.g. why the CPU fallback is active


def cuda_status() -> tuple[bool, str]:
    """(available, explanation). Never raises, even without torch installed."""
    try:
        import torch
    except ImportError:
        return False, "PyTorch is not installed"
    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            return False, "the CPU-only build of PyTorch is installed"
        return False, "no NVIDIA GPU was found"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        if arch not in torch.cuda.get_arch_list():
            return False, (
                f"this PyTorch build does not support your GPU ({arch}); "
                "RTX 50-series cards need PyTorch 2.7+ built for CUDA 12.8"
            )
    except Exception:  # noqa: BLE001 - be permissive if the check itself fails
        pass
    return True, torch.cuda.get_device_name(0)


def create_engine(settings: Settings, name: str | None = None) -> EngineChoice:
    """Create (not load) the engine. 'auto' uses Chatterbox when CUDA works, else Pocket."""
    name = (name or settings.engine.name or "auto").lower()
    if name not in ENGINE_NAMES:
        raise ValueError(f"unknown engine '{name}' (choose from {', '.join(ENGINE_NAMES)})")
    if name == "fake":
        from nvg.engines.fake_engine import FakeEngine

        return EngineChoice(FakeEngine(), "fake engine selected")
    if name == "pocket":
        from nvg.engines.pocket_engine import PocketEngine

        return EngineChoice(PocketEngine(), "Pocket TTS selected")
    if name == "chatterbox":
        from nvg.engines.chatterbox_engine import ChatterboxEngine

        return EngineChoice(
            ChatterboxEngine(t3_model=settings.engine.chatterbox_model), "Chatterbox selected"
        )
    ok, detail = cuda_status()
    if ok:
        from nvg.engines.chatterbox_engine import ChatterboxEngine

        engine = ChatterboxEngine(t3_model=settings.engine.chatterbox_model)
        return EngineChoice(engine, f"GPU found: {detail}")
    from nvg.engines.pocket_engine import PocketEngine

    return EngineChoice(PocketEngine(), f"Using CPU fallback because {detail}")
