"""Natural Voice Generator: start the local web app.

Usage:
    python app.py                    # auto: Chatterbox on your GPU, else Pocket TTS on CPU
    python app.py --engine fake      # try the interface without loading a model
    python app.py --no-browser       # don't open a browser tab
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # 100% local: no usage pings

import argparse
import sys
import time
from pathlib import Path

from nvg.engines.factory import ENGINE_NAMES, EngineChoice, create_engine
from nvg.settings import load_settings


def load_engine(settings, name: str | None) -> tuple[EngineChoice, str | None]:
    """Create and load the engine. In auto mode a failed GPU start falls back to Pocket TTS."""
    choice = create_engine(settings, name)
    print(f"Engine: {choice.engine.name} ({choice.reason})")
    print("Loading the voice model. The first run downloads it, which can take a while…")
    started = time.perf_counter()
    try:
        choice.engine.load()
        print(
            f"Model ready in {time.perf_counter() - started:.0f}s on "
            f"{choice.engine.device_description()}"
        )
        return choice, None
    except Exception as exc:  # noqa: BLE001 - shown in the UI, then fall back
        error = f"{choice.engine.name} failed to load: {type(exc).__name__}: {exc}"
        print(error, file=sys.stderr)
        if (name or settings.engine.name) != "auto" or choice.engine.name == "pocket":
            from nvg.engines.fake_engine import FakeEngine

            fake = FakeEngine()
            fake.load()
            return EngineChoice(fake, "model failed to load"), error
        fallback = create_engine(settings, "pocket")
        fallback.engine.load()
        return EngineChoice(fallback.engine, "the GPU model failed to load"), error


def main() -> None:
    parser = argparse.ArgumentParser(description="Natural Voice Generator")
    parser.add_argument("--engine", choices=ENGINE_NAMES, help="override config/settings.toml")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    parser.add_argument("--port", type=int, help="override the port (default 7860)")
    parser.add_argument("--config", type=Path, help="settings file (default config/settings.toml)")
    args = parser.parse_args()

    settings = load_settings(args.config)
    if args.port:
        settings.ui.port = args.port
    choice, error = load_engine(settings, args.engine)

    from nvg.ui.app import build_app, launch_kwargs
    from nvg.ui.context import AppContext

    ctx = AppContext.create(settings, choice.engine, choice.reason, error)
    demo = build_app(ctx)
    demo.launch(inbrowser=not args.no_browser, **launch_kwargs(ctx))


if __name__ == "__main__":
    main()
