"""Check that this PC is ready to run the Natural Voice Generator.

Usage: python check_setup.py
Prints one line per check with OK / WARN / FAIL and what to do about problems.
"""

from __future__ import annotations

import importlib
import shutil
import sys

from nvg.audio_export import find_ffmpeg
from nvg.engines.factory import cuda_status
from nvg.settings import load_settings
from nvg.voicebank import load_voice_bank

results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status:4}] {name}" + (f": {detail}" if detail else ""))


def main() -> int:
    settings = load_settings()
    v = sys.version_info
    if (v.major, v.minor) == (3, 11):
        report("OK", "Python", sys.version.split()[0])
    else:
        report("WARN", "Python", f"{v.major}.{v.minor} found; 3.11 is recommended")

    try:
        import torch

        report("OK", "PyTorch", f"{torch.__version__} (CUDA {torch.version.cuda})")
    except ImportError:
        report("FAIL", "PyTorch", "not installed; see step 1 in requirements.txt")

    ok, detail = cuda_status()
    report("OK" if ok else "WARN", "GPU", detail if ok else f"{detail}; CPU fallback will be used")

    for module, label in [
        ("chatterbox.mtl_tts", "chatterbox-tts"),
        ("pocket_tts", "pocket-tts"),
        ("gradio", "gradio"),
        ("pandas", "pandas"),
        ("openpyxl", "openpyxl"),
        ("xlrd", "xlrd (.xls)"),
        ("odf", "odfpy (.ods)"),
        ("soundfile", "soundfile"),
    ]:
        try:
            importlib.import_module(module)
            report("OK", label)
        except Exception as exc:  # noqa: BLE001 - report any import problem
            report("FAIL", label, f"{type(exc).__name__}: {exc}")

    ffmpeg = find_ffmpeg(settings.audio.ffmpeg_path)
    if ffmpeg:
        report("OK", "FFmpeg", ffmpeg)
    else:
        report("FAIL", "FFmpeg", "not found; run: winget install Gyan.FFmpeg (then a new terminal)")
    if not shutil.which("git"):
        report("WARN", "Git", "not found; needed to install resemble-perth")
    from nvg import mic

    inputs = mic.list_inputs()
    if inputs:
        report("OK", "Microphones", ", ".join(d.label for d in inputs))
    elif not mic.available():
        report("WARN", "Microphones", "sounddevice missing: pip install sounddevice==0.5.2")
    else:
        report("WARN", "Microphones", "no audio input found (recording in the app won't work)")

    bank = load_voice_bank(settings.voices_dir)
    if bank.characters:
        report("OK", "Voice bank", f"{len(bank.characters)} character(s)")
    else:
        report("WARN", "Voice bank", f"no characters yet in {settings.voices_dir}")
    for item in bank.unavailable:
        report("WARN", f"Voice '{item.id}'", item.reason)
    for character in bank.characters.values():
        for warning in character.warnings:
            report("WARN", f"Voice '{character.id}'", warning)

    failed = sum(1 for s, _, _ in results if s == "FAIL")
    print("\nAll good!" if not failed else f"\n{failed} problem(s) to fix (see FAIL lines).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
