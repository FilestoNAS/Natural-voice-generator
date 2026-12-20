"""FFmpeg export: loudness normalization, tempo, 44.1 kHz, mono/stereo, WAV/MP3/OGG."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from nvg.settings import AudioSettings

FORMATS: dict[str, list[str]] = {
    "wav": ["-c:a", "pcm_s16le"],
    "mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
    "ogg": ["-c:a", "libvorbis", "-q:a", "6"],
}
CHANNELS = {"mono": 1, "stereo": 2}
_CHANNEL_ALIASES = {"1": "mono", "mono": "mono", "m": "mono", "2": "stereo", "stereo": "stereo",
                    "s": "stereo", "1.0": "mono", "2.0": "stereo"}  # fmt: skip
_MEASURE_PAD_SECONDS = 3.0  # loudnorm is unreliable on very short clips
_CREATE_NO_WINDOW = 0x08000000  # Windows: don't flash a console window per FFmpeg call


class FFmpegError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportOptions:
    fmt: str = "wav"
    channels: str = "mono"
    pace: float = 1.0


def normalize_format(value: object) -> tuple[str, str | None]:
    text = "" if value is None else str(value).strip().lower().lstrip(".")
    if text in ("", "nan"):
        return "wav", None
    if text in FORMATS:
        return text, None
    if text == "vorbis":
        return "ogg", None
    return "wav", f"unknown format '{value}', used wav"


def normalize_channels(value: object) -> tuple[str, str | None]:
    text = "" if value is None else str(value).strip().lower()
    if text in ("", "nan"):
        return "mono", None
    if text in _CHANNEL_ALIASES:
        return _CHANNEL_ALIASES[text], None
    return "mono", f"unknown channels '{value}', used mono"


def find_ffmpeg(configured: str = "") -> str | None:
    """Return the ffmpeg executable path, or None when it can't be found."""
    if configured:
        path = Path(configured)
        if path.is_file():
            return str(path)
        found = shutil.which(configured)
        return found
    return shutil.which("ffmpeg")


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, object] = {}
    if hasattr(subprocess, "STARTUPINFO"):  # Windows
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", **kwargs)  # fmt: skip
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        raise FFmpegError(f"ffmpeg failed: {tail}")
    return proc


def _tempo_filter(pace: float) -> str | None:
    if abs(pace - 1.0) < 1e-3:
        return None
    return f"atempo={max(0.5, min(2.0, pace)):.4f}"


def _measure_loudness(ffmpeg: str, src: Path, pre: str | None, audio: AudioSettings) -> dict:
    """First loudnorm pass. Short clips are padded with silence for measuring only."""
    filters = [f for f in (pre, f"apad=pad_dur={_MEASURE_PAD_SECONDS}") if f]
    filters.append(
        f"loudnorm=I={audio.loudness_lufs}:TP={audio.true_peak_db}:LRA={audio.loudness_range}"
        ":print_format=json"
    )
    proc = _run([ffmpeg, "-hide_banner", "-nostats", "-i", str(src), "-af", ",".join(filters),
                 "-f", "null", "-"])  # fmt: skip
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    if not match:
        raise FFmpegError("could not read loudness measurement from ffmpeg")
    return json.loads(match.group(0))


def export_audio(
    audio: np.ndarray,
    sample_rate: int,
    dst: Path,
    options: ExportOptions,
    settings: AudioSettings,
    ffmpeg: str | None = None,
) -> Path:
    """Write audio to dst (extension is set from options.fmt). Returns the final path."""
    ffmpeg = ffmpeg or find_ffmpeg(settings.ffmpeg_path)
    if not ffmpeg:
        raise FFmpegError("ffmpeg not found (install it or set ffmpeg_path in settings.toml)")
    if options.fmt not in FORMATS:
        raise ValueError(f"unsupported format '{options.fmt}'")
    if options.channels not in CHANNELS:
        raise ValueError(f"unsupported channels '{options.channels}'")

    dst = dst.with_suffix(f".{options.fmt}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nvg_") as tmp:
        src = Path(tmp) / "raw.wav"
        sf.write(str(src), np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate,
                 subtype="FLOAT")  # fmt: skip
        tempo = _tempo_filter(options.pace)
        m = _measure_loudness(ffmpeg, src, tempo, settings)
        if not np.isfinite(float(m["input_i"])):  # digital silence
            raise FFmpegError("audio is silent")
        loudnorm = (
            f"loudnorm=I={settings.loudness_lufs}:TP={settings.true_peak_db}"
            f":LRA={settings.loudness_range}:measured_I={m['input_i']}"
            f":measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true"
        )
        resample = f"aresample={settings.sample_rate}"
        if _has_soxr(ffmpeg):
            resample += ":resampler=soxr"
        chain = ",".join(f for f in (tempo, loudnorm, resample) if f)
        part = dst.with_name(f"{dst.stem}.part{dst.suffix}")
        _run([ffmpeg, "-hide_banner", "-nostats", "-y", "-i", str(src), "-af", chain,
              "-ar", str(settings.sample_rate), "-ac", str(CHANNELS[options.channels]),
              *FORMATS[options.fmt], str(part)])  # fmt: skip
        part.replace(dst)
    return dst


_SOXR_CACHE: dict[str, bool] = {}


def _has_soxr(ffmpeg: str) -> bool:
    if ffmpeg not in _SOXR_CACHE:
        try:
            proc = _run([ffmpeg, "-hide_banner", "-version"])
            _SOXR_CACHE[ffmpeg] = "--enable-libsoxr" in proc.stdout
        except FFmpegError:
            _SOXR_CACHE[ffmpeg] = False
    return _SOXR_CACHE[ffmpeg]


def decode_audio(path: Path, ffmpeg: str, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio file (wav/mp3/ogg) to mono float32 at sample_rate via FFmpeg."""
    kwargs: dict[str, object] = {}
    if hasattr(subprocess, "STARTUPINFO"):
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-ac", "1", "-ar",
         str(sample_rate), "-f", "f32le", "-"],
        capture_output=True, **kwargs,
    )  # fmt: skip
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise FFmpegError("could not read audio: " + " ".join(tail))
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
