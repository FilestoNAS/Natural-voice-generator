import json
import subprocess

import numpy as np
import pytest
from conftest import needs_ffmpeg

from nvg.audio_export import (
    ExportOptions,
    FFmpegError,
    export_audio,
    normalize_channels,
    normalize_format,
)
from nvg.settings import AudioSettings


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return json.loads(out)["streams"][0]


def loudness(path):
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "apad=pad_dur=3,ebur128",
         "-f", "null", "-"], capture_output=True, text=True,
    )  # fmt: skip
    summary = proc.stderr.split("Summary:")[-1]
    return float(summary.split("I:")[1].split("LUFS")[0])


def voice_like(seconds=4.0, sr=24000):
    t = np.arange(int(seconds * sr)) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    return (0.05 * env * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr


def test_normalizers():
    assert normalize_format("MP3") == ("mp3", None)
    assert normalize_format(".ogg") == ("ogg", None)
    assert normalize_format("") == ("wav", None)
    assert normalize_format("flac")[0] == "wav" and normalize_format("flac")[1]
    assert normalize_channels("2") == ("stereo", None)
    assert normalize_channels("Mono") == ("mono", None)
    assert normalize_channels("5.1")[1]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fmt", "channels", "codec", "n"),
    [("wav", "mono", "pcm_s16le", 1), ("mp3", "stereo", "mp3", 2), ("ogg", "mono", "vorbis", 1),
     ("wav", "stereo", "pcm_s16le", 2)],
)  # fmt: skip
def test_export_formats_channels_rate_loudness(tmp_path, fmt, channels, codec, n):
    audio, sr = voice_like()
    out = export_audio(audio, sr, tmp_path / "line", ExportOptions(fmt, channels), AudioSettings())
    assert out.suffix == f".{fmt}" and out.exists()
    stream = probe(out)
    assert stream["codec_name"] == codec
    assert stream["channels"] == n
    assert int(stream["sample_rate"]) == 44100
    assert abs(loudness(out) - (-16.0)) < 1.0


@needs_ffmpeg
def test_short_clip_and_pace(tmp_path):
    audio, sr = voice_like(seconds=0.6)
    out = export_audio(audio, sr, tmp_path / "short", ExportOptions("wav", "mono", pace=1.2),
                       AudioSettings())  # fmt: skip
    duration = float(probe(out)["duration"])
    assert 0.4 < duration < 0.6  # 0.6 s sped up by 1.2


@needs_ffmpeg
def test_silence_is_an_error(tmp_path):
    with pytest.raises(FFmpegError, match="silent"):
        export_audio(np.zeros(24000, np.float32), 24000, tmp_path / "s", ExportOptions(),
                     AudioSettings())  # fmt: skip


def test_missing_ffmpeg_is_reported(tmp_path):
    settings = AudioSettings(ffmpeg_path=str(tmp_path / "nope" / "ffmpeg.exe"))
    with pytest.raises(FFmpegError, match="not found"):
        export_audio(np.ones(10, np.float32), 24000, tmp_path / "x", ExportOptions(), settings)
