"""Record from a microphone on this PC (not through the browser).

The app runs on the user's own PC, so it can open the PC's audio inputs directly with
`sounddevice` (PortAudio). That avoids browser microphone permissions entirely. Every
call degrades gracefully: without sounddevice or without inputs, list_inputs() is
empty and the UI keeps the browser recorder only.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Windows lists every device once per host API. Prefer the one that gives full names
# and works in shared mode; WDM-KS needs exclusive access, so it is skipped.
_HOSTAPI_ORDER = ("Windows WASAPI", "MME", "Windows DirectSound")
_SKIP_HOSTAPIS = ("Windows WDM-KS",)
_SKIP_NAMES = ("Microsoft Sound Mapper", "Primary Sound Capture Driver")


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    samplerate: int
    channels: int
    default: bool = False

    @property
    def label(self) -> str:
        return f"{self.name} (default)" if self.default else self.name


def _sounddevice():
    try:
        import sounddevice as sd  # noqa: PLC0415 - optional, needs PortAudio
    except (ImportError, OSError):
        return None
    return sd


def available() -> bool:
    return _sounddevice() is not None


def list_inputs(sd=None) -> list[InputDevice]:
    """Audio inputs of this PC, one entry per physical device, default first."""
    sd = sd or _sounddevice()
    if sd is None:
        return []
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in = sd.default.device[0] if sd.default.device else -1
    except Exception:  # noqa: BLE001 - PortAudio errors vary per driver
        return []
    rank = {name: i for i, name in enumerate(_HOSTAPI_ORDER)}
    groups: dict[str, list[tuple[int, int, dict]]] = {}
    for index, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) < 1:
            continue
        api = hostapis[dev["hostapi"]]["name"] if hostapis else ""
        name = str(dev["name"]).strip()
        if api in _SKIP_HOSTAPIS or name.startswith(_SKIP_NAMES):
            continue
        key = name.lower()[:31]  # MME cuts names at 31 characters
        groups.setdefault(key, []).append((rank.get(api, len(rank)), index, dev))
    out = []
    for entries in groups.values():
        _, index, dev = min(entries, key=lambda e: e[0])  # best host API
        name = max((str(e[2]["name"]).strip() for e in entries), key=len)  # full name
        out.append(
            InputDevice(
                index=index,
                name=name,
                samplerate=int(dev.get("default_samplerate") or 48000),
                channels=min(2, int(dev["max_input_channels"])),
                default=any(e[1] == default_in for e in entries),
            )
        )
    out.sort(key=lambda d: (not d.default, d.name.lower()))
    return out


class Recorder:
    """One recording at a time from a PC input; stop() writes a WAV file."""

    def __init__(self, sd=None) -> None:
        self._sd = sd
        self._lock = threading.Lock()
        self._stream = None
        self._frames: list[np.ndarray] = []
        self._samplerate = 0

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self, device: InputDevice) -> None:
        sd = self._sd or _sounddevice()
        if sd is None:
            raise RuntimeError("recording from the PC needs the 'sounddevice' package")
        with self._lock:
            self._close()
            self._frames = []
            self._samplerate = device.samplerate

            def callback(indata, frames, time, status):  # noqa: ARG001 - PortAudio API
                self._frames.append(indata.copy())

            stream = sd.InputStream(
                device=device.index,
                channels=device.channels,
                samplerate=device.samplerate,
                dtype="float32",
                callback=callback,
            )
            stream.start()
            self._stream = stream

    def stop(self, dst: Path) -> Path:
        """Stop and save as mono WAV. Raises if nothing was recorded."""
        import soundfile as sf

        with self._lock:
            if self._stream is None:
                raise RuntimeError("not recording")
            self._close()
            if not self._frames:
                raise RuntimeError("nothing was recorded")
            audio = np.concatenate(self._frames).astype(np.float32)
            self._frames = []
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        if mono.size < self._samplerate * 0.3:
            raise RuntimeError("the recording is too short")
        if float(np.max(np.abs(mono))) < 1e-4:
            raise RuntimeError("the recording is silent: is this the right microphone?")
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), mono, self._samplerate)
        return dst

    def _close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
