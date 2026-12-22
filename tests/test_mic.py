import numpy as np
import soundfile as sf

from nvg.mic import InputDevice, Recorder, list_inputs


class FakeSD:
    """Stands in for sounddevice: 3 host APIs listing the same mics, like Windows."""

    class default:
        device = (4, 0)

    def query_hostapis(self):
        return [{"name": "MME"}, {"name": "Windows WASAPI"}, {"name": "Windows WDM-KS"}]

    def query_devices(self):
        def dev(name, api, ins=1, sr=44100):
            return {"name": name, "hostapi": api, "max_input_channels": ins,
                    "default_samplerate": sr}  # fmt: skip

        return [
            dev("Microsoft Sound Mapper - Input", 0),
            dev("Microphone (GameDAC Chat)", 0),
            dev("Line In / Microphone (Waves Sou", 0, 2),  # MME cuts at 31 chars
            dev("Speakers (GameDAC Game)", 0, ins=0),
            dev("Microphone (GameDAC Chat)", 1, sr=48000),
            dev("Line In / Microphone (Waves SoundGrid)", 1, 2, 48000),
            dev("Microphone (GameDAC Chat)", 2),
        ]

    class InputStream:
        def __init__(self, device, channels, samplerate, dtype, callback):
            self.callback, self.channels, self.sr = callback, channels, samplerate

        def start(self):
            t = np.arange(self.sr) / self.sr
            block = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            self.callback(np.repeat(block[:, None], self.channels, axis=1), self.sr, None, None)

        def stop(self):
            pass

        def close(self):
            pass


def test_list_inputs_one_entry_per_mic_default_first():
    devices = list_inputs(FakeSD())
    assert [d.name for d in devices] == [
        "Microphone (GameDAC Chat)",
        "Line In / Microphone (Waves SoundGrid)",
    ]
    assert devices[0].default and devices[0].index == 4 and devices[0].samplerate == 48000
    assert devices[1].channels == 2 and devices[0].label.endswith("(default)")


def test_list_inputs_without_sounddevice_is_empty(monkeypatch):
    import nvg.mic

    monkeypatch.setattr(nvg.mic, "_sounddevice", lambda: None)
    assert list_inputs() == []


def test_recorder_writes_mono_wav(tmp_path):
    rec = Recorder(FakeSD())
    rec.start(InputDevice(5, "Line In", 48000, 2))
    assert rec.recording
    out = rec.stop(tmp_path / "me.wav")
    data, sr = sf.read(out)
    assert sr == 48000 and data.ndim == 1 and len(data) == 48000
    assert not rec.recording
