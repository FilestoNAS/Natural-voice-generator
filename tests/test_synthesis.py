"""Ghost-voice trimming for very short lines."""

import numpy as np


def _tone(seconds, rate=24000, freq=220.0, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_ghost_tail_after_a_short_word_is_cut():
    from nvg.synthesis import trim_ghost_tail

    rate = 24000
    word, ghost = _tone(0.4), _tone(0.8, freq=330)
    audio = np.concatenate([word, np.zeros(int(0.5 * rate), np.float32), ghost])
    out = trim_ghost_tail(audio, rate)
    assert 0.4 * rate < out.size < 0.6 * rate
    assert abs(out[-1]) < 1e-3  # faded out


def test_a_word_without_a_ghost_is_left_alone():
    from nvg.synthesis import trim_ghost_tail

    rate = 24000
    audio = np.concatenate([_tone(0.5), np.zeros(int(0.6 * rate), np.float32)])
    assert trim_ghost_tail(audio, rate).size == audio.size
    short_pause = np.concatenate([_tone(0.3), np.zeros(int(0.15 * rate), np.float32), _tone(0.3)])
    assert trim_ghost_tail(short_pause, rate).size == short_pause.size
