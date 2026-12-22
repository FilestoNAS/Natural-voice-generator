import numpy as np
from test_batch import sheet  # noqa: F401 - fixture

from nvg.batch import plan_batch
from nvg.emotions import resolve_line_settings
from nvg.pacing import count_syllables, line_pace, paced, speaking_rate, speech_seconds

SR = 16000


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), np.float32)


def test_count_syllables():
    assert count_syllables("Hoi! Ik ben Lolo.", "nl") == 5
    assert count_syllables("Goedemorgen allemaal", "nl") == 7
    assert count_syllables("time to make a table", "en") == 6  # silent e, but ta-ble
    assert count_syllables("Ils parlent", "fr") == 2  # par-lent: silent -ent


def test_speech_seconds_leaves_out_pauses():
    audio = np.concatenate([silence(0.5), tone(1.0), silence(0.6), tone(1.0), silence(0.1),
                            tone(0.5), silence(0.5)])  # fmt: skip
    # 2.5 s of sound; the 0.1 s gap stays (natural), the 0.6 s pause and the edges go
    assert abs(speech_seconds(audio, SR) - 2.6) < 0.05


def test_paced_slows_down_only_fast_lines():
    assert paced(1.0, None, 6.0) == 1.0  # too short to judge
    assert paced(1.0, 5.0, 6.0) == 1.0  # already calm
    assert paced(1.0, 7.5, 6.0) == 0.8  # 6 / 7.5
    assert paced(1.0, 9.0, 6.0) == 0.8  # never more than 20 % slower
    assert paced(1.0, 9.0, 10.0) == 1.0  # 10 = off
    assert paced(1.1, 6.0, 6.0) == 1.0  # a faster voice pace is capped too


def test_line_pace_end_to_end():
    text = "Dit is een vrij lange zin die veel te snel wordt uitgesproken"  # 16 syllables
    fast = tone(2.5)  # 6.4 syllables per second
    assert round(speaking_rate(fast, SR, text, "nl"), 1) == 6.4
    assert line_pace(fast, SR, text, "nl", 1.0, 6.0) == 0.938


def test_emotion_scales_the_limit(bank):
    tim = bank.characters["tim"]
    tim.max_rate = 6.0
    assert resolve_line_settings(tim, "nl", "neutral").max_rate == 6.0
    excited = resolve_line_settings(tim, "nl", "excited")
    assert excited.max_rate > 6.0
    assert resolve_line_settings(tim, "nl", None, {"max_rate": 4.5}).max_rate == 4.5
    tim.max_rate = 10.0
    assert resolve_line_settings(tim, "nl", "calm").max_rate == 10.0  # off stays off


def test_plan_format_override(sheet, bank, settings):  # noqa: F811
    plan = plan_batch(sheet, bank, settings, fmt="mp3", channels="stereo")
    assert {r.fmt for r in plan.rows} == {"mp3"}
    assert {r.channels for r in plan.rows} == {"stereo"}
    assert {r.fmt for r in plan_batch(sheet, bank, settings).rows} != {"mp3"}
