"""Emotion presets and the accent rule that turn a profile into per-line settings."""

from __future__ import annotations

from dataclasses import dataclass, field

from nvg.voicebank import Character, clamp

# emotion -> (exaggeration delta, cfg_weight delta, pace multiplier)
EMOTION_PRESETS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.0, 0.0, 1.0),
    "happy": (0.2, -0.1, 1.05),
    "excited": (0.4, -0.2, 1.1),
    "sad": (-0.1, 0.1, 0.92),
    "angry": (0.35, -0.1, 1.05),
    "calm": (-0.15, 0.1, 0.95),
    "scared": (0.3, -0.15, 1.08),
}

_EMOTION_ALIASES = {
    "": "neutral", "normal": "neutral", "default": "neutral", "none": "neutral",
    "blij": "happy", "joyeux": "happy", "content": "happy",
    "opgewonden": "excited", "enthousiast": "excited", "excité": "excited",
    "verdrietig": "sad", "triste": "sad",
    "boos": "angry", "kwaad": "angry", "fâché": "angry", "en colère": "angry",
    "rustig": "calm", "kalm": "calm", "calme": "calm",
    "bang": "scared", "angstig": "scared", "peur": "scared", "effrayé": "scared",
}  # fmt: skip


@dataclass
class LineSettings:
    exaggeration: float
    cfg_weight: float
    pace: float
    temperature: float
    emotion: str
    max_rate: float = 4.5  # syllables per second (see nvg/pacing.py)
    accent_guard: bool = False
    warnings: list[str] = field(default_factory=list)


def normalize_emotion(value: object) -> tuple[str, str | None]:
    """Return (emotion, warning). Unknown values fall back to neutral with a warning."""
    text = "" if value is None else str(value).strip().lower()
    if text == "nan":
        text = ""
    if text in EMOTION_PRESETS:
        return text, None
    if text in _EMOTION_ALIASES:
        return _EMOTION_ALIASES[text], None
    return "neutral", f"unknown emotion '{value}', used neutral"


def resolve_line_settings(
    character: Character,
    language: str,
    emotion: object = None,
    overrides: dict[str, float] | None = None,
) -> LineSettings:
    """Profile -> emotion preset -> UI overrides -> accent rule. Values are clamped."""
    name, warning = normalize_emotion(emotion)
    d_exag, d_cfg, pace_mult = EMOTION_PRESETS[name]
    values = {
        "exaggeration": character.exaggeration + d_exag,
        "cfg_weight": character.cfg_weight + d_cfg,
        "pace": character.pace * pace_mult,
        "temperature": character.temperature,
        # Emotions that speak faster (excited) may also go faster than the limit.
        "max_rate": character.max_rate * (1.0 if character.max_rate >= 10.0 else pace_mult),
    }
    for key, value in (overrides or {}).items():
        if key in values and value is not None:
            values[key] = float(value)
    values = {k: clamp(k, v) for k, v in values.items()}

    accent_guard = language != character.native_language
    if accent_guard:
        values["cfg_weight"] = 0.0
    return LineSettings(
        **values,
        emotion=name,
        accent_guard=accent_guard,
        warnings=[warning] if warning else [],
    )
