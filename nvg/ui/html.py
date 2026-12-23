"""Small HTML fragments for the UI. Classes are styled in theme.py; text is escaped."""

from __future__ import annotations

from html import escape

from nvg.emotions import LineSettings
from nvg.languages import SUPPORTED_LANGUAGES
from nvg.ui.context import AppContext
from nvg.version import app_version
from nvg.voicebank import MIN_REFERENCE_SECONDS, Character

CATEGORY_ICONS = {"boys": "👦", "girls": "👧", "men": "👨", "women": "👩", "animation": "🦊"}
CATEGORY_LABELS = {
    "boys": "Boys",
    "girls": "Girls",
    "men": "Men",
    "women": "Women",
    "animation": "Animation",
}
LANGUAGE_FLAGS = {"nl": "🇳🇱", "fr": "🇫🇷", "en": "🇬🇧"}


def language_label(code: str) -> str:
    return f"{LANGUAGE_FLAGS.get(code, '')} {SUPPORTED_LANGUAGES.get(code, code)}".strip()


def card_label(c: Character) -> str:
    """Two-line text for a voice card (Radio labels can't hold HTML)."""
    icon = CATEGORY_ICONS.get(c.category, "🎙️")
    flag = LANGUAGE_FLAGS.get(c.native_language, "")
    return f"{icon}  {c.display_name}\n{CATEGORY_LABELS.get(c.category, c.category)} · {flag}"


def header(ctx: AppContext) -> str:
    engine = ctx.engine
    gpu = escape(engine.device_description())
    engine_dot = "bad" if ctx.engine_error else ("" if engine.name == "chatterbox" else "warn")
    ff_dot = "" if ctx.ffmpeg else "bad"
    check_dot = "" if ctx.verifier else "warn"
    check_label = "Whisper check on" if ctx.verifier else "Whisper check off"
    n = len(ctx.bank.characters)
    voices_dot = "" if n else "warn"
    voices = f"{n} voice" + ("s" if n != 1 else "")
    engine_names = {
        "chatterbox": "Chatterbox Multilingual",
        "pocket": "Pocket TTS (CPU)",
        "fake": "Test engine",
    }
    return f"""
<div class="nvg-header">
  <div class="nvg-brand">
    <div class="nvg-logo">🎙️</div>
    <div>
      <p class="nvg-title">Natural Voice Generator</p>
      <p class="nvg-subtitle">Character voicelines in Dutch, French and English, on your own PC</p>
      <p class="nvg-version">{escape(app_version())}</p>
    </div>
  </div>
  <div class="nvg-chips">
    <span class="nvg-chip"><span class="nvg-dot {engine_dot}"></span>
      {escape(engine_names.get(engine.name, engine.name))}</span>
    <span class="nvg-chip">⚡ {gpu}</span>
    <span class="nvg-chip"><span class="nvg-dot {voices_dot}"></span>{voices}</span>
    <span class="nvg-chip"><span class="nvg-dot {check_dot}"></span>{check_label}</span>
    <span class="nvg-chip"><span class="nvg-dot {ff_dot}"></span>
      FFmpeg {"ready" if ctx.ffmpeg else "missing"}</span>
  </div>
</div>"""


def banners(ctx: AppContext) -> str:
    """Warnings about the environment; empty string when everything is fine."""
    out = []
    if ctx.engine_error:
        out.append(("bad", f"<b>The voice model could not start.</b> {escape(ctx.engine_error)}"))
    if ctx.engine.name == "pocket":
        out.append(
            (
                "warn",
                f"<b>Running on the CPU fallback (Pocket TTS).</b> "
                f"{escape(ctx.engine_reason)}. Emotion sliders have less effect.",
            )
        )
    if ctx.engine.name == "fake":
        out.append(
            (
                "info",
                "<b>Test engine.</b> It plays tones instead of voices, for trying "
                "out the interface.",
            )
        )
    if ctx.verifier_error:
        out.append(
            (
                "warn",
                f"<b>The Whisper pronunciation check could not start.</b> "
                f"{escape(ctx.verifier_error)}. Lines are generated without it.",
            )
        )
    if not ctx.ffmpeg:
        out.append(
            (
                "bad",
                "<b>FFmpeg was not found.</b> Previews still work, but exporting and "
                "batch runs need it. Install it with <code>winget install "
                "Gyan.FFmpeg</code>, then restart the app.",
            )
        )
    if not ctx.bank.characters:
        out.append(
            (
                "info",
                "<b>No voices yet.</b> Add one with <i>New voice</i> in the Voice "
                "Studio, or put a folder in <code>voices/</code> (see "
                "voices/README.md).",
            )
        )
    for item in ctx.bank.unavailable:
        out.append(
            ("warn", f"<b>Voice '{escape(item.id)}' is unavailable:</b> {escape(item.reason)}")
        )
    return "".join(f'<div class="nvg-banner {kind}">{text}</div>' for kind, text in out)


def character_panel(c: Character | None, line: LineSettings | None, language: str) -> str:
    if c is None:
        return '<div class="nvg-empty">Pick a voice on the left to get started.</div>'
    icon = CATEGORY_ICONS.get(c.category, "🎙️")
    tags = [f'<span class="nvg-tag">{escape(t)}</span>' for t in c.tags]
    tags.insert(
        0, f'<span class="nvg-tag muted">Recorded in {language_label(c.native_language)}</span>'
    )
    if line and line.accent_guard:
        tags.append(
            '<span class="nvg-tag guard" title="The clip is in another language, so cfg weight '
            'is set to 0 to avoid carrying over its accent.">🛡️ Accent guard on</span>'
        )
    warnings = "".join(f"<li>{escape(w)}</li>" for w in c.warnings)
    desc = escape(c.description) if c.description else CATEGORY_LABELS.get(c.category, "")
    return f"""
<div class="nvg-char">
  <div class="nvg-avatar">{icon}</div>
  <div><h3>{escape(c.display_name)}</h3><p>{desc}</p></div>
</div>
<div class="nvg-tags">{"".join(tags)}</div>
{f'<ul class="nvg-warn-list">{warnings}</ul>' if warnings else ""}"""


def stats(summary: dict[str, int]) -> str:
    items = [
        ("", summary["rows"], "rows"),
        ("todo", summary["to_generate"], "to generate"),
        ("ok", summary["already_done"], "already done"),
        ("skip", summary["skipped"], "skipped"),
        ("err", summary["errors"], "with errors"),
    ]
    cells = "".join(
        f'<div class="nvg-stat {cls}"><b>{value}</b><span>{label}</span></div>'
        for cls, value, label in items
    )
    return f'<div class="nvg-stats">{cells}</div>'


def problems(lines: list[str], limit: int = 200) -> str:
    if not lines:
        return ""
    shown = "".join(f"<li>{escape(line)}</li>" for line in lines[:limit])
    more = f"<li>… and {len(lines) - limit} more</li>" if len(lines) > limit else ""
    return f'<ul class="nvg-problems">{shown}{more}</ul>'


def progress(done: int, total: int, label: str, sub: str = "") -> str:
    pct = 0 if total == 0 else round(100 * done / total)
    return f"""
<div class="nvg-progress">
  <div class="nvg-progress-top"><span>{escape(label)}</span><span>{pct}%</span></div>
  <div class="nvg-bar"><div style="width:{pct}%"></div></div>
  <div class="nvg-progress-sub">{escape(sub)}</div>
</div>"""


def format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{round(minutes)} min"
    return f"{int(minutes // 60)} h {round(minutes % 60)} min"


def verification(check: str, heard: str, intended: str) -> str:
    """Result line under the Studio preview."""
    if not check:
        return ""
    ok = check.startswith("ok")
    icon, cls = ("✓", "ok") if ok else ("⚠", "warn")
    note = check if ok else "words did not match after several tries; listen before using it"
    return (
        f'<div class="nvg-verify {cls}"><b>{icon} Whisper heard:</b> “{escape(heard)}”'
        f"<span>{escape(note)}</span></div>"
    )


def clip_length(seconds: float | None, original: float | None = None) -> str:
    """Hint under the New voice clip: its full length and whether it fits.

    `original` is the length before the app shortened a long clip.
    """
    if seconds is None:
        return ""
    if original is not None:
        return (
            f'<div class="nvg-clip warn">Your clip was <b>{original:.0f} s</b>; kept the first '
            f"<b>{seconds:.0f} s</b> so it fits in the player. The voice model only listens to "
            "the first 10 s: trim it to your best 5–10 s with ✂.</div>"
        )
    length = f"<b>{seconds:.1f} s</b>"
    if seconds < MIN_REFERENCE_SECONDS:
        return (
            f'<div class="nvg-clip warn">Clip length {length}: too short, use at least '
            f"{MIN_REFERENCE_SECONDS:.0f} s (5–10 s works best).</div>"
        )
    if seconds > 10:
        return (
            f'<div class="nvg-clip warn">Clip length {length}: the voice model only listens '
            "to the first 10 s. Trim it to your best 5–10 s with ✂ in the player.</div>"
        )
    return f'<div class="nvg-clip ok">Clip length {length} ✓</div>'


def take_result(how: str, heard: str, passed: bool | None, intended: str) -> str:
    """Line under a new take in Fix pronunciation: how it was made and what Whisper heard."""
    made = "from your own recording" if how == "own recording" else "from the spoken-as text"
    if passed is None:
        return (
            f'<div class="nvg-verify"><b>New take {made}.</b>'
            "<span>Listen, then press ✓ Use this take or ↻ Try again.</span></div>"
        )
    icon, cls = ("✓", "ok") if passed else ("⚠", "warn")
    note = "matches the text" if passed else f"the text is “{escape(intended)}”: listen carefully"
    return (
        f'<div class="nvg-verify {cls}"><b>{icon} New take {made}. Whisper heard:</b> '
        f"“{escape(heard)}”<span>{note}</span></div>"
    )


def queue_line(position: int, total: int, line_id: str, text: str, heard: str) -> str:
    """Header while stepping through flagged lines: which line, what to say."""
    was = f"<span>Whisper heard: “{escape(heard)}”</span>" if heard else ""
    return (
        f'<div class="nvg-queue"><div><b>Flagged line {position} of {total}</b> · '
        f"<code>{escape(line_id)}</code></div><div>Say: “{escape(text)}”</div>{was}"
        "<small>Record it with the mic below: the new take is made when you stop. Or write "
        "it in Spoken as. ✓ Use this take saves it and moves to the next line.</small></div>"
    )


def queue_done(total: int) -> str:
    return (
        f'<div class="nvg-queue done"><b>✓ All {total} flagged lines handled.</b>'
        "<small>Download the zip or the updated sheet, or copy to the export folder.</small>"
        "</div>"
    )


def recording(device: str) -> str:
    return (
        f'<div class="nvg-rec">● Recording from <b>{escape(device)}</b>… say the line, then '
        "press ⏹ Stop + make take.</div>"
    )


def sound_list(names: list[str], folder: str) -> str:
    """The sound files the sheet's "sound" column can use."""
    if not names:
        return (
            f'<div class="nvg-sounds empty">No sounds yet. Put files (wav, mp3, ogg…) in '
            f"<code>{escape(folder)}</code>, then click Refresh.</div>"
        )
    chips = "".join(f"<span>{escape(n)}</span>" for n in names)
    return f'<div class="nvg-sounds"><b>{len(names)} sounds</b><div>{chips}</div></div>'
