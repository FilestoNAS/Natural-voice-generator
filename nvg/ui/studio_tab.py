"""Tab 1: Voice Studio. Pick a voice, tune it, type a line, preview and export."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from nvg.audio_export import ExportOptions, FFmpegError, export_audio
from nvg.batch import safe_filename
from nvg.emotions import EMOTION_PRESETS, resolve_line_settings
from nvg.export_folder import ExportFolderError, copy_into, resolve_export_folder
from nvg.languages import SUPPORTED_LANGUAGES
from nvg.pacing import line_pace
from nvg.synthesis import SynthesisError, synthesize_verified
from nvg.ui import html
from nvg.ui.context import AppContext
from nvg.ui.folder import FolderPicker, folder_picker
from nvg.voicebank import (
    CATEGORIES,
    CLIP_KEEP_SECONDS,
    RANGES,
    VoiceBank,
    clip_seconds,
    create_character,
    delete_character,
    move_character,
    save_profile_settings,
    shorten_clip,
    shortened_from,
)

ALL = "all"
CATEGORY_FILTERS = [("✨ All", ALL)] + [
    (f"{html.CATEGORY_ICONS[c]} {html.CATEGORY_LABELS[c]}", c) for c in CATEGORIES
]
LANGUAGE_CHOICES = [(html.language_label(code), code) for code in SUPPORTED_LANGUAGES]
EMOTION_CHOICES = [(name.capitalize(), name) for name in EMOTION_PRESETS]
NO_MATCH_HTML = (
    '<div class="nvg-empty">No voices match. Try another filter, or add one below.</div>'
)
# Gradio 6 note: a component hidden with gr.update(visible=False) may not reappear
# after a later visible=True update, so this file never hides things via updates.
SAMPLE_LINES = {
    "nl": "Hoi! Wat leuk dat je er bent. Zullen we samen op avontuur gaan?",
    "fr": "Coucou ! Je suis tellement content de te voir. On part à l'aventure ?",
    "en": "Hi there! I'm so happy to see you. Shall we go on an adventure together?",
}


@dataclass
class StudioOutputs:
    """What the app shell needs to restore the last voice and language on page load."""

    last_choice: gr.BrowserState
    restore: Callable[[list[str] | None], list]
    restore_outputs: list[gr.components.Component]
    folder: FolderPicker


def voice_choices(bank: VoiceBank, category: str = ALL, query: str = "") -> list[tuple[str, str]]:
    query = (query or "").strip().lower()
    out = []
    for c in sorted(bank.characters.values(), key=lambda c: (c.category, c.display_name.lower())):
        if category not in (ALL, None, "") and c.category != category:
            continue
        haystack = " ".join([c.id, c.display_name, c.description, *c.tags]).lower()
        if query and query not in haystack:
            continue
        out.append((html.card_label(c), c.id))
    return out


def _slider_updates(ctx: AppContext, char_id: str | None, emotion: str, language: str) -> list:
    c = ctx.bank.characters.get(char_id or "")
    style = ctx.engine.supports_style_controls
    if c is None:
        return [gr.update()] * 5
    base = resolve_line_settings(c, c.native_language, emotion)  # values before accent guard
    return [
        gr.update(value=round(base.exaggeration, 2), interactive=style),
        gr.update(value=round(base.cfg_weight, 2), interactive=style),
        gr.update(value=round(base.pace, 2)),
        gr.update(value=round(base.temperature, 2)),
        gr.update(value=round(c.max_rate, 1)),
    ]


def build_studio_tab(
    ctx: AppContext,
    refresh_shell: list[gr.components.Component],
    folder_saved: gr.BrowserState,
) -> StudioOutputs:
    """Build the tab inside the current gr.Tab context."""
    last_choice = gr.BrowserState(["", "en"], storage_key="nvg-studio-last")
    take = gr.State(None)  # last generated line: raw audio + settings, for exporting

    with gr.Row(equal_height=False):
        # ---------------- left: voice picker ----------------
        with gr.Column(scale=3, min_width=360):
            with gr.Group():
                with gr.Row():
                    search = gr.Textbox(
                        placeholder="Search voices…", show_label=False, scale=3, container=False
                    )
                    rescan = gr.Button("↻ Rescan voices", size="sm", scale=1, variant="secondary")
                category = gr.Radio(
                    CATEGORY_FILTERS, value=ALL, show_label=False, elem_classes="nvg-pills"
                )
            voice_grid = gr.Radio(
                voice_choices(ctx.bank), label="Voices", elem_id="voice-grid", show_label=False
            )
            no_voices = gr.HTML("" if ctx.bank.characters else NO_MATCH_HTML)
            with gr.Accordion("➕ New voice", open=not ctx.bank.characters):
                gr.Markdown(
                    "Upload or record **5–10 seconds** of one person speaking clearly, with no "
                    "music or background noise. Only use voices you have permission to clone "
                    "(for children: a parent's OK)."
                )
                with gr.Row():
                    new_name = gr.Textbox(label="Name", placeholder="e.g. Bubbles the Fox")
                    new_category = gr.Dropdown(
                        [(html.CATEGORY_LABELS[c], c) for c in CATEGORIES],
                        value="animation",
                        label="Category",
                    )
                new_language = gr.Radio(
                    LANGUAGE_CHOICES,
                    value="nl",
                    label="Language spoken in the clip",
                    elem_classes="nvg-pills",
                )
                new_audio = gr.Audio(
                    sources=["upload", "microphone"], type="filepath", label="Reference clip"
                )
                clip_info = gr.HTML("")
                new_desc = gr.Textbox(label="Description (optional)", placeholder="Bright, bouncy")
                create_btn = gr.Button("Create voice", variant="primary")

        # ---------------- right: studio panel ----------------
        with gr.Column(scale=2, min_width=380):
            panel = gr.HTML(html.character_panel(None, None, "en"), padding=True, container=True)
            voice_id = gr.Textbox(
                label="Voice ID: use this in the character column of your Excel sheet",
                placeholder="Pick a voice",
                interactive=False,
                max_lines=1,
                buttons=["copy"],
                elem_id="voice-id",
            )
            reference_audio = gr.Audio(
                label="Original clip", interactive=False, visible=False, buttons=[]
            )
            with gr.Accordion("⚙️ Manage voice", open=False):
                with gr.Row():
                    move_category = gr.Dropdown(
                        [(html.CATEGORY_LABELS[c], c) for c in CATEGORIES],
                        label="Category",
                        scale=2,
                    )
                    move_btn = gr.Button("Move", scale=1, min_width=90)
                with gr.Row():
                    delete_confirm = gr.Checkbox(label="Yes, delete this voice", scale=2)
                    delete_btn = gr.Button(
                        "🗑️ Delete voice", variant="stop", interactive=False, scale=1
                    )
                gr.Markdown(
                    "Deleted voices go to `voices/_deleted/`. To restore one, move its folder "
                    "back into a category folder and click *Rescan voices*.",
                    elem_classes="nvg-hint-left",
                )
            language = gr.Radio(
                LANGUAGE_CHOICES, value="en", label="Language", elem_classes="nvg-pills"
            )
            emotion = gr.Radio(
                EMOTION_CHOICES, value="neutral", label="Emotion", elem_classes="nvg-pills"
            )
            with gr.Accordion("🎚️ Fine-tune", open=False):
                exaggeration = gr.Slider(
                    *RANGES["exaggeration"][:2],
                    value=0.5,
                    step=0.05,
                    label="Expressiveness",
                    info="Higher = more emotional and animated",
                )
                cfg_weight = gr.Slider(
                    *RANGES["cfg_weight"][:2],
                    value=0.5,
                    step=0.05,
                    label="Guidance (cfg weight)",
                    info="Lower = slower, more relaxed delivery",
                )
                pace = gr.Slider(
                    *RANGES["pace"][:2],
                    value=1.0,
                    step=0.01,
                    label="Pace",
                    info="Speeds up or slows down without changing pitch",
                )
                max_rate = gr.Slider(
                    *RANGES["max_rate"][:2],
                    value=RANGES["max_rate"][2],
                    step=0.1,
                    label="Max speaking speed (syllables per second)",
                    info="Lines spoken faster than this are slowed down. 10 = no limit",
                )
                temperature = gr.Slider(
                    *RANGES["temperature"][:2],
                    value=0.8,
                    step=0.05,
                    label="Variation",
                    info="Higher = more variety between takes",
                )
                with gr.Row():
                    reset_btn = gr.Button("Reset to voice defaults", size="sm")
                    save_btn = gr.Button("Save as voice defaults", size="sm")
            text = gr.Textbox(
                label="Line",
                lines=4,
                max_lines=12,
                value=SAMPLE_LINES["en"],
                elem_id="studio-text",
                placeholder="Type what the character should say…",
            )
            counter = gr.HTML(
                f'<div class="nvg-hint">{len(SAMPLE_LINES["en"])} characters · '
                "Ctrl+Enter to generate</div>"
            )
            use_check = gr.Checkbox(
                value=ctx.verifier is not None,
                interactive=ctx.verifier is not None,
                label="Check pronunciation with Whisper and retry if words are wrong",
            )
            generate_btn = gr.Button(
                "✨ Generate voice", variant="primary", size="lg", elem_id="generate-btn"
            )
            preview = gr.Audio(label="Preview", interactive=False, autoplay=True)
            check_result = gr.HTML("")
            with gr.Group():
                with gr.Row():
                    fmt = gr.Radio(
                        [("WAV", "wav"), ("MP3", "mp3"), ("OGG", "ogg")],
                        value="wav",
                        label="Format",
                        elem_classes="nvg-pills",
                    )
                    channels = gr.Radio(
                        [("Mono", "mono"), ("Stereo", "stereo")],
                        value="mono",
                        label="Channels",
                        elem_classes="nvg-pills",
                    )
                folder = folder_picker(folder_saved)
                export_btn = gr.Button("⬇️ Export file", variant="secondary")
                export_file = gr.File(label="Download", visible=False)

    sliders = [exaggeration, cfg_weight, pace, temperature, max_rate]

    # ---------------- handlers ----------------
    def refresh_grid(cat: str, query: str, current: str | None):
        choices = voice_choices(ctx.bank, cat, query)
        ids = [v for _, v in choices]
        return (
            gr.update(choices=choices, value=current if current in ids else None),
            "" if choices else NO_MATCH_HTML,
        )

    def select(char_id: str | None, lang: str, emo: str):
        c = ctx.bank.characters.get(char_id or "")
        line = resolve_line_settings(c, lang, emo) if c else None
        ref = gr.update(value=str(c.reference_audio), visible=True) if c else gr.update(value=None)
        return [html.character_panel(c, line, lang), ref, *_slider_updates(ctx, char_id, emo, lang)]

    def update_panel(char_id: str | None, lang: str, emo: str):
        c = ctx.bank.characters.get(char_id or "")
        line = resolve_line_settings(c, lang, emo) if c else None
        return html.character_panel(c, line, lang)

    def remember(char_id: str | None, lang: str):
        return [char_id or "", lang]

    def restore(saved: list[str] | None):
        char_id, lang = (saved or ["", "en"]) + ["en"] * (2 - len(saved or []))
        if lang not in SUPPORTED_LANGUAGES:
            lang = "en"
        char_id = char_id if char_id in ctx.bank.characters else None
        return [gr.update(value=char_id), gr.update(value=lang)]

    def count(value: str):
        return f'<div class="nvg-hint">{len(value or "")} characters · Ctrl+Enter to generate</div>'

    def language_changed(lang: str, current_text: str):
        if (current_text or "").strip() in SAMPLE_LINES.values():
            return SAMPLE_LINES[lang]
        return gr.update()

    def generate(char_id, lang, emo, line_text, exag, cfg, pace_v, temp, rate, check_on):
        c = ctx.bank.characters.get(char_id or "")
        if c is None:
            raise gr.Error("Pick a voice first.")
        if not (line_text or "").strip():
            raise gr.Error("Type a line for the character to say.")
        overrides = {
            "exaggeration": exag,
            "cfg_weight": cfg,
            "pace": pace_v,
            "temperature": temp,
            "max_rate": rate,
        }
        line = resolve_line_settings(c, lang, emo, overrides)
        started = time.perf_counter()
        try:
            verifier = ctx.verifier if check_on else None
            verified = synthesize_verified(
                ctx.engine, verifier, c, lang, line_text, line, ctx.settings.text,
                ctx.settings.verify,
            )  # fmt: skip
            result = verified.result
        except SynthesisError as exc:
            raise gr.Error(f"Could not generate: {exc}") from exc
        finally:
            ctx.engine.clear_cache()
        pace_out = line_pace(
            result.audio, result.sample_rate, line_text, lang, line.pace, line.max_rate
        )
        state = {
            "audio": result.audio,
            "sr": result.sample_rate,
            "pace": pace_out,
            "name": f"{c.id}_{lang}",
        }
        seconds = time.perf_counter() - started
        audio_out: Any = (result.sample_rate, result.audio)
        if ctx.ffmpeg:  # preview exactly what an export sounds like (loudness + pace)
            preview_dir = ctx.settings.output_dir / "studio" / "_preview"
            try:
                path = export_audio(
                    result.audio,
                    result.sample_rate,
                    preview_dir / uuid.uuid4().hex[:12],
                    ExportOptions("wav", "mono", pace_out),
                    ctx.settings.audio,
                    ffmpeg=ctx.ffmpeg,
                )
                audio_out = str(path)
            except FFmpegError:
                pass
        duration = result.audio.size / result.sample_rate
        tries = f" ({verified.attempts} tries)" if verified.attempts > 1 else ""
        slowed = f" · slowed to {pace_out / line.pace:.0%} speed" if pace_out < line.pace else ""
        gr.Info(f"Generated {duration:.1f}s of audio in {seconds:.1f}s{tries}{slowed}")
        heard = verified.verification.heard if verified.verification else ""
        return (
            audio_out,
            state,
            gr.update(value=None),
            html.verification(verified.check, heard, line_text),
        )

    def export(state: dict | None, fmt_v: str, ch: str, folder_text: str):
        if not state:
            raise gr.Error("Generate a line first.")
        if not ctx.ffmpeg:
            raise gr.Error("FFmpeg is needed to export. Install it and restart the app.")
        try:
            target = resolve_export_folder(folder_text)
        except ExportFolderError as exc:
            raise gr.Error(str(exc)) from exc
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dst = ctx.settings.output_dir / "studio" / safe_filename(f"{state['name']}_{stamp}")
        try:
            path = export_audio(
                np.asarray(state["audio"], np.float32),
                state["sr"],
                dst,
                ExportOptions(fmt_v, ch, state["pace"]),
                ctx.settings.audio,
                ffmpeg=ctx.ffmpeg,
            )
        except FFmpegError as exc:
            raise gr.Error(str(exc)) from exc
        if target is not None:
            try:
                saved = copy_into(path, target)
            except OSError as exc:
                raise gr.Error(f"Can't save in '{target}': {exc.strerror or exc}.") from exc
            gr.Info(f"Saved to {saved}")
        return gr.update(value=str(path), visible=True)

    def save_defaults(char_id, exag, cfg, pace_v, temp, rate):
        c = ctx.bank.characters.get(char_id or "")
        if c is None:
            raise gr.Error("Pick a voice first.")
        save_profile_settings(
            c, exaggeration=exag, cfg_weight=cfg, pace=pace_v, temperature=temp, max_rate=rate
        )
        ctx.reload()
        gr.Info(f"Saved as defaults for {c.display_name}")

    def do_rescan(cat: str, query: str, current: str | None):
        ctx.reload()
        grid, empty = refresh_grid(cat, query, current)
        gr.Info(f"Found {len(ctx.bank.characters)} voice(s)")
        return [grid, empty, *shell_values()]

    def shell_values() -> list:
        return [html.header(ctx), html.banners(ctx)]

    def create(name, cat_v, lang, audio_path, desc, filt, query):
        if not audio_path:
            raise gr.Error("Upload or record a reference clip first.")
        try:
            c = create_character(
                ctx.settings.voices_dir,
                name or "",
                cat_v,
                lang,
                Path(audio_path),
                ffmpeg=ctx.ffmpeg,
                description=desc or "",
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        ctx.reload()
        for w in c.warnings:
            gr.Warning(w)
        gr.Info(f"Voice '{c.display_name}' created")
        grid = gr.update(choices=voice_choices(ctx.bank, ALL, ""), value=c.id)
        return [
            grid,
            gr.update(value=ALL),
            gr.update(value=""),
            "",
            gr.update(value=""),
            gr.update(value=None),
            gr.update(value=""),
            *shell_values(),
        ]

    def move(char_id, new_cat, filt, query, lang, emo):
        c = ctx.bank.characters.get(char_id or "")
        if c is None:
            raise gr.Error("Pick a voice first.")
        if not new_cat:
            raise gr.Error("Choose a category.")
        try:
            moved = move_character(ctx.settings.voices_dir, c, new_cat)
        except (ValueError, OSError) as exc:
            raise gr.Error(f"Could not move the voice: {exc}") from exc
        ctx.reload()
        gr.Info(f"{moved.display_name} moved to {html.CATEGORY_LABELS[new_cat]}")
        choices = voice_choices(ctx.bank, filt, query)
        ids = [v for _, v in choices]
        grid = gr.update(choices=choices, value=moved.id if moved.id in ids else None)
        line = resolve_line_settings(moved, lang, emo)
        panel_html = html.character_panel(moved, line, lang)
        ref = gr.update(value=str(moved.reference_audio))
        return [grid, "" if choices else NO_MATCH_HTML, panel_html, ref, *shell_values()]

    def delete(char_id, confirmed, filt, query):
        c = ctx.bank.characters.get(char_id or "")
        if c is None:
            raise gr.Error("Pick a voice first.")
        if not confirmed:
            raise gr.Error("Tick 'Yes, delete this voice' first.")
        try:
            delete_character(ctx.settings.voices_dir, c)
        except OSError as exc:
            raise gr.Error(f"Could not delete the voice: {exc}") from exc
        ctx.reload()
        gr.Info(f"{c.display_name} deleted (kept in voices/_deleted)")
        choices = voice_choices(ctx.bank, filt, query)
        return [
            gr.update(choices=choices, value=None),
            "" if choices else NO_MATCH_HTML,
            html.character_panel(None, None, "en"),
            gr.update(value=None),
            gr.update(value=False),
            *shell_values(),
        ]

    # ---------------- wiring ----------------
    category.change(refresh_grid, [category, search, voice_grid], [voice_grid, no_voices])
    search.change(refresh_grid, [category, search, voice_grid], [voice_grid, no_voices])
    rescan.click(do_rescan, [category, search, voice_grid], [voice_grid, no_voices, *refresh_shell])
    voice_grid.change(
        lambda cid: cid if cid in ctx.bank.characters else "",
        voice_grid,
        voice_id,
        show_progress="hidden",
        concurrency_limit=None,
    )
    voice_grid.change(
        select, [voice_grid, language, emotion], [panel, reference_audio, *sliders]
    ).then(remember, [voice_grid, language], last_choice).then(
        lambda cid: [
            gr.update(value=ctx.bank.characters[cid].category if cid in ctx.bank.characters
                      else None),
            gr.update(value=False),
        ],
        voice_grid,
        [move_category, delete_confirm],
    )  # fmt: skip
    delete_confirm.change(lambda ok: gr.update(interactive=bool(ok)), delete_confirm, delete_btn)
    move_btn.click(
        move,
        [voice_grid, move_category, category, search, language, emotion],
        [voice_grid, no_voices, panel, reference_audio, *refresh_shell],
    )
    delete_btn.click(
        delete,
        [voice_grid, delete_confirm, category, search],
        [voice_grid, no_voices, panel, reference_audio, delete_confirm, *refresh_shell],
    )
    emotion.change(
        lambda cid, emo, lang: _slider_updates(ctx, cid, emo, lang),
        [voice_grid, emotion, language],
        sliders,
    ).then(update_panel, [voice_grid, language, emotion], panel)
    language.change(update_panel, [voice_grid, language, emotion], panel).then(
        remember, [voice_grid, language], last_choice
    ).then(language_changed, [language, text], text)
    reset_btn.click(
        lambda cid, emo, lang: _slider_updates(ctx, cid, emo, lang),
        [voice_grid, emotion, language],
        sliders,
    )
    save_btn.click(save_defaults, [voice_grid, *sliders], None)
    text.change(count, text, counter)
    generate_btn.click(
        generate,
        [voice_grid, language, emotion, text, *sliders, use_check],
        [preview, take, export_file, check_result],
        concurrency_limit=1,
        concurrency_id="engine",
    )
    export_btn.click(export, [take, fmt, channels, folder.textbox], export_file)

    def clip_hint(path: str | None) -> str:
        if not path:
            return ""
        return html.clip_length(clip_seconds(Path(path), ctx.ffmpeg), shortened_from(Path(path)))

    def fit_clip(path: str | None):
        """Long clips scroll in the player (Gradio draws 20 px per second): keep the start."""
        if not path:
            return gr.update()
        seconds = clip_seconds(Path(path), ctx.ffmpeg)
        if seconds is None or seconds <= CLIP_KEEP_SECONDS:
            return gr.update()
        try:
            out = ctx.settings.output_dir / "studio" / "_clips"
            return str(shorten_clip(Path(path), out, ctx.ffmpeg))
        except Exception:  # noqa: BLE001 - keep the original; the hint still shows its length
            return gr.update()

    new_audio.change(
        clip_hint, new_audio, clip_info, show_progress="hidden", concurrency_limit=None
    )
    for event in (new_audio.upload, new_audio.stop_recording):
        event(fit_clip, new_audio, new_audio, show_progress="hidden", concurrency_limit=None)
    create_btn.click(
        create,
        [new_name, new_category, new_language, new_audio, new_desc, category, search],
        [voice_grid, category, search, no_voices, new_name, new_audio, new_desc, *refresh_shell],
    )

    return StudioOutputs(
        last_choice=last_choice,
        restore=restore,
        restore_outputs=[voice_grid, language],
        folder=folder,
    )
