"""Tab 2: Excel Batch Processor. Drop a sheet, check it, run it, download the results."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import pandas as pd

from nvg import mic
from nvg.audio_export import FFmpegError
from nvg.batch import (
    BatchPlan,
    Take,
    accept_take,
    approve_line,
    build_zip,
    copy_results,
    earlier_lines,
    flagged_rows,
    make_take,
    plan_batch,
    reusable_count,
    run_batch,
)
from nvg.export_folder import (
    ExportFolderError,
    pick_sheet,
    resolve_export_folder,
    show_in_folder,
)
from nvg.sheet_io import SUPPORTED_EXTENSIONS, SheetError, snapshot_sheet
from nvg.sounds import SoundLibrary
from nvg.synthesis import SynthesisError
from nvg.ui import html
from nvg.ui.context import AppContext
from nvg.ui.folder import FolderPicker, folder_picker
from nvg.ui.theme import status_cell_style

TABLE_COLUMNS = [
    "row",
    "id",
    "character",
    "language",
    "text",
    "format",
    "channels",
    "emotion",
    "status",
    "check",
]
_STOP_EVENTS: dict[str, threading.Event] = {}
# Default "Variation" (temperature) for text takes: steadier than the usual 0.8.
TAKE_VARIATION = 0.5


def plan_table(plan: BatchPlan, live: dict[int, str] | None = None):
    """Rows for the live table, with colored status cells."""
    live = live or {}
    records = []
    for r in plan.rows:
        status = live.get(r.index) or str(plan.frame.at[r.index, "status"])
        if not status:
            status = (
                f"error: {r.error}" if r.error else (f"skipped: {r.skip}" if r.skip else "waiting")
            )
        text = r.text if len(r.text) <= 80 else r.text[:77] + "…"
        sound = str(plan.frame.at[r.index, "sound"]).strip() if "sound" in plan.frame else ""
        if sound:
            if r.sound_after and text:
                text = f"{text} + 🔊 {sound}"
            else:
                text = f"🔊 {sound}" + (f" + {text}" if text else "")
        sound_only = bool(sound) and not r.text
        records.append(
            [
                r.row,
                r.id,
                r.character.display_name
                if r.character
                else str(plan.frame.at[r.index, "character"]),
                r.language or ("–" if sound_only else "?"),
                text,
                r.fmt,
                r.channels,
                r.emotion or "neutral",
                status,
                _check_text(plan, r.index),
            ]
        )
    frame = pd.DataFrame(records, columns=TABLE_COLUMNS)
    return frame.style.map(status_cell_style, subset=["status", "check"])


def _check_text(plan: BatchPlan, index: int) -> str:
    check = str(plan.frame.at[index, "check"]) if "check" in plan.frame.columns else ""
    heard = str(plan.frame.at[index, "heard"]) if "heard" in plan.frame.columns else ""
    if check.startswith("listen") and heard:
        return f"{check} · heard “{heard}”"
    return check


def build_batch_tab(ctx: AppContext, folder_saved: gr.BrowserState) -> FolderPicker:
    source = gr.State(None)  # path of the uploaded sheet

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            upload = gr.File(
                label="Drop your spreadsheet here",
                file_types=list(SUPPORTED_EXTENSIONS),
                type="filepath",
                elem_classes="nvg-dropzone",
            )
            with gr.Row(equal_height=True, elem_classes="nvg-folder-row"):
                sheet_path = gr.Textbox(
                    label="📄 Or open it from this PC",
                    placeholder=r"e.g. H:\LOLO&NONA\Stem-NONA-FR.xlsx",
                    scale=5,
                    min_width=220,
                    max_lines=1,
                )
                open_btn = gr.Button("Open…", scale=1, min_width=90, variant="secondary")
            reload_btn = gr.Button("🔄 Reload after editing in Excel", size="sm")
            gr.Markdown(
                "Edited the sheet in Excel? **Save** it there, then click **🔄 Reload**. "
                "(A dropped file is a copy, so open it with **Open…** to reload it.) "
                "Finished lines are kept.",
                elem_classes="nvg-hint-left",
            )
            gr.Markdown(
                "Columns: **id, character, language, text**, and optionally **format** "
                "(wav/mp3/ogg), **channels** (mono/stereo), **emotion** and **sound**. Works with "
                "`.xlsx` `.xlsm` `.xls` `.csv` `.ods`. Running the same file again picks up "
                "where it stopped."
            )
            with gr.Accordion("🐮 Animal sounds & effects", open=False):
                gr.Markdown(
                    "Put your own sound files (wav, mp3, ogg…) in the **sounds** folder and "
                    "name one in a **sound** column: `koe` or `dieren/koe`. A row with only a "
                    "sound becomes `<id>_<sound>.<format>`; a row with a sound **and** text "
                    "plays the sound, a short pause, then the voiceline. Put `after` in a "
                    "**sound_position** column for the line first: *Wie zegt …* 🐮."
                )
                sound_html = gr.HTML(_sound_list(ctx))
                with gr.Row():
                    open_sounds = gr.Button("📂 Open sounds folder", size="sm")
                    refresh_sounds = gr.Button("🔄 Refresh", size="sm")
            with gr.Row():
                out_fmt = gr.Radio(
                    [("From sheet", SHEET), ("WAV", "wav"), ("MP3", "mp3"), ("OGG", "ogg")],
                    value=SHEET,
                    label="Format",
                    elem_classes="nvg-pills",
                )
                out_ch = gr.Radio(
                    [("From sheet", SHEET), ("Mono", "mono"), ("Stereo", "stereo")],
                    value=SHEET,
                    label="Channels",
                    elem_classes="nvg-pills",
                )
            with gr.Row():
                start_btn = gr.Button("▶ Start", variant="primary", size="lg", interactive=False)
                stop_btn = gr.Button("■ Stop", variant="stop", size="lg", interactive=False)
            use_check = gr.Checkbox(
                value=ctx.verifier is not None,
                interactive=ctx.verifier is not None,
                label="Check every line with Whisper and retry wrong ones",
            )
            folder = folder_picker(folder_saved)
            fix_btn = gr.Button(
                "🔍 Check & fix finished lines",
                interactive=False,
                variant="secondary",
            )
            # Always shown; enabled once there are results (visibility toggles proved
            # unreliable in Gradio 6 after a streaming event).
            zip_btn = gr.DownloadButton(
                "⬇️ Download all audio (.zip)", variant="primary", interactive=False
            )
            sheet_btn = gr.DownloadButton("⬇️ Download updated sheet", interactive=False)
            copy_btn = gr.Button("📁 Copy finished files to the export folder", size="sm")
            job_info = gr.Markdown(visible=False)
        with gr.Column(scale=3):
            summary = gr.HTML(
                '<div class="nvg-empty">Your rows will appear here after you drop a file.</div>'
            )
            progress = gr.HTML("")
            problems = gr.HTML()
            table = gr.Dataframe(
                headers=TABLE_COLUMNS,
                elem_id="batch-table",
                interactive=False,
                wrap=True,
                visible=False,
                max_height=520,
                column_widths=["4%", "15%", "9%", "5%", "24%", "5%", "6%", "7%", "10%", "15%"],
            )
            with gr.Group(elem_id="batch-selected"):
                with gr.Row(equal_height=True):
                    sel_id = gr.Textbox(
                        label="ID: click a line in the table",
                        interactive=False,
                        max_lines=1,
                        buttons=["copy"],
                        scale=2,
                    )
                    sel_file = gr.Textbox(
                        label="File name",
                        interactive=False,
                        max_lines=1,
                        buttons=["copy"],
                        scale=3,
                    )
                    show_btn = gr.Button(
                        "📂 Show in folder", interactive=False, scale=1, min_width=150
                    )
                sel_audio = gr.Audio(label="Listen", interactive=False, buttons=[])
                sel_path = gr.State("")
                sel_row = gr.State(None)  # sheet row number of the selected line
            with gr.Row():
                flag_btn = gr.Button("⚑ Fix all flagged lines, one by one", variant="primary")
                keep_btn = gr.Button("✓ Sounds OK, keep this line")
                skip_btn = gr.Button("⏭ Skip to next flagged line", interactive=False)
            queue = gr.State(None)  # {"rows": [row numbers], "pos": index}
            with gr.Accordion("🛠 Fix pronunciation of the selected line", open=False) as fix_panel:
                queue_info = gr.HTML("")
                gr.Markdown(
                    "Wrong word? **Say the line yourself**: the app keeps your pronunciation "
                    "and timing and turns it into the character's voice. Use the browser "
                    "recorder, or pick a microphone of this PC below (no browser permission "
                    "needed). Or write it **the way it should sound**, e.g. *paas-ei-jeren*."
                )
                fix_mic = gr.Audio(
                    label="Say it yourself (record or upload)",
                    sources=["microphone", "upload"],
                    type="filepath",
                )
                allow_mic = gr.Button(
                    "🎤 Browser says “No microphone found”? Allow microphone access (reloads)",
                    size="sm",
                )
                devices = mic.list_inputs()
                with gr.Row(equal_height=True):
                    pc_mic = gr.Dropdown(
                        choices=[(d.label, d.index) for d in devices],
                        value=devices[0].index if devices else None,
                        label="Or record with a microphone on this PC"
                        if devices
                        else "No microphone found on this PC",
                        interactive=bool(devices),
                        scale=4,
                    )
                    pc_refresh = gr.Button("🔄 Find mics", scale=1, min_width=110)
                    pc_rec = gr.Button("⏺ Record", interactive=bool(devices), scale=1)
                    pc_stop = gr.Button(
                        "⏹ Stop + make take", interactive=False, variant="stop", scale=1
                    )
                pc_status = gr.HTML("")
                fix_spoken = gr.Textbox(
                    label="Or write how it must sound (Spoken as)",
                    placeholder="Select a line first, then change the words that sound wrong",
                    lines=1,
                )
                take_var = gr.Slider(
                    0.1,
                    1.0,
                    value=TAKE_VARIATION,
                    step=0.05,
                    label="Variation for text takes (lower = steadier voice, closer to the "
                    "reference; the batch uses the voice's own setting)",
                )
                with gr.Row():
                    take_mic_btn = gr.Button("🎙 New take from my recording", interactive=False)
                    take_text_btn = gr.Button("🔤 New take from text", interactive=False)
                take_audio = gr.Audio(label="New take", interactive=False, buttons=[])
                take_info = gr.HTML("")
                with gr.Row():
                    accept_btn = gr.Button("✓ Use this take", variant="primary", interactive=False)
                    retry_btn = gr.Button("↻ Try again", interactive=False)
                take_state = gr.State(None)  # {"take": Take, "mode": "text"|"mic"}

    def load(path: str | None, fmt: str, ch: str):
        return load_sheet(ctx, path, fmt, ch)

    def start(path: str | None, check_on: bool, folder_text: str, fmt: str, ch: str):
        yield from run_sheet(ctx, path, check_on=check_on, folder_text=folder_text, fmt=fmt, ch=ch)

    def fix(path: str | None, folder_text: str, fmt: str, ch: str):
        yield from run_sheet(
            ctx, path, check_on=True, recheck=True, folder_text=folder_text, fmt=fmt, ch=ch
        )

    load_outputs = [
        source,
        summary,
        problems,
        table,
        start_btn,
        zip_btn,
        sheet_btn,
        job_info,
        progress,
        fix_btn,
    ]
    choice = [out_fmt, out_ch]
    upload.change(load, [upload, *choice], load_outputs)

    def load_from_pc(text: str | None, fmt: str, ch: str):
        return load_sheet_from_pc(ctx, text, fmt, ch)

    def open_sheet(text: str | None) -> str:
        try:
            chosen = pick_sheet(text)
        except ExportFolderError as exc:
            gr.Warning(str(exc))
            return text or ""
        return chosen if chosen is not None else (text or "")

    # Dialogs and reloads aren't queued behind a running batch.
    open_btn.click(open_sheet, sheet_path, sheet_path, show_progress="hidden",
                   concurrency_limit=None).then(
        load_from_pc, [sheet_path, *choice], load_outputs, concurrency_limit=None
    )  # fmt: skip
    reload_btn.click(load_from_pc, [sheet_path, *choice], load_outputs, concurrency_limit=None)
    sheet_path.submit(load_from_pc, [sheet_path, *choice], load_outputs, concurrency_limit=None)
    # A different format means different files: re-plan so the table shows what's done.
    for radio in choice:
        radio.change(load, [source, *choice], load_outputs, show_progress="hidden")
    run_outputs = [start_btn, stop_btn, progress, table, zip_btn, sheet_btn, upload, summary]
    after = (lambda path, fmt, ch: show_downloads(ctx, path, fmt, ch), [source, *choice])
    start_btn.click(
        start,
        [source, use_check, folder.textbox, *choice],
        run_outputs,
        concurrency_limit=1,
        concurrency_id="engine",
    ).then(*after, [zip_btn, sheet_btn])
    fix_btn.click(
        fix,
        [source, folder.textbox, *choice],
        run_outputs,
        concurrency_limit=1,
        concurrency_id="engine",
    ).then(*after, [zip_btn, sheet_btn])
    stop_btn.click(stop_run, None, None, queue=False)

    def on_select(path, text, fmt, ch, evt: gr.SelectData):  # Gradio fills evt by type
        return select_row(ctx, path, text, fmt, ch, evt)

    open_sounds.click(lambda: _open_sounds(ctx), None, sound_html, show_progress="hidden",
                      concurrency_limit=None)  # fmt: skip
    refresh_sounds.click(lambda: _sound_list(ctx), None, sound_html, show_progress="hidden",
                         concurrency_limit=None)  # fmt: skip

    table.select(
        on_select,
        [source, folder.textbox, *choice],
        [sel_id, sel_file, sel_audio, show_btn, sel_path, sel_row, fix_spoken],
        show_progress="hidden",
        concurrency_limit=None,
    ).then(
        lambda row: clear_take(ctx, row),
        sel_row,
        [take_audio, take_info, accept_btn, retry_btn, take_state, take_text_btn, take_mic_btn],
        show_progress="hidden",
        concurrency_limit=None,
    )

    take_outputs = [take_audio, take_info, accept_btn, retry_btn, take_state]

    def take_from_text(path, fmt, ch, row, spoken, variation):
        return new_take(ctx, path, fmt, ch, row, spoken=spoken, temperature=variation)

    def take_from_mic(path, fmt, ch, row, recording):
        return new_take(ctx, path, fmt, ch, row, recording=recording, mode="mic")

    def again(path, fmt, ch, row, spoken, recording, state, variation):
        mode = (state or {}).get("mode", "text")
        if mode == "mic":
            return new_take(ctx, path, fmt, ch, row, recording=recording, mode="mic")
        return new_take(ctx, path, fmt, ch, row, spoken=spoken, temperature=variation)

    engine_job = {"concurrency_limit": 1, "concurrency_id": "engine"}
    take_text_btn.click(
        take_from_text, [source, *choice, sel_row, fix_spoken, take_var], take_outputs, **engine_job
    )
    take_mic_btn.click(
        take_from_mic, [source, *choice, sel_row, fix_mic], take_outputs, **engine_job
    )
    retry_btn.click(
        again, [source, *choice, sel_row, fix_spoken, fix_mic, take_state, take_var], take_outputs,
        **engine_job,
    )  # fmt: skip
    # The browser recorder only lists microphones after the site may use them.
    allow_mic.click(None, None, None, js=ALLOW_MIC_JS)

    # Record straight from a PC input (no browser permission needed).
    pc_rec.click(
        lambda device: start_pc_recording(device),
        pc_mic,
        [pc_rec, pc_stop, pc_status],
        concurrency_limit=None,
    )
    pc_ok = gr.State(False)

    def take_if_recorded(ok, path, fmt, ch, row, recording):
        if not ok:
            return [gr.update()] * len(take_outputs)
        return take_from_mic(path, fmt, ch, row, recording)

    pc_stop.click(
        lambda: stop_pc_recording(ctx),
        None,
        [fix_mic, pc_rec, pc_stop, pc_status, pc_ok],
        concurrency_limit=None,
    ).then(take_if_recorded, [pc_ok, source, *choice, sel_row, fix_mic], take_outputs, **engine_job)
    pc_refresh.click(find_pc_mics, None, [pc_mic, pc_rec], concurrency_limit=None)

    # A recording that just stopped goes straight into a new take (voice conversion).
    fix_mic.stop_recording(
        take_from_mic, [source, *choice, sel_row, fix_mic], take_outputs, **engine_job
    )

    # ⚑ Step through every flagged line: each one is selected in turn in this panel.
    details = [sel_id, sel_file, sel_audio, show_btn, sel_path, sel_row, fix_spoken]
    take_reset = [
        take_audio, take_info, accept_btn, retry_btn, take_state, take_text_btn, take_mic_btn
    ]  # fmt: skip
    queue_outputs = [*details, *take_reset, fix_mic, queue_info, skip_btn, fix_panel]

    def show_queue(path, text, fmt, ch, q):
        if not q:
            return [gr.update()] * len(queue_outputs)
        plan = _plan(ctx, path, fmt, ch)
        row_number = queue_row(q)
        header = queue_line(plan, q)
        if row_number is None:  # finished
            return [
                *_EMPTY_DETAILS, *clear_take(ctx, None), None, header,
                gr.update(interactive=False), gr.update(open=True),
            ]  # fmt: skip
        return [
            *row_details(ctx, path, text, fmt, ch, row_number),
            *clear_take(ctx, row_number),
            None,
            header,
            gr.update(interactive=True),
            gr.update(open=True),
        ]

    show = (show_queue, [source, folder.textbox, *choice, queue], queue_outputs)
    flag_btn.click(
        lambda path, fmt, ch: load_flagged(ctx, path, fmt, ch),
        [source, *choice],
        queue,
        concurrency_limit=None,
    ).then(*show, concurrency_limit=None)
    skip_btn.click(advance, queue, queue, concurrency_limit=None).then(
        *show, concurrency_limit=None
    )

    def next_after_accept(q, row):
        # Only move on when the accepted line is the one the queue was on.
        return advance(q) if q and str(queue_row(q)) == str(row) else gr.update()

    keep_btn.click(
        lambda path, fmt, ch, row: keep_line(ctx, path, fmt, ch, row),
        [source, *choice, sel_row],
        [table, take_info],
        concurrency_limit=None,
    ).then(next_after_accept, [queue, sel_row], queue, concurrency_limit=None).then(
        *show, concurrency_limit=None
    )

    accept_btn.click(
        lambda path, fmt, ch, row, state, text: use_take(ctx, path, fmt, ch, row, state, text),
        [source, *choice, sel_row, take_state, folder.textbox],
        [table, sel_audio, sel_file, sel_path, *take_outputs],
        concurrency_limit=None,
    ).then(next_after_accept, [queue, sel_row], queue, concurrency_limit=None).then(
        *show, concurrency_limit=None
    )
    show_btn.click(open_in_folder, sel_path, None, concurrency_limit=None)
    copy_btn.click(
        lambda path, text, fmt, ch: copy_to_folder(ctx, path, text, fmt, ch),
        [source, folder.textbox, *choice],
        None,
        concurrency_limit=None,
    )
    return folder


EMPTY_SUMMARY = '<div class="nvg-empty">Your rows will appear here after you drop a file.</div>'


_NO_DOWNLOADS = (gr.update(value=None, interactive=False), gr.update(value=None, interactive=False))


def _downloads(plan: BatchPlan) -> tuple[dict, dict]:
    """(zip button, sheet button) updates with fresh files."""
    zip_path = build_zip(plan)
    return (
        gr.update(value=str(zip_path), interactive=True),
        gr.update(value=str(plan.progress_path), interactive=True),
    )


SHEET = "sheet"  # format/channels radios: use the sheet's own columns


SOUNDS_README = """Put your own sound files here (wav, mp3, ogg, flac, m4a...).
Sub folders are fine. In the spreadsheet, add a column "sound" and type the
file name without extension, e.g. koe or dieren/koe.
- Only a sound (no text): the output file is <id>_<sound>.<format>.
- A sound and text: the sound plays first, then a short pause, then the voiceline.
Files are brought to the same loudness, format and channels as the voicelines.
"""


def _sound_list(ctx: AppContext) -> str:
    library = SoundLibrary(ctx.settings.sounds_dir)
    return html.sound_list([s.name for s in library.sounds], str(ctx.settings.sounds_dir))


def _open_sounds(ctx: AppContext) -> str:
    """Create the sounds folder (with a short how-to) and open it in Explorer."""
    folder = ctx.settings.sounds_dir
    readme = folder / "README.txt"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not readme.exists():
            readme.write_text(SOUNDS_README, encoding="utf-8")
        show_in_folder(readme)
    except (OSError, ExportFolderError) as exc:
        gr.Warning(str(exc))
    return _sound_list(ctx)


def _plan(ctx: AppContext, path: str, fmt: str = SHEET, ch: str = SHEET) -> BatchPlan:
    return plan_batch(
        Path(path),
        ctx.bank,
        ctx.settings,
        ctx.engine.supported_languages,
        fmt=None if fmt in (None, SHEET) else fmt,
        channels=None if ch in (None, SHEET) else ch,
    )


def load_sheet_from_pc(
    ctx: AppContext, text: str | None, fmt: str = SHEET, ch: str = SHEET
) -> list:
    """Open (or reload) a sheet by its path on this PC: a fresh copy each time, so edits
    made in Excel show up. Same outputs as load_sheet()."""
    if not text or not text.strip():
        gr.Warning("Choose a spreadsheet with Open… or paste its path first.")
        return [gr.update() for _ in range(10)]
    try:
        snapshot = snapshot_sheet(Path(text), ctx.settings.output_dir)
    except SheetError as exc:
        gr.Warning(str(exc))
        return [gr.update() for _ in range(10)]
    return load_sheet(ctx, str(snapshot), fmt, ch)


def load_sheet(ctx: AppContext, path: str | None, fmt: str = SHEET, ch: str = SHEET) -> list:
    """Upload handler: validate the sheet and show the summary, problems and table.

    Outputs: source, summary, problems, table, start, zip, sheet, job info, progress, fix.
    """
    hidden = gr.update(visible=False)
    if not path:
        return [None, EMPTY_SUMMARY, "", hidden, gr.update(interactive=False), *_NO_DOWNLOADS,
                hidden, "", gr.update(interactive=False)]  # fmt: skip
    ctx.reload()
    try:
        plan = _plan(ctx, path, fmt, ch)
    except SheetError as exc:
        raise gr.Error(str(exc)) from exc
    s = plan.summary()
    can_start = bool(ctx.ffmpeg) and s["to_generate"] > 0
    if not ctx.ffmpeg:
        gr.Warning("FFmpeg is missing, so the batch can't run yet.")
    elif s["already_done"] and not s["to_generate"]:
        gr.Info("Every row is already done. Download the results below.")
    elif s["to_generate"]:
        earlier = earlier_lines(ctx.settings.output_dir, exclude=plan.job_dir)
        reuse = reusable_count(plan, earlier)
        if reuse:
            gr.Info(
                f"{reuse} of {s['to_generate']} lines to do already exist from an earlier run "
                "and will be reused. Only the other "
                f"{s['to_generate'] - reuse} are generated."
            )
    download_updates = _downloads(plan) if s["already_done"] else _NO_DOWNLOADS
    return [
        path,
        html.stats(s),
        html.problems(plan.problems()),
        gr.update(value=plan_table(plan), visible=True),
        gr.update(interactive=can_start),
        *download_updates,
        gr.update(value=f"Saved in `{plan.job_dir}`", visible=True),
        "",
        gr.update(interactive=bool(ctx.ffmpeg and ctx.verifier and s["already_done"])),
    ]


def _export_folder(text: str | None) -> Path | None:
    try:
        return resolve_export_folder(text)
    except ExportFolderError as exc:
        raise gr.Error(str(exc)) from exc


def _copy_message(plan: BatchPlan, folder: Path) -> str:
    _, failed = copy_results(plan, folder)
    if failed:
        gr.Warning(f"Could not copy {len(failed)} file(s) to {folder}: {', '.join(failed[:3])}")
    return f"files saved in {folder}"


def copy_to_folder(
    ctx: AppContext,
    path: str | None,
    folder_text: str | None,
    fmt: str = SHEET,
    ch: str = SHEET,
) -> None:
    """Copy button: put the finished audio and updated sheet in the export folder."""
    if not path:
        raise gr.Error("Drop a spreadsheet first.")
    folder = _export_folder(folder_text)
    if folder is None:
        raise gr.Error("Choose an export folder first (type a path or click Browse…).")
    plan = _plan(ctx, path, fmt, ch)
    if not plan.summary()["already_done"]:
        raise gr.Error("No finished lines yet. Click Start first.")
    gr.Info(_copy_message(plan, folder).capitalize())


def run_sheet(
    ctx: AppContext,
    path: str | None,
    check_on: bool = True,
    recheck: bool = False,
    folder_text: str | None = None,
    fmt: str = SHEET,
    ch: str = SHEET,
) -> Iterator[list]:
    """Start handler: run the batch, yielding full UI state after every row.

    Outputs: start, stop, progress, table, zip, sheet, upload, summary. The download
    buttons are filled by show_downloads(), chained after this generator finishes.
    """
    if not path:
        raise gr.Error("Drop a spreadsheet first.")
    folder = _export_folder(folder_text)
    ctx.reload()
    plan = _plan(ctx, path, fmt, ch)
    stop = _STOP_EVENTS[str(plan.job_dir)] = threading.Event()
    total = len(plan.rows)
    live: dict[int, str] = {}
    running = [gr.update(interactive=False), gr.update(interactive=True)]
    yield [*running, html.progress(0, total, "Starting…", "Preparing the first row"),
           gr.update(value=plan_table(plan)), *_NO_DOWNLOADS, gr.update(interactive=False),
           html.stats(plan.summary())]  # fmt: skip
    started = time.perf_counter()
    generated, finished = 0, 0
    try:
        verifier = ctx.verifier if check_on else None
        events = run_batch(
            plan,
            ctx.engine,
            ctx.settings,
            stop=stop,
            verifier=verifier,
            recheck=recheck,
            export_folder=folder,
        )
        for event in events:
            finished = event.position
            live[event.row.index] = event.status
            if event.status not in ("already done", "checked ok", "reused"):
                generated += 1
            remaining = total - event.position
            elapsed = time.perf_counter() - started
            sub = f"Last: {event.row.id} → {event.status}"
            if remaining and generated:
                sub += f" · about {html.format_eta(elapsed / generated * remaining)} left"
            label = f"Row {event.position} of {total}"
            yield [*running, html.progress(event.position, total, label, sub),
                   gr.update(value=plan_table(plan, live)), gr.update(), gr.update(),
                   gr.update(interactive=False), html.stats(plan.summary())]  # fmt: skip
    except FFmpegError as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        _STOP_EVENTS.pop(str(plan.job_dir), None)
    stopped = stop.is_set() and finished < total
    s = plan.summary()
    label = "Stopped" if stopped else "Finished"
    sub = f"{s['already_done']} of {total} rows done"
    if s["errors"]:
        sub += f" · {s['errors']} with errors (see the table)"
    listen = sum(1 for r in plan.rows if _check_text(plan, r.index).startswith("listen"))
    if listen:
        sub += f" · {listen} to listen to (Whisper heard other words)"
    if folder is not None and s["already_done"]:
        sub += f" · {_copy_message(plan, folder)}"
    (gr.Warning if stopped else gr.Info)(f"{label}: {sub}")
    yield [gr.update(interactive=s["to_generate"] > 0), gr.update(interactive=False),
           html.progress(finished if stopped else total, total, label, sub),
           gr.update(value=plan_table(plan, live)), gr.update(), gr.update(),
           gr.update(interactive=True), html.stats(s)]  # fmt: skip


def show_downloads(
    ctx: AppContext, path: str | None, fmt: str = SHEET, ch: str = SHEET
) -> tuple[dict, dict]:
    """Build the zip and reveal the download buttons (runs after the batch generator)."""
    if not path:
        return _NO_DOWNLOADS
    plan = _plan(ctx, path, fmt, ch)
    return _downloads(plan) if plan.summary()["already_done"] else _NO_DOWNLOADS


def select_row(
    ctx: AppContext,
    path: str | None,
    folder_text: str | None,
    fmt: str,
    ch: str,
    evt: gr.SelectData,
) -> list:
    """Table click: show the line's ID, file name and audio, and where to find it."""
    if evt is None or not evt.row_value:
        return list(_EMPTY_DETAILS)
    # the "row" column survives sorting the table
    return row_details(ctx, path, folder_text, fmt, ch, evt.row_value[0])


_EMPTY_DETAILS = ("", "", None, gr.update(interactive=False), "", None, "")


def row_details(
    ctx: AppContext, path: str | None, folder_text: str | None, fmt: str, ch: str, row_number
) -> list:
    """ID, file name, audio, Show-in-folder target, row number and spoken-as text of a line."""
    if not path or row_number is None:
        return list(_EMPTY_DETAILS)
    plan = _plan(ctx, path, fmt, ch)
    row = _find_row(plan, row_number)
    if row is None:
        return list(_EMPTY_DETAILS)
    audio = plan.audio_path(row)
    found = audio if audio.exists() else None
    try:
        folder = resolve_export_folder(folder_text)
    except ExportFolderError:
        folder = None
    # Prefer the copy in the export folder: that's the folder the user looks in.
    in_folder = folder / audio.name if folder is not None else None
    where = in_folder if in_folder is not None and in_folder.exists() else audio
    spoken = str(plan.frame.at[row.index, "spoken_as"] or "").strip()
    return [
        row.id,
        audio.name,
        str(found) if found else None,
        gr.update(interactive=True),
        str(where),
        row.row,
        spoken or row.text,
    ]


def _find_row(plan: BatchPlan, row_number):
    return next((r for r in plan.rows if str(r.row) == str(row_number)), None)


def clear_take(ctx: AppContext, row_number) -> list:
    """A new line was selected: forget the previous take; enable the take buttons."""
    can = row_number is not None
    can_mic = can and bool(getattr(ctx.engine, "supports_conversion", False))
    return [
        None,
        "",
        gr.update(interactive=False),
        gr.update(interactive=False),
        None,
        gr.update(interactive=can),
        gr.update(interactive=can_mic),
    ]


def new_take(
    ctx: AppContext,
    path: str | None,
    fmt: str,
    ch: str,
    row_number,
    spoken: str = "",
    recording: str | None = None,
    mode: str = "text",
    temperature: float | None = None,
) -> list:
    """Make one new take for the selected line (nothing is replaced yet).

    mode "text": generate from `spoken`; mode "mic": convert `recording` into the voice."""
    nothing = [None, "", gr.update(interactive=False), gr.update(interactive=False), None]
    if not path or row_number is None:
        gr.Warning("Click a line in the table first.")
        return nothing
    plan = _plan(ctx, path, fmt, ch)
    row = _find_row(plan, row_number)
    if row is None or row.error or row.skip:
        gr.Warning(f"This line can't be generated: {row.error or row.skip if row else 'missing'}")
        return nothing
    if mode == "text" and not (spoken or "").strip():
        gr.Warning("Write how the line must sound in “Spoken as” first.")
        return nothing
    if mode == "mic" and not recording:
        gr.Warning("Record or upload your version of the line first.")
        return nothing
    try:
        take = make_take(
            plan,
            row,
            ctx.engine,
            ctx.settings,
            spoken="" if mode == "mic" else spoken,
            recording=Path(recording) if mode == "mic" else None,
            verifier=ctx.verifier,
            temperature=temperature,
        )
    except (SynthesisError, FFmpegError, OSError, RuntimeError) as exc:
        gr.Warning(f"Could not make a new take: {exc}")
        return nothing
    return [
        str(take.path),
        html.take_result(take.how, take.heard, take.passed, row.text),
        gr.update(interactive=True),
        gr.update(interactive=True),
        {"take": take, "mode": mode},
    ]


def use_take(
    ctx: AppContext, path: str | None, fmt: str, ch: str, row_number, state, folder_text: str
) -> list:
    """✓ Use this take: replace the line's audio, mark it fixed in the sheet, refresh."""
    if not path or not state or row_number is None:
        return [gr.update()] * 4 + [gr.update()] * 5
    plan = _plan(ctx, path, fmt, ch)
    row = _find_row(plan, row_number)
    take: Take = state["take"]
    try:
        folder = resolve_export_folder(folder_text)
    except ExportFolderError:
        folder = None
    dst = accept_take(plan, row, take, export_folder=folder)
    where = folder / dst.name if folder is not None else dst
    gr.Info(f"Saved: {dst.name}" + (f" (also in {folder})" if folder else ""))
    return [
        plan_table(plan),
        str(dst),
        dst.name,
        str(where),
        None,
        '<div class="nvg-verify ok"><b>✓ Saved.</b><span>The sheet says “fixed”.</span></div>',
        gr.update(interactive=False),
        gr.update(interactive=False),
        None,
    ]


def open_in_folder(path: str) -> None:
    if not path:
        raise gr.Error("Click a line in the table first.")
    try:
        show_in_folder(Path(path))
    except ExportFolderError as exc:
        raise gr.Error(str(exc)) from exc
    if not Path(path).exists():
        gr.Info("This line has no audio file yet; opened its folder.")


def stop_run() -> None:
    for event in list(_STOP_EVENTS.values()):
        event.set()
    gr.Info("Stopping after the current row…")


def queue_line(plan: BatchPlan, queue: dict | None) -> str:
    """Header above the fix panel while stepping through flagged lines."""
    if not queue or not queue.get("rows"):
        return ""
    rows, pos = queue["rows"], queue["pos"]
    if pos >= len(rows):
        return html.queue_done(len(rows))
    row = _find_row(plan, rows[pos])
    if row is None:
        return ""
    heard = str(plan.frame.at[row.index, "heard"] or "")
    return html.queue_line(pos + 1, len(rows), row.id, row.text, heard)


def load_flagged(ctx: AppContext, path: str | None, fmt: str, ch: str) -> dict | None:
    """⚑ button: queue every flagged line, starting at the first."""
    if not path:
        gr.Warning("Drop a spreadsheet first.")
        return None
    plan = _plan(ctx, path, fmt, ch)
    rows = [r.row for r in flagged_rows(plan)]
    if not rows:
        gr.Info("No flagged lines: Whisper heard every finished line correctly.")
        return None
    return {"rows": rows, "pos": 0}


def advance(queue: dict | None) -> dict | None:
    if not queue:
        return None
    return {"rows": queue["rows"], "pos": min(queue["pos"] + 1, len(queue["rows"]))}


def queue_row(queue: dict | None):
    if not queue or queue["pos"] >= len(queue["rows"]):
        return None
    return queue["rows"][queue["pos"]]


_RECORDER = mic.Recorder()

# Ask the browser for microphone access once, release it, and reload so Gradio's
# recorder lists the microphones (it hides devices until the site has permission).
ALLOW_MIC_JS = """
async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((t) => t.stop());
    location.reload();
  } catch (e) {
    alert("The browser blocked the microphone. Click the icon left of the address, " +
          "set Microphone to Allow, and reload (F5). Or use a microphone of this PC below.");
  }
}
"""


def find_pc_mics() -> list:
    """🔄: list the PC's audio inputs again (e.g. after plugging in a mic)."""
    devices = mic.list_inputs()
    if not devices:
        hint = "" if mic.available() else " (the 'sounddevice' package is missing)"
        gr.Warning("No microphone found on this PC" + hint + ".")
    else:
        gr.Info(f"Found {len(devices)} microphone(s).")
    return [
        gr.update(
            choices=[(d.label, d.index) for d in devices],
            value=devices[0].index if devices else None,
            label="Or record with a microphone on this PC"
            if devices
            else "No microphone found on this PC",
            interactive=bool(devices),
        ),
        gr.update(interactive=bool(devices)),
    ]


def start_pc_recording(device_index) -> list:
    device = next((d for d in mic.list_inputs() if d.index == device_index), None)
    if device is None:
        raise gr.Error("Pick a microphone first (🔄 Find mics if yours is missing).")
    try:
        _RECORDER.start(device)
    except Exception as exc:  # noqa: BLE001 - PortAudio/driver errors
        raise gr.Error(f"Could not open “{device.name}”: {exc}") from exc
    return [
        gr.update(interactive=False),
        gr.update(interactive=True),
        html.recording(device.name),
    ]


def stop_pc_recording(ctx: AppContext) -> list:
    import uuid

    dst = ctx.settings.output_dir / "_recordings" / f"pc_{uuid.uuid4().hex[:8]}.wav"
    buttons = [gr.update(interactive=True), gr.update(interactive=False)]
    try:
        path = _RECORDER.stop(dst)
    except Exception as exc:  # noqa: BLE001 - PortAudio/driver errors
        gr.Warning(f"Recording failed: {exc}")
        return [gr.update(), *buttons, "", False]
    return [str(path), *buttons, "", True]


def keep_line(ctx: AppContext, path: str | None, fmt: str, ch: str, row_number) -> list:
    """✓ Sounds OK: the user approves the line as it is (check 'ok: approved by you')."""
    if not path or row_number is None:
        gr.Warning("Click a line in the table first (or ⚑ Fix all flagged lines).")
        return [gr.update(), gr.update()]
    plan = _plan(ctx, path, fmt, ch)
    row = _find_row(plan, row_number)
    try:
        approve_line(plan, row)
    except SynthesisError as exc:
        gr.Warning(str(exc))
        return [gr.update(), gr.update()]
    return [
        plan_table(plan),
        '<div class="nvg-verify ok"><b>✓ Kept as it is.</b><span>The sheet says '
        "“ok: approved by you”.</span></div>",
    ]
