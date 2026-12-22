"""Tab 2: Excel Batch Processor. Drop a sheet, check it, run it, download the results."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import pandas as pd

from nvg.audio_export import FFmpegError
from nvg.batch import BatchPlan, build_zip, copy_results, plan_batch, run_batch
from nvg.export_folder import ExportFolderError, resolve_export_folder, show_in_folder
from nvg.sheet_io import SUPPORTED_EXTENSIONS, SheetError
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
        records.append(
            [
                r.row,
                r.id,
                r.character.display_name
                if r.character
                else str(plan.frame.at[r.index, "character"]),
                r.language or "?",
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
            gr.Markdown(
                "Columns: **id, character, language, text**, and optionally **format** "
                "(wav/mp3/ogg), **channels** (mono/stereo) and **emotion**. Works with "
                "`.xlsx` `.xlsm` `.xls` `.csv` `.ods`. Running the same file again picks up "
                "where it stopped."
            )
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
                column_widths=["4%", "8%", "10%", "6%", "28%", "5%", "6%", "7%", "10%", "16%"],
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

    table.select(
        on_select,
        [source, folder.textbox, *choice],
        [sel_id, sel_file, sel_audio, show_btn, sel_path],
        show_progress="hidden",
        concurrency_limit=None,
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


def _plan(ctx: AppContext, path: str, fmt: str = SHEET, ch: str = SHEET) -> BatchPlan:
    return plan_batch(
        Path(path),
        ctx.bank,
        ctx.settings,
        ctx.engine.supported_languages,
        fmt=None if fmt in (None, SHEET) else fmt,
        channels=None if ch in (None, SHEET) else ch,
    )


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
            if event.status not in ("already done", "checked ok"):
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
    empty = ["", "", None, gr.update(interactive=False), ""]
    if not path or evt is None or not evt.row_value:
        return empty
    plan = _plan(ctx, path, fmt, ch)
    shown_row = evt.row_value[0]  # the "row" column survives sorting the table
    row = next((r for r in plan.rows if str(r.row) == str(shown_row)), None)
    if row is None:
        return empty
    audio = plan.audio_path(row)
    found = audio if audio.exists() else None
    try:
        folder = resolve_export_folder(folder_text)
    except ExportFolderError:
        folder = None
    # Prefer the copy in the export folder: that's the folder the user looks in.
    in_folder = folder / audio.name if folder is not None else None
    where = in_folder if in_folder is not None and in_folder.exists() else audio
    return [
        row.id,
        audio.name,
        str(found) if found else None,
        gr.update(interactive=True),
        str(where),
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
