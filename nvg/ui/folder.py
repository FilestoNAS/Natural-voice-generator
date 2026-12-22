"""Export folder field: a path box plus a Browse button that opens the system dialog."""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from nvg.export_folder import ExportFolderError, pick_folder

PLACEHOLDER = r"Leave empty to only download, or e.g. D:\Audio\Lolo (created if missing)"


@dataclass
class FolderPicker:
    textbox: gr.Textbox
    browse: gr.Button
    saved: gr.BrowserState


def folder_state(storage_key: str) -> gr.BrowserState:
    """Remembered folder. Create it outside the tabs: a tab that isn't open yet
    doesn't load its BrowserState until it is shown."""
    return gr.BrowserState("", storage_key=storage_key)


def folder_picker(saved: gr.BrowserState) -> FolderPicker:
    """Build the field and wire Browse + remembering the folder in this browser."""
    with gr.Row(equal_height=True, elem_classes="nvg-folder-row"):
        textbox = gr.Textbox(
            label="📁 Export folder",
            placeholder=PLACEHOLDER,
            scale=5,
            min_width=260,  # wraps the button below it in narrow columns
            max_lines=1,
        )
        browse = gr.Button("Browse…", scale=1, min_width=110, variant="secondary")
    # Not queued behind a running batch: the dialog must open even while lines generate.
    browse.click(browse_folder, textbox, textbox, show_progress="hidden", concurrency_limit=None)
    textbox.change(
        lambda v: v or "", textbox, saved, show_progress="hidden", concurrency_limit=None
    )
    return FolderPicker(textbox, browse, saved)


def restore_folder(saved: str | None) -> str:
    return saved or ""


def browse_folder(current: str | None) -> str:
    try:
        chosen = pick_folder(current)
    except ExportFolderError as exc:
        gr.Warning(str(exc))
        return current or ""
    return chosen if chosen is not None else (current or "")
