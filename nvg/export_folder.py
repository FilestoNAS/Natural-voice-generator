"""User-chosen export folder: validate/create it, copy results into it, pick it with a dialog.

The app runs on the user's own PC, so a native folder dialog opened by the server
appears on their screen. The dialog runs in a separate process because Tk must own
its thread and Gradio handlers run on worker threads.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path


class ExportFolderError(ValueError):
    """The chosen export folder can't be used; the message is shown to the user."""


def resolve_export_folder(text: str | None) -> Path | None:
    """Turn the folder field into a usable folder, creating it if needed.

    Empty → None (no export folder; files are only offered as downloads).
    """
    value = (text or "").strip().strip('"').strip("'").strip()
    if not value:
        return None
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if not path.is_absolute():
        raise ExportFolderError(f"Use a full folder path, like D:\\Audio\\Lolo (got '{value}').")
    if path.exists() and not path.is_dir():
        raise ExportFolderError(f"'{path}' is a file, not a folder.")
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".nvg-write-test-{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise ExportFolderError(f"Can't save in '{path}': {reason}.") from exc
    return path


def copy_into(src: Path, folder: Path, name: str | None = None) -> Path:
    """Copy one file into the export folder (overwriting), via a temp file."""
    dst = folder / (name or src.name)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return dst


_PICKER = r"""
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
chosen = filedialog.askdirectory(
    parent=root, initialdir=sys.argv[1] or None, mustexist=False,
    title="Choose or create the export folder",
)
root.destroy()
sys.stdout.write(chosen or "")
"""


def pick_folder(initial: str | None = None, timeout: float = 600) -> str | None:
    """Show the system folder dialog. Returns the folder, or None when cancelled.

    Raises ExportFolderError when no dialog can be shown (for example no desktop).
    """
    start = (initial or "").strip().strip('"')
    if start and not Path(start).is_dir():
        start = str(Path(start).parent) if Path(start).parent.is_dir() else ""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            [sys.executable, "-c", _PICKER, start],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=flags,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExportFolderError("The folder window could not be opened.") from exc
    if result.returncode != 0:
        raise ExportFolderError(
            "The folder window could not be opened. Type or paste the folder path instead."
        )
    chosen = result.stdout.strip()
    return str(Path(chosen)) if chosen else None


_FILE_PICKER = r"""
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
chosen = filedialog.askopenfilename(
    parent=root, initialdir=sys.argv[1] or None, title="Open a spreadsheet",
    filetypes=[("Spreadsheets", "*.xlsx *.xlsm *.xls *.csv *.ods"), ("All files", "*.*")],
)
root.destroy()
sys.stdout.write(chosen or "")
"""


def pick_sheet(initial: str | None = None, timeout: float = 600) -> str | None:
    """Show the system "open file" dialog for a spreadsheet. None when cancelled.

    Raises ExportFolderError when no dialog can be shown."""
    start = (initial or "").strip().strip('"')
    if start:
        start_path = Path(start)
        start = str(start_path if start_path.is_dir() else start_path.parent)
        if not Path(start).is_dir():
            start = ""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            [sys.executable, "-c", _FILE_PICKER, start],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=flags,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExportFolderError("The file window could not be opened.") from exc
    if result.returncode != 0:
        raise ExportFolderError(
            "The file window could not be opened. Type or paste the file path instead."
        )
    chosen = result.stdout.strip()
    return str(Path(chosen)) if chosen else None


def show_in_folder(path: Path) -> None:
    """Open the system file browser with `path` selected (or its folder).

    The app runs on the user's own PC, so the window opens on their screen.
    """
    path = Path(path)
    target = path if path.exists() else path.parent
    if not target.exists():
        raise ExportFolderError(f"'{target}' doesn't exist (yet).")
    try:
        if sys.platform == "win32":
            # Explorer parses its own command line: with an argument list, Python quotes the
            # whole '/select,<path>' and Explorer falls back to Documents when the path has
            # spaces. Quote only the path. (A string command is still no shell.)
            if path.exists():
                subprocess.Popen(f'explorer /select,"{path}"')
            else:
                subprocess.Popen(f'explorer "{target}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)] if path.exists() else ["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target if target.is_dir() else target.parent)])
    except OSError as exc:
        raise ExportFolderError("The folder window could not be opened.") from exc
