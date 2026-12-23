"""Read voiceline sheets (xlsx/xlsm/xls/csv/ods) and write progress copies safely."""

from __future__ import annotations

import csv
import os
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("id", "character", "language", "text")
OPTIONAL_COLUMNS = ("format", "channels", "emotion", "status", "sound", "sound_position")
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
SUPPORTED_EXTENSIONS = (".xlsx", ".xlsm", ".xls", ".csv", ".ods")
PREFERRED_SHEET = "voicelines"

_HEADER_ALIASES = {
    "personage": "character", "karakter": "character", "personnage": "character",
    "voice": "character", "stem": "character",
    "taal": "language", "langue": "language", "lang": "language",
    "tekst": "text", "texte": "text", "line": "text", "voiceline": "text",
    "formaat": "format", "kanalen": "channels", "canaux": "channels",
    "emotie": "emotion", "émotion": "emotion", "emotie/emotion": "emotion",
    "spoken_as": "spoken_as", "uitspraak": "spoken_as", "fonetisch": "spoken_as",
    "phonetic": "spoken_as", "prononciation": "spoken_as", "say_as": "spoken_as",
    "geluid": "sound", "son": "sound", "bruit": "sound", "sfx": "sound",
    "sound_effect": "sound", "dierengeluid": "sound", "animal_sound": "sound",
    "sound_at": "sound_position", "position": "sound_position", "positie": "sound_position",
    "plaats": "sound_position", "geluid_positie": "sound_position",
    "geluid_waar": "sound_position", "position_son": "sound_position",
}  # fmt: skip


class SheetError(ValueError):
    """The file can't be used; the message is shown to the user."""


def _normalize_header(name: object) -> str:
    key = str(name).strip().lower().replace(" ", "_")
    return _HEADER_ALIASES.get(key, key)


def _read_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - cp1252 decodes almost anything
        raise SheetError("could not read the CSV text encoding")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","
    from io import StringIO

    return pd.read_csv(StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def _read_excel(path: Path) -> pd.DataFrame:
    engine = {".xls": "xlrd", ".ods": "odf"}.get(path.suffix.lower(), "openpyxl")
    try:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, engine=engine)
    except ImportError as exc:
        raise SheetError(f"missing library for {path.suffix} files: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - corrupt / password-protected files
        raise SheetError(f"could not open {path.name}: {exc}") from exc
    if not sheets:
        raise SheetError("the file has no sheets")
    for name, frame in sheets.items():
        if str(name).strip().lower() == PREFERRED_SHEET:
            return frame
    return next(iter(sheets.values()))


def read_sheet(path: Path) -> pd.DataFrame:
    """Return a DataFrame with normalized lowercase column names and string cells.

    Fully empty rows are dropped. The original row number (as Excel shows it) is kept
    in the column '_row'. Missing optional columns are added empty.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise SheetError(
            f"unsupported file type '{suffix}' (use {', '.join(SUPPORTED_EXTENSIONS)})"
        )
    frame = _read_csv(path) if suffix == ".csv" else _read_excel(path)
    frame = frame.rename(columns=_normalize_header)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    if "sound" in frame.columns:  # a sheet of only sounds needs no voice columns
        for column in ("character", "language", "text"):
            if column not in frame.columns:
                frame[column] = ""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise SheetError(f"missing column(s): {', '.join(missing)}")
    frame = frame.fillna("").astype(str).apply(lambda col: col.str.strip())
    frame.insert(0, "_row", range(2, len(frame) + 2))  # header is row 1
    content = [c for c in frame.columns if c not in ("_row", "status")]
    frame = frame[(frame[content] != "").any(axis=1)].reset_index(drop=True)
    for column in OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame


def output_suffix(source: Path) -> str:
    """Progress copies keep CSV as CSV; everything else is written as .xlsx."""
    return ".csv" if source.suffix.lower() == ".csv" else ".xlsx"


# Progress sheets are written by the batch thread and read by UI clicks (table rows,
# fix queue) at the same time. On Windows a file that is open for reading can't be
# replaced, and a file being replaced can't be opened, so both sides share this lock
# and retry briefly when another program (Excel, a virus scanner) holds the file.
PROGRESS_LOCK = threading.RLock()
_RETRY_SECONDS = 5.0


def _retry(action, what: str):
    deadline = time.monotonic() + _RETRY_SECONDS
    while True:
        try:
            return action()
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                raise PermissionError(
                    f"{what} is in use by another program (is it open in Excel?)"
                ) from exc
            time.sleep(0.1)


def read_progress(path: Path) -> pd.DataFrame:
    """Read a progress sheet that the batch may be writing right now."""
    with PROGRESS_LOCK:
        return _retry(lambda: read_sheet(path), path.name)


def write_progress(frame: pd.DataFrame, dst: Path) -> None:
    """Atomically write the sheet (temp file + rename) so a crash never corrupts it."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = frame.drop(columns=["_row"], errors="ignore")
    fd, tmp_name = tempfile.mkstemp(prefix=".progress_", suffix=dst.suffix, dir=dst.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if dst.suffix.lower() == ".csv":
            out.to_csv(tmp, index=False, encoding="utf-8-sig")
        else:
            with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
                out.to_excel(writer, index=False, sheet_name=PREFERRED_SHEET)
                sheet = writer.sheets[PREFERRED_SHEET]
                for idx, column in enumerate(out.columns, start=1):
                    width = 80 if column == "text" else max(10, len(str(column)) + 2)
                    sheet.column_dimensions[sheet.cell(1, idx).column_letter].width = width
                sheet.freeze_panes = "A2"
        with PROGRESS_LOCK:
            _retry(lambda: os.replace(tmp, dst), dst.name)
    finally:
        if tmp.exists():
            tmp.unlink()


def snapshot_sheet(original: Path, output_dir: Path) -> Path:
    """Copy a spreadsheet from anywhere on this PC into output/_sheets/<hash>/<name>, so
    a run reads a file that doesn't change under it, while the user keeps editing the
    original. Same content gives the same copy (and so the same job folder).

    Raises SheetError with a readable message when the file can't be read."""
    import hashlib

    original = Path(str(original).strip().strip('"'))
    if not str(original) or not original.is_file():
        raise SheetError(f"file not found: {original}")
    if original.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise SheetError(
            f"unsupported file type '{original.suffix}' (use {', '.join(SUPPORTED_EXTENSIONS)})"
        )
    try:
        data = _retry(original.read_bytes, original.name)
    except PermissionError as exc:
        raise SheetError(f"{original.name} can't be read right now: {exc}") from exc
    except OSError as exc:
        raise SheetError(f"{original.name} can't be read: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()[:8]
    dst = Path(output_dir) / "_sheets" / digest / original.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    return dst
