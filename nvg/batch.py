"""Batch processing: validate a sheet, generate every row, save progress, build a zip."""

from __future__ import annotations

import contextlib
import hashlib
import re
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nvg.audio_export import (
    ExportOptions,
    FFmpegError,
    decode_audio,
    export_audio,
    find_ffmpeg,
    normalize_channels,
    normalize_format,
)
from nvg.emotions import normalize_emotion, resolve_line_settings
from nvg.engines.base import TTSEngine
from nvg.export_folder import copy_into
from nvg.languages import LanguageError, normalize_language
from nvg.pacing import line_pace
from nvg.settings import Settings
from nvg.sheet_io import output_suffix, read_sheet, write_progress
from nvg.synthesis import SynthesisError, synthesize_verified, verify_audio
from nvg.text import clean_text
from nvg.verify import Verifier
from nvg.voicebank import Character, VoiceBank

DONE = "done"
_WINDOWS_FORBIDDEN = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                     *(f"lpt{i}" for i in range(1, 10))}  # fmt: skip


def safe_filename(name: str, max_len: int = 120) -> str:
    """Make a string safe as a Windows file name (without extension)."""
    s = _WINDOWS_FORBIDDEN.sub("_", name.strip())
    s = re.sub(r"\s+", "_", s).strip(" .")
    s = s[:max_len] or "line"
    if s.lower().split(".")[0] in _WINDOWS_RESERVED:
        s = f"_{s}"
    return s


@dataclass
class PlannedRow:
    index: int  # position in the DataFrame
    row: int  # row number as shown in Excel
    id: str
    character: Character | None
    language: str | None
    text: str
    fmt: str
    channels: str
    emotion: str
    file_stem: str
    error: str | None = None
    skip: str | None = None  # e.g. "empty text"
    warnings: list[str] = field(default_factory=list)


@dataclass
class BatchPlan:
    source: Path
    job_dir: Path
    progress_path: Path
    frame: pd.DataFrame
    rows: list[PlannedRow]

    @property
    def audio_dir(self) -> Path:
        return self.job_dir / "audio"

    def audio_path(self, row: PlannedRow) -> Path:
        return self.audio_dir / f"{row.file_stem}.{row.fmt}"

    def is_done(self, row: PlannedRow) -> bool:
        status = str(self.frame.at[row.index, "status"]).strip().lower()
        return status == DONE and self.audio_path(row).exists()

    def summary(self) -> dict[str, int]:
        done = sum(1 for r in self.rows if self.is_done(r))
        errors = sum(1 for r in self.rows if r.error)
        skipped = sum(1 for r in self.rows if r.skip and not r.error)
        return {
            "rows": len(self.rows),
            "already_done": done,
            "errors": errors,
            "skipped": skipped,
            "to_generate": len(self.rows) - done - errors - skipped,
        }

    def problems(self) -> list[str]:
        """Human-readable list of validation errors and warnings with row numbers."""
        out = []
        for r in self.rows:
            if r.error:
                out.append(f"row {r.row} ({r.id or 'no id'}): {r.error}")
            for w in r.warnings:
                out.append(f"row {r.row} ({r.id or 'no id'}): warning: {w}")
        return out


@dataclass
class BatchEvent:
    position: int  # 1-based among all rows
    total: int
    row: PlannedRow
    status: str
    seconds: float = 0.0
    finished: bool = False
    check: str = ""  # Whisper result: "ok", "ok after 2 tries", "listen: best of 4"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:8]


def job_dir_for(source: Path, output_dir: Path) -> Path:
    """Same file contents → same job folder, which is how resuming works."""
    return output_dir / f"{safe_filename(source.stem, 60)}_{file_hash(source)}"


def plan_batch(
    source: Path,
    bank: VoiceBank,
    settings: Settings,
    supported_languages: frozenset[str] = frozenset({"nl", "fr", "en"}),
    fmt: str | None = None,
    channels: str | None = None,
) -> BatchPlan:
    """Read and validate the sheet. Resumes statuses from an earlier run of the same file.

    `fmt` / `channels` override the sheet's format / channels columns for every row.
    """
    source = Path(source)
    frame = read_sheet(source)
    job_dir = job_dir_for(source, settings.output_dir)
    progress_path = job_dir / f"{safe_filename(source.stem, 60)}_progress{output_suffix(source)}"
    if progress_path.exists():
        previous = read_sheet(progress_path)
        if len(previous) == len(frame) and list(previous["id"]) == list(frame["id"]):
            frame["status"] = previous["status"].values
    for column in ("file", "heard", "check"):
        if column not in frame.columns:
            frame[column] = ""

    rows: list[PlannedRow] = []
    seen: dict[str, int] = {}
    for index, record in frame.iterrows():
        if fmt:
            record["format"] = fmt
        if channels:
            record["channels"] = channels
        rows.append(_plan_row(int(index), record, bank, supported_languages, seen))
    return BatchPlan(source, job_dir, progress_path, frame, rows)


def _plan_row(
    index: int,
    record: pd.Series,
    bank: VoiceBank,
    supported: frozenset[str],
    seen: dict[str, int],
) -> PlannedRow:
    row_id = str(record["id"]).strip()
    warnings: list[str] = []
    error: str | None = None
    skip: str | None = None

    fmt, w = normalize_format(record.get("format"))
    warnings += [w] if w else []
    channels, w = normalize_channels(record.get("channels"))
    warnings += [w] if w else []
    _, w = normalize_emotion(record.get("emotion"))
    warnings += [w] if w else []

    language: str | None = None
    try:
        language = normalize_language(record["language"])
        if language not in supported:
            error = f"unsupported language '{language}' for this engine"
    except LanguageError as exc:
        error = str(exc)

    name = str(record["character"]).strip()
    character = bank.find(name) if name else None
    if not name:
        error = error or "character is empty"
    elif character is None:
        reason = bank.unavailable_reason(name)
        if reason:
            error = error or f"character '{name}' unavailable: {reason}"
        else:
            hint = bank.suggest(name)
            suggestion = f" (did you mean {hint}?)" if hint else ""
            error = error or f"unknown character '{name}'{suggestion}"

    text = clean_text(record["text"])
    if not text:
        skip = "empty text"
    if not row_id:
        error = error or "id is empty"

    stem_base = safe_filename(f"{row_id}_{character.id if character else name}_{language or 'xx'}")
    count = seen.get(stem_base.lower(), 0) + 1
    seen[stem_base.lower()] = count
    if count > 1:
        warnings.append(f"duplicate id '{row_id}', saved as _{count}")
    stem = stem_base if count == 1 else f"{stem_base}_{count}"

    return PlannedRow(
        index=index,
        row=int(record["_row"]),
        id=row_id,
        character=character,
        language=language,
        text=text,
        fmt=fmt,
        channels=channels,
        emotion=str(record.get("emotion", "")),
        file_stem=stem,
        error=error,
        skip=skip,
        warnings=warnings,
    )


def run_batch(
    plan: BatchPlan,
    engine: TTSEngine,
    settings: Settings,
    stop: threading.Event | None = None,
    export: Callable[..., Path] = export_audio,
    verifier: Verifier | None = None,
    recheck: bool = False,
    export_folder: Path | None = None,
) -> Iterator[BatchEvent]:
    """Process every row, yielding one event per row. Progress is saved after each row.

    With a verifier, every generated line is checked with speech recognition and
    regenerated when the words don't match. With recheck=True, rows that are already
    done are checked too (from their audio file) and regenerated only if they fail.
    Errors never stop the batch; they are written to the row's status. Setting `stop`
    finishes the current row, saves, and ends the run. With export_folder, each finished
    audio file is also copied there as soon as it is made (see copy_results for the rest).
    """
    ffmpeg = find_ffmpeg(settings.audio.ffmpeg_path)
    if not ffmpeg:
        raise FFmpegError("ffmpeg not found (install it or set ffmpeg_path in settings.toml)")
    plan.audio_dir.mkdir(parents=True, exist_ok=True)
    total = len(plan.rows)
    write_progress(plan.frame, plan.progress_path)

    for position, row in enumerate(plan.rows, start=1):
        if stop is not None and stop.is_set():
            break
        started = time.perf_counter()
        if plan.is_done(row):
            if not (recheck and verifier is not None):
                check = str(plan.frame.at[row.index, "check"])
                yield BatchEvent(position, total, row, "already done", check=check)
                continue
            passed = _recheck_existing(plan, row, verifier, settings, ffmpeg)
            if passed:
                write_progress(plan.frame, plan.progress_path)
                yield BatchEvent(position, total, row, "checked ok",
                                 time.perf_counter() - started, check="ok")  # fmt: skip
                continue
        status = _process_row(plan, row, engine, settings, ffmpeg, export, verifier)
        plan.frame.at[row.index, "status"] = status
        if status == DONE:
            plan.frame.at[row.index, "file"] = plan.audio_path(row).name
            if export_folder is not None:
                with contextlib.suppress(OSError):  # copy_results reports it at the end
                    copy_into(plan.audio_path(row), export_folder)
        write_progress(plan.frame, plan.progress_path)
        engine.clear_cache()
        check = str(plan.frame.at[row.index, "check"]) if status == DONE else ""
        yield BatchEvent(position, total, row, status, time.perf_counter() - started,
                         check=check)  # fmt: skip


def _recheck_existing(
    plan: BatchPlan, row: PlannedRow, verifier: Verifier, settings: Settings, ffmpeg: str
) -> bool:
    """Check an existing audio file; record what was heard. True when it passes."""
    assert row.language is not None
    try:
        audio = decode_audio(plan.audio_path(row), ffmpeg)
        result = verify_audio(verifier, audio, 16000, row.language, row.text, settings.verify)
    except Exception:  # noqa: BLE001 - unreadable file: just regenerate it
        return False
    plan.frame.at[row.index, "heard"] = result.heard
    if result.passed:
        plan.frame.at[row.index, "check"] = "ok"
    return result.passed


def _process_row(
    plan: BatchPlan,
    row: PlannedRow,
    engine: TTSEngine,
    settings: Settings,
    ffmpeg: str,
    export: Callable[..., Path],
    verifier: Verifier | None = None,
) -> str:
    if row.error:
        return f"error: {row.error}"
    if row.skip:
        return f"skipped: {row.skip}"
    assert row.character is not None and row.language is not None
    line = resolve_line_settings(row.character, row.language, row.emotion)
    try:
        verified = synthesize_verified(
            engine, verifier, row.character, row.language, row.text, line, settings.text,
            settings.verify,
        )  # fmt: skip
        result = verified.result
        pace = line_pace(
            result.audio, result.sample_rate, row.text, row.language, line.pace, line.max_rate
        )
        export(
            result.audio,
            result.sample_rate,
            plan.audio_path(row),
            ExportOptions(fmt=row.fmt, channels=row.channels, pace=pace),
            settings.audio,
            ffmpeg=ffmpeg,
        )
    except SynthesisError as exc:
        return f"error: {exc}"
    except FFmpegError as exc:
        return f"error: {exc}"
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the batch
        return f"error: unexpected {type(exc).__name__}: {exc}"
    plan.frame.at[row.index, "check"] = verified.check
    plan.frame.at[row.index, "heard"] = verified.verification.heard if verified.verification else ""
    return DONE


def updated_sheet_name(plan: BatchPlan) -> str:
    return f"{safe_filename(plan.source.stem, 60)}_updated{plan.progress_path.suffix}"


def copy_results(plan: BatchPlan, folder: Path) -> tuple[int, list[str]]:
    """Copy every finished audio file and the updated sheet into the export folder.

    Files already there with the same size and an equal or newer time are skipped.
    Returns (files copied, names that failed).
    """
    copied, failed = 0, []
    sources = [(plan.audio_path(r), None) for r in plan.rows if plan.is_done(r)]
    if plan.progress_path.exists():
        sources.append((plan.progress_path, updated_sheet_name(plan)))
    for src, name in sources:
        dst = folder / (name or src.name)
        try:
            if dst.exists():
                a, b = src.stat(), dst.stat()
                if a.st_size == b.st_size and b.st_mtime >= a.st_mtime:
                    continue
            copy_into(src, folder, name)
            copied += 1
        except OSError:
            failed.append(dst.name)
    return copied, failed


def build_zip(plan: BatchPlan) -> Path:
    """Zip all generated audio plus the updated sheet into the job folder."""
    zip_path = plan.job_dir / f"{plan.job_dir.name}.zip"
    updated_name = updated_sheet_name(plan)
    tmp = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for row in plan.rows:
            path = plan.audio_path(row)
            if path.exists():
                zf.write(path, arcname=f"audio/{path.name}")
        if plan.progress_path.exists():
            zf.write(plan.progress_path, arcname=updated_name)
    tmp.replace(zip_path)
    return zip_path
