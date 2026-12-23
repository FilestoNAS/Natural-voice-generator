"""Batch processing: validate a sheet, generate every row, save progress, build a zip."""

from __future__ import annotations

import contextlib
import hashlib
import re
import shutil
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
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
from nvg.sheet_io import output_suffix, read_progress, read_sheet, write_progress
from nvg.sounds import SoundLibrary
from nvg.synthesis import (
    ENGINE_LOCK,
    SynthesisError,
    synthesize_verified,
    verify_audio,
)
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
    spoken: str = ""  # optional 'spoken_as' respelling used for generation
    sound: Path | None = None  # own sound file (sound column)
    sound_after: bool = False  # sound_position "after": the line first, then the sound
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
        previous = read_progress(progress_path)
        same_rows = len(previous) == len(frame) and list(previous["id"]) == list(frame["id"])
    else:
        same_rows = False
    for column in ("file", "heard", "check", "spoken_as"):
        if column not in frame.columns:
            frame[column] = ""
    if same_rows:
        frame["status"] = previous["status"].values
        for column in ("file", "heard", "check"):
            if column in previous.columns:
                frame[column] = previous[column].values
        if "spoken_as" in previous.columns:
            # A fix made in the app counts unless the user's own sheet has one for that row.
            mine = frame["spoken_as"].astype(str).str.strip()
            frame["spoken_as"] = mine.where(mine != "", previous["spoken_as"].values)

    rows: list[PlannedRow] = []
    seen: dict[str, int] = {}
    sounds = SoundLibrary(settings.sounds_dir)
    for index, record in frame.iterrows():
        if fmt:
            record["format"] = fmt
        if channels:
            record["channels"] = channels
        rows.append(_plan_row(int(index), record, bank, supported_languages, seen, sounds))
    plan = BatchPlan(source, job_dir, progress_path, frame, rows)
    if not fmt:
        _use_rendered_format(plan)
    return plan


def _use_rendered_format(plan: BatchPlan) -> None:
    """With "From sheet", a line rendered earlier with a Format override (e.g. OGG while
    the sheet says mp3) keeps the format of its existing file, as recorded in the
    progress sheet's `file` column, so it is found, played and fixed in place."""
    for row in plan.rows:
        name = str(plan.frame.at[row.index, "file"] or "").strip()
        rendered = Path(name)
        ext = rendered.suffix.lower().lstrip(".")
        if rendered.stem != row.file_stem or ext == row.fmt or ext not in ("wav", "mp3", "ogg"):
            continue
        if (plan.audio_dir / name).exists() and not plan.audio_path(row).exists():
            row.fmt = ext


def _plan_row(
    index: int,
    record: pd.Series,
    bank: VoiceBank,
    supported: frozenset[str],
    seen: dict[str, int],
    sounds: SoundLibrary | None = None,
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

    sound_name = str(record.get("sound", "") or "").strip()
    sound = None
    if sound_name.lower() == "nan":
        sound_name = ""
    if sound_name:
        found = sounds.find(sound_name) if sounds is not None else None
        if found is None:
            hint = sounds.suggest(sound_name) if sounds is not None else None
            suggestion = f" (did you mean {hint}?)" if hint else ""
            error = f"unknown sound '{sound_name}'{suggestion}"
        else:
            sound = found
    text = clean_text(record["text"])
    sound_only = bool(sound_name) and not text  # just the sound, no voiceline
    sound_after, w = normalize_sound_position(record.get("sound_position"))
    warnings += [w] if w and sound_name else []

    language: str | None = None
    raw_language = str(record["language"]).strip()
    if not (sound_only and not raw_language):
        try:
            language = normalize_language(record["language"])
            if language not in supported and not sound_only:
                error = error or f"unsupported language '{language}' for this engine"
        except LanguageError as exc:
            error = error or str(exc)

    name = str(record["character"]).strip()
    character = bank.find(name) if name and not sound_only else None
    if sound_only:
        pass
    elif not name:
        error = error or "character is empty"
    elif character is None:
        reason = bank.unavailable_reason(name)
        if reason:
            error = error or f"character '{name}' unavailable: {reason}"
        else:
            hint = bank.suggest(name)
            suggestion = f" (did you mean {hint}?)" if hint else ""
            error = error or f"unknown character '{name}'{suggestion}"

    if not text and not sound_only:
        skip = "empty text"
    if not row_id:
        error = error or "id is empty"

    if sound_only:  # <id>_<sound>[_<language>]
        label = (sound.path.stem if sound else Path(sound_name.replace("\\", "/")).stem) or "sound"
        stem_base = safe_filename(f"{row_id}_{label}" + (f"_{language}" if language else ""))
    else:
        stem_base = safe_filename(
            f"{row_id}_{character.id if character else name}_{language or 'xx'}"
        )
    count = seen.get(stem_base.lower(), 0) + 1
    seen[stem_base.lower()] = count
    if count > 1:
        warnings.append(f"duplicate id '{row_id}', saved as _{count}")
    stem = stem_base if count == 1 else f"{stem_base}_{count}"
    spoken = clean_text(str(record.get("spoken_as", "") or ""))
    if spoken.lower() == "nan":
        spoken = ""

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
        spoken=spoken,
        sound=sound.path if sound else None,
        sound_after=sound_after,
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
    earlier = earlier_lines(settings.output_dir, exclude=plan.job_dir)
    unsaved = False

    def save() -> None:
        # A progress sheet that can't be written right now (held open by Excel or a
        # virus scanner) never stops the batch: the next row writes it again.
        nonlocal unsaved
        try:
            write_progress(plan.frame, plan.progress_path)
            unsaved = False
        except OSError:
            unsaved = True

    for position, row in enumerate(plan.rows, start=1):
        if stop is not None and stop.is_set():
            break
        started = time.perf_counter()
        if not plan.is_done(row) and reuse_line(plan, row, earlier):
            save()
            if export_folder is not None:
                with contextlib.suppress(OSError):
                    copy_into(plan.audio_path(row), export_folder)
            check = str(plan.frame.at[row.index, "check"])
            yield BatchEvent(position, total, row, "reused", check=check)
            continue
        if plan.is_done(row):
            if not (recheck and verifier is not None):
                check = str(plan.frame.at[row.index, "check"])
                yield BatchEvent(position, total, row, "already done", check=check)
                continue
            passed = _recheck_existing(plan, row, verifier, settings, ffmpeg)
            if passed:
                save()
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
        save()
        engine.clear_cache()
        check = str(plan.frame.at[row.index, "check"]) if status == DONE else ""
        yield BatchEvent(position, total, row, status, time.perf_counter() - started,
                         check=check)  # fmt: skip
    if unsaved:  # last chance; this one reports the error
        write_progress(plan.frame, plan.progress_path)


@dataclass(frozen=True)
class EarlierLine:
    """A finished line from an earlier run (another job folder)."""

    path: Path
    check: str
    heard: str
    spoken: str = ""  # spoken_as used for it (a "Spoken as" fix), "" when none


def _norm(value: object) -> str:
    value = "" if value is None else str(value)
    return "" if value.lower() == "nan" else clean_text(value)


def _line_key(file_name: str, text: object, emotion: object, sound: object = "") -> tuple:
    return (file_name.lower(), _norm(text), _norm(emotion).lower(), _norm(sound).lower())


def _check_rank(check: str) -> int:
    """How good an earlier take is: hand fix > approved by you > ok > flagged."""
    check = check.strip().lower()
    if check.startswith("fixed"):
        return 3
    if check == APPROVED:
        return 2
    if check.startswith("ok"):
        return 1
    return 0


EarlierLines = dict[tuple, list[EarlierLine]]


def earlier_lines(output_dir: Path, exclude: Path | None = None) -> EarlierLines:
    """Finished lines of every earlier run in output_dir, so an edited sheet (a new job
    folder) can reuse them. Keyed by file name (id, voice, language, format) + text +
    emotion. Candidates are sorted best first: a hand fix, then a line you approved,
    then ok, then flagged; the newest file wins between equals. So a later full re-run
    never hides a fix or approval made in the app."""
    found: dict[tuple, list[tuple[int, float, EarlierLine]]] = {}
    if not output_dir.is_dir():
        return {}
    for job in output_dir.iterdir():
        if not job.is_dir() or (exclude is not None and job.resolve() == exclude.resolve()):
            continue
        for progress in job.glob("*_progress.*"):
            if progress.name.endswith(".part"):
                continue
            try:
                frame = read_progress(progress)
            except Exception:  # noqa: BLE001 - an unreadable old sheet is just skipped
                continue
            for _, rec in frame.iterrows():
                name = str(rec.get("file", "") or "").strip()
                if str(rec.get("status", "")).strip().lower() != DONE or not name:
                    continue
                path = job / "audio" / name
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                sound = _norm(rec.get("sound"))
                if sound and normalize_sound_position(rec.get("sound_position"))[0]:
                    sound = f"{sound}@after"
                key = _line_key(name, rec.get("text"), rec.get("emotion"), sound)
                line = EarlierLine(path, str(rec.get("check", "") or ""),
                                   str(rec.get("heard", "") or ""),
                                   _norm(rec.get("spoken_as")))  # fmt: skip
                found.setdefault(key, []).append((_check_rank(line.check), mtime, line))
    return {
        key: [line for _, _, line in sorted(items, key=lambda i: (i[0], i[1]), reverse=True)]
        for key, items in found.items()
    }


def _earlier_match(plan: BatchPlan, row: PlannedRow, earlier: EarlierLines) -> EarlierLine | None:
    if row.error or row.skip or row.character is None or not earlier:
        return None
    sound = plan.frame.at[row.index, "sound"] if "sound" in plan.frame.columns else ""
    if sound and row.sound_after:
        sound = f"{sound}@after"
    key = _line_key(plan.audio_path(row).name, row.text, row.emotion, sound)
    for line in earlier.get(key, []):
        if _usable(row, line):
            return line
    return None


def _usable(row: PlannedRow, line: EarlierLine) -> bool:
    # A fix made in the app (Spoken as, own recording, approval) carries over, unless
    # the sheet now asks for another respelling of its own.
    if row.spoken and row.spoken != line.spoken:
        return False
    assert row.character is not None
    try:
        if row.character.reference_audio.stat().st_mtime > line.path.stat().st_mtime:
            return False  # the voice's clip changed after this line was made
    except OSError:
        return False
    try:
        import soundfile as sf

        channels = sf.info(str(line.path)).channels
        if channels != (2 if row.channels == "stereo" else 1):
            return False
    except Exception:  # noqa: BLE001 - format soundfile can't read: trust the file name
        pass
    return True


def reusable_count(plan: BatchPlan, earlier: EarlierLines) -> int:
    """How many rows still to generate can be copied from earlier runs instead."""
    return sum(1 for r in plan.rows if not plan.is_done(r) and _earlier_match(plan, r, earlier))


def reuse_line(plan: BatchPlan, row: PlannedRow, earlier: EarlierLines) -> bool:
    """Copy a matching line from an earlier run instead of generating it again.

    Not reused when the voice's reference clip is newer than the old file (the voice
    changed) or the old file has the wrong number of channels."""
    line = _earlier_match(plan, row, earlier)
    if line is None:
        return False
    dst = plan.audio_path(row)
    tmp = dst.with_name(dst.name + ".part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(line.path, tmp)
    tmp.replace(dst)
    plan.frame.at[row.index, "status"] = DONE
    plan.frame.at[row.index, "file"] = dst.name
    plan.frame.at[row.index, "check"] = line.check
    plan.frame.at[row.index, "heard"] = line.heard
    if line.spoken and not row.spoken:
        plan.frame.at[row.index, "spoken_as"] = line.spoken
        row.spoken = line.spoken
    return True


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


SOUND_RATE = 44100
SOUND_GAP_SECONDS = 0.3  # silence between a row's sound and its voiceline


_BEFORE = {"", "before", "voor", "vooraf", "eerst", "avant", "start", "begin"}
_AFTER = {"after", "na", "achter", "achteraf", "daarna", "erna", "après", "apres", "end",
          "einde", "eind", "fin"}  # fmt: skip


def normalize_sound_position(value: object) -> tuple[bool, str | None]:
    """sound_position cell → (after?, warning). Empty means before the line."""
    text = "" if value is None else str(value).strip().lower()
    if text == "nan":
        text = ""
    if text in _AFTER:
        return True, None
    if text in _BEFORE:
        return False, None
    return False, f"unknown sound_position '{value}', using before (use before or after)"


def with_sound(row: PlannedRow, audio: np.ndarray, rate: int, ffmpeg: str) -> np.ndarray:
    """The row's own sound (if any) and the voiceline with a short pause between them:
    sound first, or with sound_position "after" the line first ("Wie zegt … [boe]")."""
    if row.sound is None:
        return audio
    sound = decode_audio(row.sound, ffmpeg, rate).astype(np.float32)
    gap = np.zeros(int(rate * SOUND_GAP_SECONDS), np.float32)
    voice = np.asarray(audio, np.float32)
    parts = [voice, gap, sound] if row.sound_after else [sound, gap, voice]
    return np.concatenate(parts)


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
    if row.sound is not None and not row.text:  # just the sound
        try:
            audio = decode_audio(row.sound, ffmpeg, SOUND_RATE)
            if audio.size == 0:
                return "error: the sound file is empty"
            export(audio, SOUND_RATE, plan.audio_path(row),
                   ExportOptions(fmt=row.fmt, channels=row.channels, pace=1.0), settings.audio,
                   ffmpeg=ffmpeg)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one bad row must not stop the batch
            return f"error: sound: {exc}"
        plan.frame.at[row.index, "check"] = ""
        plan.frame.at[row.index, "heard"] = ""
        return DONE
    assert row.character is not None and row.language is not None
    line = resolve_line_settings(row.character, row.language, row.emotion)
    try:
        verified = synthesize_verified(
            engine, verifier, row.character, row.language, row.text, line, settings.text,
            settings.verify, spoken=row.spoken,
        )  # fmt: skip
        result = verified.result
        pace = line_pace(
            result.audio, result.sample_rate, row.spoken or row.text, row.language, line.pace,
            line.max_rate,
        )  # fmt: skip
        export(
            with_sound(row, result.audio, result.sample_rate, ffmpeg),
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


def flagged_rows(plan: BatchPlan) -> list[PlannedRow]:
    """Lines Whisper flagged ('listen: best of N') whose audio exists, in sheet order."""
    out = []
    for row in plan.rows:
        check = str(plan.frame.at[row.index, "check"] or "")
        if check.startswith("listen") and plan.audio_path(row).exists():
            out.append(row)
    return out


@dataclass
class Take:
    """A new try for one line, made by hand to fix its pronunciation."""

    path: Path  # exported audio, in the job's _takes folder
    how: str  # "spoken as" or "own recording"
    spoken: str  # the respelling used ("" for a recording)
    heard: str  # what Whisper heard ("" without a verifier)
    passed: bool | None  # Whisper verdict, None without a verifier


def make_take(
    plan: BatchPlan,
    row: PlannedRow,
    engine: TTSEngine,
    settings: Settings,
    spoken: str = "",
    recording: Path | None = None,
    verifier: Verifier | None = None,
    export: Callable[..., Path] = export_audio,
    temperature: float | None = None,
) -> Take:
    """Make one new take of a line: from a respelling (`spoken`) or, with `recording`,
    by voice conversion of the user's own recording into the character's voice.
    Nothing in the sheet changes until accept_take()."""
    import uuid

    if row.character is None or row.language is None:
        raise SynthesisError(row.error or "this line can't be generated")
    ffmpeg = find_ffmpeg(settings.audio.ffmpeg_path)
    if not ffmpeg:
        raise FFmpegError("ffmpeg not found (install it or set ffmpeg_path in settings.toml)")
    line = resolve_line_settings(row.character, row.language, row.emotion)
    if temperature is not None:  # "Variation" in the fix panel: lower = steadier voice
        line = replace(line, temperature=max(0.05, min(2.0, float(temperature))))
    if recording is not None:
        if not getattr(engine, "supports_conversion", False):
            raise SynthesisError(f"the {engine.name} engine can't use a recording")
        # Any format the browser or user gives (wav/webm/mp3) → 16 kHz mono wav.
        import soundfile as sf

        speech = decode_audio(Path(recording), ffmpeg, 16000)
        seconds = speech.size / 16000
        if seconds < 0.3:
            raise SynthesisError("the recording is empty or too short")
        if seconds > 30:
            raise SynthesisError(f"the recording is {seconds:.0f} s; keep it under 30 s")
        source = plan.job_dir / "_takes" / f"{row.file_stem}_recording.wav"
        source.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(source), speech, 16000)
        with ENGINE_LOCK:
            audio = np.asarray(
                engine.convert(source, row.character.reference_audio), np.float32
            ).reshape(-1)
        engine.clear_cache()
        rate, pace, how, spoken = engine.sample_rate, 1.0, "own recording", ""
    else:
        say = spoken.strip() or row.text
        # Same retries as the batch: a try that runs away or that Whisper doesn't
        # hear as the text is made again, and the best one is kept.
        verified = synthesize_verified(engine, verifier, row.character, row.language,
                                       row.text, line, settings.text, settings.verify,
                                       spoken=say)  # fmt: skip
        engine.clear_cache()
        result = verified.result
        audio, rate, how = result.audio, result.sample_rate, "spoken as"
        pace = line_pace(audio, rate, say, row.language, line.pace, line.max_rate)
    heard, passed = "", None
    if recording is None:
        if verified.verification is not None:
            heard, passed = verified.verification.heard, verified.verification.passed
    elif verifier is not None:
        check = verify_audio(verifier, audio, rate, row.language, row.text, settings.verify)
        heard, passed = check.heard, check.passed
    dst = plan.job_dir / "_takes" / f"{row.file_stem}_{uuid.uuid4().hex[:6]}"
    audio = with_sound(row, audio, rate, ffmpeg)
    path = export(audio, rate, dst, ExportOptions(row.fmt, row.channels, pace), settings.audio,
                  ffmpeg=ffmpeg)  # fmt: skip
    return Take(Path(path), how, spoken.strip(), heard, passed)


APPROVED = "ok: approved by you"


def approve_line(plan: BatchPlan, row: PlannedRow) -> None:
    """The user listened to a flagged line and keeps it as it is."""
    if not plan.is_done(row):
        raise SynthesisError("this line has no finished audio yet")
    plan.frame.at[row.index, "check"] = APPROVED
    write_progress(plan.frame, plan.progress_path)


def accept_take(plan: BatchPlan, row: PlannedRow, take: Take, export_folder: Path | None = None):
    """Use a take as the line's audio: replace the file, record it in the progress sheet
    (status done, check 'fixed: …', spoken_as) and copy it to the export folder."""
    dst = plan.audio_path(row)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(take.path, tmp)
    tmp.replace(dst)
    plan.frame.at[row.index, "status"] = DONE
    plan.frame.at[row.index, "file"] = dst.name
    plan.frame.at[row.index, "check"] = f"fixed: {take.how}"
    plan.frame.at[row.index, "heard"] = take.heard
    plan.frame.at[row.index, "spoken_as"] = take.spoken
    write_progress(plan.frame, plan.progress_path)
    if export_folder is not None:
        copy_into(dst, export_folder)
        if plan.progress_path.exists():
            copy_into(plan.progress_path, export_folder, updated_sheet_name(plan))
    return dst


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
