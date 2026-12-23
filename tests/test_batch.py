import shutil
import threading
import zipfile

import pandas as pd
import pytest
from conftest import needs_ffmpeg

from nvg.batch import build_zip, plan_batch, run_batch, safe_filename
from nvg.engines.fake_engine import FakeEngine
from nvg.sheet_io import read_sheet


def fake_export(audio, sr, dst, options, settings, ffmpeg=None):
    dst = dst.with_suffix(f".{options.fmt}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b"fake audio")
    return dst


@pytest.fixture
def engine():
    e = FakeEngine()
    e.load()
    return e


@pytest.fixture
def sheet(tmp_path):
    rows = [
        ("en_001", "tim", "nl", "Hoi! Ik ben Tim.", "wav", "mono", "excited"),
        ("en_002", "Lily", "FR", "Bonjour !", "mp3", "stereo", "sad"),
        ("en_003", "nobody", "en", "Who am I?", "wav", "mono", ""),
        ("en_004", "emma", "de", "Hallo", "wav", "mono", ""),
        ("en_005", "emma", "nl", "", "wav", "mono", ""),
        ("en_001", "tim", "nl", "Duplicate id.", "ogg", "2", "sarcastic"),
    ]
    cols = ["id", "character", "language", "text", "format", "channels", "emotion"]
    path = tmp_path / "lines.xlsx"
    pd.DataFrame(rows, columns=cols).to_excel(path, index=False)
    return path


def test_safe_filename():
    assert safe_filename('a/b:c*?"<>|d') == "a_b_c______d"
    assert safe_filename("CON") == "_CON"
    assert safe_filename("  hello world. ") == "hello_world"


def test_plan_validates_rows(sheet, bank, settings):
    plan = plan_batch(sheet, bank, settings)
    by_row = {r.row: r for r in plan.rows}
    assert by_row[2].error is None and by_row[2].character.id == "tim"
    assert by_row[3].character.id == "lily" and by_row[3].language == "fr"
    assert "unknown character" in by_row[4].error
    assert "unsupported language" in by_row[5].error
    assert by_row[6].skip == "empty text"
    assert by_row[7].file_stem.endswith("_2") and by_row[7].channels == "stereo"
    assert any("sarcastic" in w for w in by_row[7].warnings)
    s = plan.summary()
    assert s == {"rows": 6, "already_done": 0, "errors": 2, "skipped": 1, "to_generate": 3}
    assert any("row 4" in p for p in plan.problems())


def test_run_writes_status_after_each_row_and_resumes(sheet, bank, settings, engine):
    plan = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan, engine, settings, export=fake_export))
    assert [e.status.split(":")[0] for e in events] == [
        "done", "done", "error", "error", "skipped", "done",
    ]  # fmt: skip
    progress = read_sheet(plan.progress_path)
    assert list(progress["status"])[:2] == ["done", "done"]
    assert progress.loc[0, "file"] == "en_001_tim_nl.wav"
    assert len(engine.requests) == 3

    # Second run of the same file: done rows are skipped, failed rows retried.
    engine.requests.clear()
    plan2 = plan_batch(sheet, bank, settings)
    assert plan2.job_dir == plan.job_dir
    assert plan2.summary()["already_done"] == 3
    events2 = list(run_batch(plan2, engine, settings, export=fake_export))
    assert [e.status for e in events2].count("already done") == 3
    assert engine.requests == []


def test_done_row_with_missing_file_is_regenerated(sheet, bank, settings, engine):
    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    plan.audio_path(plan.rows[0]).unlink()
    engine.requests.clear()
    plan2 = plan_batch(sheet, bank, settings)
    list(run_batch(plan2, engine, settings, export=fake_export))
    assert len(engine.requests) == 1


def test_stop_saves_progress(sheet, bank, settings, engine):
    stop = threading.Event()
    plan = plan_batch(sheet, bank, settings)
    seen = []
    for event in run_batch(plan, engine, settings, stop=stop, export=fake_export):
        seen.append(event)
        stop.set()
    assert len(seen) == 1
    assert read_sheet(plan.progress_path).loc[0, "status"] == "done"


def test_engine_crash_marks_row_and_continues(sheet, bank, settings, engine):
    calls = {"n": 0}
    original = engine.generate

    def flaky(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return original(request)

    engine.generate = flaky
    plan = plan_batch(sheet, bank, settings)
    statuses = [e.status for e in run_batch(plan, engine, settings, export=fake_export)]
    assert statuses[0].startswith("error: generation failed: boom")
    assert statuses[1] == "done"


def test_zip_contains_audio_and_sheet(sheet, bank, settings, engine):
    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    with zipfile.ZipFile(build_zip(plan)) as zf:
        names = set(zf.namelist())
    assert "audio/en_001_tim_nl.wav" in names
    assert "audio/en_001_tim_nl_2.ogg" in names
    assert "lines_updated.xlsx" in names


@needs_ffmpeg
def test_end_to_end_with_real_ffmpeg(sheet, bank, settings, engine):
    plan = plan_batch(sheet, bank, settings)
    statuses = [e.status for e in run_batch(plan, engine, settings)]
    assert statuses.count("done") == 3
    assert plan.audio_path(plan.rows[1]).suffix == ".mp3"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_fix_a_line_with_spoken_as_and_accept(sheet, bank, settings, engine, tmp_path):
    from nvg.batch import accept_take, make_take
    from nvg.verify import FakeVerifier

    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    row = plan.rows[0]
    engine.requests.clear()
    heard = FakeVerifier(default="Hoi ik ben Tim")
    take = make_take(
        plan, row, engine, settings, spoken="Hoi! Ik ben Tiem.", verifier=heard, export=fake_export
    )
    assert engine.requests[0].text == "Hoi! Ik ben Tiem."
    assert take.passed is True and take.how == "spoken as" and take.path.exists()
    assert "_takes" in take.path.parts
    # Nothing changes before the take is accepted.
    assert plan.audio_path(row).read_bytes() == b"fake audio"
    assert (
        "spoken_as" not in read_sheet(plan.progress_path).columns
        or not read_sheet(plan.progress_path).loc[0, "spoken_as"]
    )

    take.path.write_bytes(b"new take")
    folder = tmp_path / "export"
    folder.mkdir()
    accept_take(plan, row, take, export_folder=folder)
    assert plan.audio_path(row).read_bytes() == b"new take"
    assert (folder / plan.audio_path(row).name).read_bytes() == b"new take"
    progress = read_sheet(plan.progress_path)
    assert progress.loc[0, "check"] == "fixed: spoken as"
    assert progress.loc[0, "spoken_as"] == "Hoi! Ik ben Tiem."

    # Loading the same sheet again remembers the fix; the next run uses the respelling.
    plan2 = plan_batch(sheet, bank, settings)
    assert plan2.rows[0].spoken == "Hoi! Ik ben Tiem."
    assert plan2.frame.loc[0, "check"] == "fixed: spoken as"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_fix_a_line_with_own_recording(sheet, bank, settings, engine, tmp_path):
    from conftest import write_wav

    from nvg.batch import make_take

    plan = plan_batch(sheet, bank, settings)
    rec = write_wav(tmp_path / "me.wav", seconds=1.5, sr=16000)
    take = make_take(plan, plan.rows[0], engine, settings, recording=rec, export=fake_export)
    assert take.how == "own recording" and take.spoken == "" and take.passed is None
    assert engine.requests == []  # no text-to-speech: voice conversion only


def test_spoken_as_is_used_for_generation(tmp_path, bank, settings, engine):
    path = tmp_path / "s.csv"
    path.write_text("id,character,language,text,spoken_as\n1,tim,nl,paaseieren,paas-eieren\n")
    plan = plan_batch(path, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    assert engine.requests[0].text == "paas-eieren"


def test_flagged_rows_are_lines_whisper_could_not_confirm(sheet, bank, settings, engine):
    from nvg.batch import flagged_rows
    from nvg.sheet_io import write_progress

    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    plan.frame.loc[0, "check"] = "listen: best of 4"
    plan.frame.loc[1, "check"] = "ok"
    plan.frame.loc[2, "check"] = "listen: best of 4"  # error row: no audio, not flagged
    write_progress(plan.frame, plan.progress_path)
    again = plan_batch(sheet, bank, settings)
    assert [r.row for r in flagged_rows(again)] == [2]


def test_from_sheet_finds_lines_rendered_in_another_format(sheet, bank, settings, engine):
    from nvg.batch import flagged_rows
    from nvg.sheet_io import write_progress

    plan = plan_batch(sheet, bank, settings, fmt="ogg")
    list(run_batch(plan, engine, settings, export=fake_export))
    plan.frame.loc[0, "check"] = "listen: best of 4"
    write_progress(plan.frame, plan.progress_path)

    again = plan_batch(sheet, bank, settings)  # "From sheet": the sheet says wav/mp3
    first = again.rows[0]
    assert first.fmt == "ogg" and again.audio_path(first).name == "en_001_tim_nl.ogg"
    assert again.is_done(first)
    assert [r.row for r in flagged_rows(again)] == [2]


def test_approving_a_flagged_line_unflags_it(sheet, bank, settings, engine):
    from nvg.batch import APPROVED, approve_line, flagged_rows
    from nvg.sheet_io import write_progress

    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    plan.frame.loc[0, "check"] = "listen: best of 4"
    write_progress(plan.frame, plan.progress_path)
    again = plan_batch(sheet, bank, settings)
    approve_line(again, again.rows[0])
    final = plan_batch(sheet, bank, settings)
    assert final.frame.loc[0, "check"] == APPROVED
    assert flagged_rows(final) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_text_take_uses_the_variation_setting(sheet, bank, settings, engine):
    from nvg.batch import make_take

    plan = plan_batch(sheet, bank, settings)
    make_take(plan, plan.rows[0], engine, settings, spoken="Hoi", temperature=0.5,
              export=fake_export)  # fmt: skip
    assert engine.requests[-1].temperature == 0.5
    assert engine.requests[-1].reference_audio == plan.rows[0].character.reference_audio


def test_edited_sheet_reuses_lines_from_earlier_run(tmp_path, bank, settings, engine):
    cols = "id,character,language,text\n"
    first = tmp_path / "lines.csv"
    first.write_text(cols + "1,tim,nl,Hallo.\n2,tim,nl,Dag.\n3,tim,nl,Tot straks.\n")
    plan = plan_batch(first, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    assert len(engine.requests) == 3

    # Edited sheet: row 2's text changed, row 4 added, a duplicate row removed nothing else.
    first.write_text(cols + "1,tim,nl,Hallo.\n2,tim,nl,Goeiedag.\n3,tim,nl,Tot straks.\n"
                     "4,tim,nl,Nieuw.\n")  # fmt: skip
    engine.requests.clear()
    plan2 = plan_batch(first, bank, settings)
    assert plan2.job_dir != plan.job_dir
    events = list(run_batch(plan2, engine, settings, export=fake_export))
    assert [e.status for e in events] == ["reused", "done", "reused", "done"]
    assert [r.text for r in engine.requests] == ["Goeiedag.", "Nieuw."]
    assert all(plan2.is_done(r) for r in plan2.rows)


def test_no_reuse_after_the_voice_clip_changed(tmp_path, bank, settings, engine):
    import os

    sheet = tmp_path / "lines.csv"
    sheet.write_text("id,character,language,text\n1,tim,nl,Hallo.\n")
    list(run_batch(plan_batch(sheet, bank, settings), engine, settings, export=fake_export))
    ref = bank.characters["tim"].reference_audio
    future = ref.stat().st_mtime + 3600
    os.utime(ref, (future, future))  # the user recorded a new reference clip
    sheet.write_text("id,character,language,text\n1,tim,nl,Hallo.\n2,tim,nl,Dag.\n")
    engine.requests.clear()
    events = list(run_batch(plan_batch(sheet, bank, settings), engine, settings,
                            export=fake_export))  # fmt: skip
    assert [e.status for e in events] == ["done", "done"]


def test_reusable_count_before_starting(tmp_path, bank, settings, engine):
    from nvg.batch import earlier_lines, reusable_count

    sheet = tmp_path / "lines.csv"
    sheet.write_text("id,character,language,text\n1,tim,nl,Hallo.\n2,tim,nl,Dag.\n")
    list(run_batch(plan_batch(sheet, bank, settings), engine, settings, export=fake_export))
    sheet.write_text("id,character,language,text\n2,tim,nl,Dag.\n1,tim,nl,Hallo!\n")  # reordered
    plan = plan_batch(sheet, bank, settings)
    assert reusable_count(plan, earlier_lines(settings.output_dir, exclude=plan.job_dir)) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_fixes_made_in_the_app_carry_over_to_an_edited_sheet(tmp_path, bank, settings, engine):
    from nvg.batch import accept_take, make_take

    sheet = tmp_path / "lines.csv"
    sheet.write_text("id,character,language,text\n1,tim,nl,paaseieren\n2,tim,nl,Dag.\n")
    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    take = make_take(plan, plan.rows[0], engine, settings, spoken="paas-eieren",
                     export=fake_export)  # fmt: skip
    take.path.write_bytes(b"fixed take")
    accept_take(plan, plan.rows[0], take)

    sheet.write_text("id,character,language,text,format\n1,tim,nl,paaseieren,\n"
                     "2,tim,nl,Dag.,\n3,tim,nl,Nieuw.,\n")  # fmt: skip
    engine.requests.clear()
    plan2 = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan2, engine, settings, export=fake_export))
    assert [e.status for e in events] == ["reused", "reused", "done"]
    assert plan2.audio_path(plan2.rows[0]).read_bytes() == b"fixed take"
    assert plan2.frame.loc[0, "check"] == "fixed: spoken as"
    assert plan2.frame.loc[0, "spoken_as"] == "paas-eieren"
    assert [r.text for r in engine.requests] == ["Nieuw."]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_a_later_rerun_does_not_hide_a_fix_or_approval(tmp_path, bank, settings, engine):
    import os

    from nvg.batch import APPROVED, accept_take, approve_line, make_take

    sheet = tmp_path / "lines.csv"
    # Run A: line 1 fixed with Spoken as, line 2 approved by hand.
    sheet.write_text("id,character,language,text\n1,tim,nl,paaseieren\n2,tim,nl,Dag.\n")
    plan_a = plan_batch(sheet, bank, settings)
    list(run_batch(plan_a, engine, settings, export=fake_export))
    take = make_take(plan_a, plan_a.rows[0], engine, settings, spoken="paas-eieren",
                     export=fake_export)  # fmt: skip
    take.path.write_bytes(b"fixed take")
    accept_take(plan_a, plan_a.rows[0], take)
    plan_a.audio_path(plan_a.rows[1]).write_bytes(b"approved take")
    approve_line(plan_a, plan_a.rows[1])
    for row in plan_a.rows:  # A's files are older than B's
        os.utime(plan_a.audio_path(row), (1_000_000_000, 1_000_000_000))
    bank_clip = plan_a.rows[0].character.reference_audio
    os.utime(bank_clip, (900_000_000, 900_000_000))

    # Run B: a full re-run of the same lines in another job folder (new, unfixed files).
    sheet.write_text("id,character,language,text,note\n1,tim,nl,paaseieren,b\n2,tim,nl,Dag.,b\n")
    plan_b = plan_batch(sheet, bank, settings)
    for row in plan_b.rows:
        row.status = ""
    plan_b.frame["status"] = ""
    earlier_b = {}
    from nvg import batch as batch_mod

    real = batch_mod.earlier_lines
    batch_mod.earlier_lines = lambda *a, **k: earlier_b  # force B to render
    try:
        list(run_batch(plan_b, engine, settings, export=fake_export))
    finally:
        batch_mod.earlier_lines = real

    # Sheet C: edited again. A's fix and approval must win over B's newer files.
    sheet.write_text("id,character,language,text,note\n1,tim,nl,paaseieren,c\n"
                     "2,tim,nl,Dag.,c\n")  # fmt: skip
    plan_c = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan_c, engine, settings, export=fake_export))
    assert [e.status for e in events] == ["reused", "reused"]
    assert plan_c.audio_path(plan_c.rows[0]).read_bytes() == b"fixed take"
    assert plan_c.audio_path(plan_c.rows[1]).read_bytes() == b"approved take"
    assert plan_c.frame.loc[0, "check"] == "fixed: spoken as"
    assert plan_c.frame.loc[1, "check"] == APPROVED


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_a_locked_progress_sheet_does_not_stop_the_batch(sheet, bank, settings, engine,
                                                         monkeypatch):  # fmt: skip
    from nvg import batch as batch_mod

    real = batch_mod.write_progress
    calls = []

    def flaky(frame, dst):
        calls.append(1)
        if len(calls) == 2:  # the save after row 1 fails (file held by another reader)
            raise PermissionError(13, "in use")
        return real(frame, dst)

    monkeypatch.setattr(batch_mod, "write_progress", flaky)
    plan = plan_batch(sheet, bank, settings)
    events = list(run_batch(plan, engine, settings, export=fake_export))
    assert len(events) == len(plan.rows)
    saved = plan_batch(sheet, bank, settings)
    assert all(saved.is_done(r) for r in saved.rows if not r.skip and not r.error)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg on PATH")
def test_take_from_text_retries_until_whisper_hears_the_line(sheet, bank, settings, engine):
    from nvg.batch import make_take
    from nvg.verify import FakeVerifier

    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export))
    row = plan.rows[0]
    verifier = FakeVerifier(["ghost words", "ghost words", row.text])
    engine.requests.clear()
    take = make_take(plan, row, engine, settings, verifier=verifier, export=fake_export)
    assert take.passed is True
    assert len(engine.requests) == 3
