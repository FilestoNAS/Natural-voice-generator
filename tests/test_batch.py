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
