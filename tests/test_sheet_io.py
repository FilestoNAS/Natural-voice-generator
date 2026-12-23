import pandas as pd
import pytest

from nvg.sheet_io import SheetError, read_sheet, write_progress

ROWS = [
    {"id": "a1", "character": "tim", "language": "nl", "text": "Hoi!", "format": "wav"},
    {"id": "", "character": "", "language": "", "text": "", "format": ""},
    {"id": "a2", "character": "lily", "language": "fr", "text": "Ça va ?", "format": "mp3"},
]


@pytest.mark.parametrize("ext", [".xlsx", ".xlsm", ".ods"])
def test_read_excel_formats(tmp_path, ext):
    path = tmp_path / f"lines{ext}"
    engine = "odf" if ext == ".ods" else "openpyxl"
    pd.DataFrame(ROWS).to_excel(path, index=False, engine=engine)
    frame = read_sheet(path)
    assert list(frame["id"]) == ["a1", "a2"]  # empty row dropped
    assert list(frame["_row"]) == [2, 4]  # Excel row numbers kept
    assert {"channels", "emotion", "status"} <= set(frame.columns)


@pytest.mark.parametrize(("sep", "encoding"), [(",", "utf-8"), (";", "cp1252")])
def test_read_csv_separators_and_encodings(tmp_path, sep, encoding):
    path = tmp_path / "lines.csv"
    pd.DataFrame(ROWS).to_csv(path, index=False, sep=sep, encoding=encoding)
    frame = read_sheet(path)
    assert list(frame["text"]) == ["Hoi!", "Ça va ?"]


def test_header_aliases_and_case(tmp_path):
    path = tmp_path / "nl.xlsx"
    pd.DataFrame([{"ID": "1", "Personage": "tim", "Taal": "nl", "Tekst": "Hallo"}]).to_excel(
        path, index=False
    )
    frame = read_sheet(path)
    assert frame.loc[0, "character"] == "tim" and frame.loc[0, "text"] == "Hallo"


def test_prefers_voicelines_sheet(tmp_path):
    path = tmp_path / "multi.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([{"notes": "x"}]).to_excel(w, sheet_name="Info", index=False)
        pd.DataFrame(ROWS[:1]).to_excel(w, sheet_name="Voicelines", index=False)
    assert read_sheet(path).loc[0, "id"] == "a1"


def test_errors(tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    with pytest.raises(SheetError, match="unsupported file type"):
        read_sheet(bad)
    missing = tmp_path / "m.xlsx"
    pd.DataFrame([{"id": "1", "text": "hi"}]).to_excel(missing, index=False)
    with pytest.raises(SheetError, match="missing column"):
        read_sheet(missing)
    corrupt = tmp_path / "c.xlsx"
    corrupt.write_bytes(b"not a zip")
    with pytest.raises(SheetError, match="could not open"):
        read_sheet(corrupt)


def test_write_progress_roundtrip(tmp_path):
    src = tmp_path / "in.xlsx"
    pd.DataFrame(ROWS).to_excel(src, index=False)
    frame = read_sheet(src)
    frame["status"] = ["done", "error: x"]
    dst = tmp_path / "job" / "progress.xlsx"
    write_progress(frame, dst)
    back = read_sheet(dst)
    assert list(back["status"]) == ["done", "error: x"]
    assert "_row" not in pd.read_excel(dst).columns
    assert not list(dst.parent.glob(".progress_*"))  # no temp files left


def test_progress_write_retries_while_the_file_is_held(tmp_path, monkeypatch):
    import os

    import pandas as pd

    from nvg import sheet_io

    dst = tmp_path / "p.csv"
    calls = []
    real = os.replace

    def flaky(src, target):
        calls.append(1)
        if len(calls) < 3:  # Windows: a reader still has the file open
            raise PermissionError(13, "in use")
        return real(src, target)

    monkeypatch.setattr(sheet_io.os, "replace", flaky)
    frame = pd.DataFrame(
        {"id": ["1"], "character": ["tim"], "language": ["nl"], "text": ["Dag."],
         "status": ["done"]}
    )  # fmt: skip
    sheet_io.write_progress(frame, dst)
    assert len(calls) == 3
    assert sheet_io.read_progress(dst).loc[0, "status"] == "done"


def test_progress_write_gives_a_clear_error_when_the_file_stays_locked(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    from nvg import sheet_io

    def locked(src, target):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(sheet_io.os, "replace", locked)
    monkeypatch.setattr(sheet_io, "_RETRY_SECONDS", 0.2)
    with pytest.raises(PermissionError, match="open in Excel"):
        sheet_io.write_progress(pd.DataFrame({"id": ["1"]}), tmp_path / "p.csv")
    assert not list(tmp_path.glob(".progress_*"))


def test_snapshot_follows_edits_of_the_original(tmp_path):
    import pytest

    from nvg.sheet_io import SheetError, read_sheet, snapshot_sheet

    original = tmp_path / "pc" / "Stem.csv"
    original.parent.mkdir()
    original.write_text("id,character,language,text\n1,tim,nl,Dag.\n")
    out = tmp_path / "output"
    first = snapshot_sheet(original, out)
    assert first.name == "Stem.csv" and first != original
    assert snapshot_sheet(original, out) == first  # same content, same copy
    original.write_text("id,character,language,text\n1,tim,nl,Dag.\n2,tim,nl,Hoi.\n")
    second = snapshot_sheet(original, out)
    assert second != first and len(read_sheet(second)) == 2
    assert len(read_sheet(first)) == 1  # the earlier copy is untouched
    with pytest.raises(SheetError, match="file not found"):
        snapshot_sheet(tmp_path / "nope.xlsx", out)
    (tmp_path / "x.txt").write_text("a")
    with pytest.raises(SheetError, match="unsupported"):
        snapshot_sheet(tmp_path / "x.txt", out)
