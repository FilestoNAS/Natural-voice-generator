import subprocess

import pytest
from test_batch import engine, fake_export, sheet  # noqa: F401 - fixtures

from nvg.batch import copy_results, plan_batch, run_batch
from nvg.export_folder import ExportFolderError, pick_folder, resolve_export_folder


def test_empty_folder_means_download_only():
    assert resolve_export_folder("") is None
    assert resolve_export_folder("   ") is None
    assert resolve_export_folder(None) is None


def test_missing_folders_are_created_and_quotes_stripped(tmp_path):
    target = tmp_path / "Audio" / "Lolo EN"
    assert resolve_export_folder(f'  "{target}"  ') == target
    assert target.is_dir()


def test_relative_path_and_file_are_refused(tmp_path):
    with pytest.raises(ExportFolderError, match="full folder path"):
        resolve_export_folder("Audio")
    a_file = tmp_path / "notes.txt"
    a_file.write_text("x")
    with pytest.raises(ExportFolderError, match="not a folder"):
        resolve_export_folder(str(a_file))


def test_batch_copies_finished_files_and_sheet(sheet, bank, settings, engine, tmp_path):  # noqa: F811
    target = tmp_path / "export"
    target.mkdir()
    plan = plan_batch(sheet, bank, settings)
    list(run_batch(plan, engine, settings, export=fake_export, export_folder=target))
    done = [plan.audio_path(r).name for r in plan.rows if plan.is_done(r)]
    assert done and all((target / name).exists() for name in done)

    copied, failed = copy_results(plan, target)
    assert failed == []
    assert copied == 1  # only the updated sheet was new
    assert (target / "lines_updated.xlsx").exists()
    assert copy_results(plan, target) == (0, [])  # nothing changed, nothing copied


class _Result:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout = returncode, stdout


def test_pick_folder(monkeypatch, tmp_path):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return _Result(stdout=str(tmp_path / "New folder"))

    monkeypatch.setattr(subprocess, "run", run)
    assert pick_folder(str(tmp_path)) == str(tmp_path / "New folder")
    assert calls[0][-1] == str(tmp_path)  # dialog starts in the current folder

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: _Result(stdout=""))
    assert pick_folder("") is None  # cancelled

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: _Result(returncode=1))
    with pytest.raises(ExportFolderError, match="Type or paste"):
        pick_folder("")


def test_show_in_folder_selects_file_on_windows(monkeypatch, tmp_path):
    import sys

    from nvg.export_folder import show_in_folder

    calls = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    tmp_path = tmp_path / "Natural Voice Generator"  # spaces broke Explorer before
    tmp_path.mkdir()
    audio = tmp_path / "fr-FR_6392_lolo_fr.ogg"
    audio.write_bytes(b"x")
    show_in_folder(audio)
    assert calls[-1] == f'explorer /select,"{audio}"'
    show_in_folder(tmp_path / "not_made_yet.ogg")  # no file yet: open its folder
    assert calls[-1] == f'explorer "{tmp_path}"'
    with pytest.raises(ExportFolderError):
        show_in_folder(tmp_path / "missing" / "x.ogg")
