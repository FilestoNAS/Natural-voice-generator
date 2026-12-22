"""UI tests: build the app and drive the handlers with the fake engine (no browser)."""

import pandas as pd
import pytest

gr = pytest.importorskip("gradio")

from conftest import needs_ffmpeg  # noqa: E402

from nvg.engines.fake_engine import FakeEngine  # noqa: E402
from nvg.ui import html  # noqa: E402
from nvg.ui.app import build_app, launch_kwargs  # noqa: E402
from nvg.ui.batch_tab import load_sheet, run_sheet  # noqa: E402
from nvg.ui.context import AppContext  # noqa: E402
from nvg.ui.studio_tab import voice_choices  # noqa: E402


@pytest.fixture
def ctx(settings, bank):
    engine = FakeEngine()
    engine.load()
    return AppContext.create(settings, engine, "fake engine selected")


def test_build_app(ctx):
    demo = build_app(ctx)
    assert isinstance(demo, gr.Blocks)
    kwargs = launch_kwargs(ctx)
    assert kwargs["css"] and kwargs["theme"] is not None and kwargs["head"]


def test_voice_choices_filter_and_search(ctx):
    assert len(voice_choices(ctx.bank)) == 5
    assert [v for _, v in voice_choices(ctx.bank, "animation")] == ["bubbles_the_fox"]
    assert [v for _, v in voice_choices(ctx.bank, "all", "jack")] == ["captain_jack"]
    assert voice_choices(ctx.bank, "all", "zzz") == []


def test_html_escapes_user_text(ctx):
    c = ctx.bank.characters["tim"]
    c.display_name = "<script>x</script>"
    assert "<script>" not in html.character_panel(c, None, "nl")
    assert "&lt;script&gt;" in html.character_panel(c, None, "nl")


def test_banners(ctx):
    assert "Test engine" in html.banners(ctx)
    ctx.ffmpeg = None
    assert "FFmpeg was not found" in html.banners(ctx)


def test_format_eta():
    assert html.format_eta(5) == "5 s"
    assert html.format_eta(125) == "2 min"
    assert html.format_eta(3 * 3600 + 600) == "3 h 10 min"


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "lines.xlsx"
    pd.DataFrame(
        [
            {"id": "1", "character": "tim", "language": "nl", "text": "Hoi!"},
            {"id": "2", "character": "ghost", "language": "en", "text": "Boo"},
        ]
    ).to_excel(path, index=False)
    return path


def test_load_sheet_summary(ctx, sheet):
    out = load_sheet(ctx, str(sheet))
    assert out[0] == str(sheet)
    assert "<b>2</b><span>rows" in out[1]
    assert "unknown character" in out[2]
    assert load_sheet(ctx, None)[0] is None


@needs_ffmpeg
def test_run_sheet_streams_progress(ctx, sheet):
    updates = list(run_sheet(ctx, str(sheet)))
    assert len(updates) == 4  # start + 2 rows + finished
    assert all(len(u) == 8 for u in updates)
    assert "Finished" in updates[-1][2]
    assert "<b>1</b><span>already done" in updates[-1][7]


def test_clip_length_hint(tmp_path):
    from conftest import write_wav

    from nvg.ui import html
    from nvg.voicebank import clip_seconds

    assert "too short" in html.clip_length(2.0)
    assert "✓" in html.clip_length(7.5)
    assert "first 10 s" in html.clip_length(31.0) and "31.0 s" in html.clip_length(31.0)
    assert html.clip_length(None) == ""
    wav = tmp_path / "clip.wav"
    write_wav(wav, seconds=4.0)
    assert abs(clip_seconds(wav) - 4.0) < 0.05


def test_flagged_queue_header():
    from nvg.ui import html

    line = html.queue_line(2, 5, "nl_010", "Bij welk feest zoek je paaseieren?", "Pasajeren")
    assert "Flagged line 2 of 5" in line and "paaseieren" in line and "Pasajeren" in line
    assert "All 5 flagged lines" in html.queue_done(5)


def test_version_is_shown_in_header():
    from nvg import __version__
    from nvg.version import app_version

    assert app_version().startswith(f"v{__version__}")
