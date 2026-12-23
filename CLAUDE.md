# CLAUDE.md: Natural Voice Generator

## What this app does

A free, local Gradio web app that turns a spreadsheet of voicelines into
realistic character audio in Dutch (`nl`), French (`fr`) and English (`en`).
Each character is a cloned voice from a 5–10 s reference clip in `voices/`.
Output: WAV/MP3/OGG, true mono or stereo, 44.1 kHz, -16 LUFS.

Full design: `docs/DESIGN.md`. Read it before changing behavior; update it in
the same PR when behavior changes.

## Status

- Step 1 (done): design, skeleton, sample sheet script.
- Step 2 (done): core engine (`nvg/` minus `nvg/ui/`) with tests, `check_setup.py`.
- Step 3 (done): Gradio UI (`nvg/ui/`, `app.py`), Windows `.bat` installer/launcher.
- Step 4: first run on the owner's Windows PC with a real GPU.

## Stack

- Python 3.11 (Chatterbox is tested on 3.11; don't use 3.12+ features).
- Engines: `chatterbox-tts` (`ChatterboxMultilingualTTS`, CUDA) and
  `pocket-tts` (CPU fallback). `FakeEngine` for tests.
- Gradio (version pinned by chatterbox-tts, currently 6.x).
- pandas + openpyxl / xlrd / odfpy for sheets.
- FFmpeg through `subprocess` with an argument list. Never `shell=True`.
- Owner's GPU: RTX 5070 Ti 16 GB (Blackwell, sm_120) → PyTorch 2.7.1 + CUDA 12.8.
  chatterbox-tts pins torch 2.6 (no Blackwell support), so it is installed with
  `--no-deps` and its dependencies live in `requirements.txt` (numpy raised to 2.x
  because pocket-tts needs it). Installed from a pinned GitHub commit: PyPI 0.1.7 has no
  `t3_model` argument (V2 only). `ChatterboxEngine` passes `t3_model` only if supported.
- Owner runs Windows. Use `pathlib`, no hard-coded `/` paths, no POSIX-only calls.

## Key paths

| Path | Purpose |
|---|---|
| `app.py` | Entry point. `python app.py [--engine auto|chatterbox|pocket|fake] [--config F]` |
| `install_windows.bat`, `start_windows.bat` | Owner's double-click install and start (CRLF) |
| `config/settings.toml` | Engine, chunking, loudness, ffmpeg path, port |
| `nvg/engines/base.py` | `TTSEngine` protocol, `GenerationRequest` |
| `nvg/engines/factory.py` | Engine selection (`auto` → CUDA ? Chatterbox : Pocket) |
| `nvg/voicebank.py` | Loads `voices/<category>/<id>/profile.json` |
| `nvg/languages.py` | `normalize_language()` → nl/fr/en |
| `nvg/emotions.py` | Emotion presets + accent rule |
| `nvg/synthesis.py` | One line → audio: chunking, `ENGINE_LOCK`, OOM retry; `synthesize_verified()` retries until Whisper hears the right words |
| `nvg/verify.py` | Whisper pronunciation check: `judge()` (WER; ≤3 words must match exactly), `WhisperVerifier`, `FakeVerifier` |
| `nvg/text.py` | Cleaning and sentence chunking |
| `nvg/pacing.py` | Speaking speed (syllables/s) and auto slow-down to the voice's `max_rate` |
| `nvg/audio_export.py` | FFmpeg loudnorm/resample/channels/format/tempo |
| `nvg/sheet_io.py` | Read xlsx/xlsm/xls/csv/ods; atomic progress writes |
| `nvg/batch.py` | Row loop with skip/resume and per-row status; `copy_results()` to the export folder; `make_take()`/`accept_take()` for Fix pronunciation |
| `nvg/sounds.py` | Own sound files (`sounds/`) for the sheet's `sound` column: `SoundLibrary.find()` |
| `nvg/mic.py` | Record from the PC's own microphones (sounddevice): `list_inputs()`, `Recorder` |
| `nvg/export_folder.py` | Export folder: validate/create, copy, native folder dialog (Tk in a child process) |
| `nvg/ui/app.py` | Builds the Blocks app; `launch_kwargs()` (Gradio 6: theme/css/head go to `launch()`) |
| `nvg/ui/context.py` | `AppContext`: settings, engine, voice bank, ffmpeg; `reload()` |
| `nvg/ui/html.py` | Escaped HTML fragments (header, banners, cards, stats, progress) |
| `nvg/ui/folder.py` | Export folder field + Browse button, remembered per tab |
| `nvg/ui/theme.py` | All UI styling (theme + CSS) |
| `nvg/ui/studio_tab.py`, `nvg/ui/batch_tab.py` | The two tabs |
| `voices/` | Voice bank; `profile.example.json` is the canonical profile |
| `create_sample_excel.py` | Writes `samples/voicelines_sample.xlsx` |
| `check_setup.py` | OK/WARN/FAIL report: Python, PyTorch, GPU, packages, FFmpeg, voices |
| `tests/` | pytest, no GPU required |

## Commands

```bash
# Setup (Windows, from the repo root)
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-dev.txt
pip install --no-deps "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217"
python check_setup.py

# Run
python app.py                     # opens http://127.0.0.1:7860
python app.py --engine fake       # UI work without a GPU
python app.py --config /tmp/demo/config/settings.toml   # separate voices/output dirs

# Checks (all must pass before a PR)
ruff check .
ruff format --check .
pytest
python create_sample_excel.py
```

## Conventions

- Layers: `nvg/ui/` may import from `nvg/`; nothing in `nvg/` outside `ui/`
  imports Gradio. Engines don't know about spreadsheets; `batch.py` doesn't
  know about Gradio.
- Engines return mono float32 numpy audio at their own sample rate. Only
  `audio_export.py` resamples, normalizes, sets channels and encodes.
- Settings precedence per row: profile → emotion preset → UI overrides →
  accent rule (row language ≠ `native_language` ⇒ `cfg_weight = 0.0`).
  Clamp to the ranges in DESIGN.md section 3.
- Row status strings: `done`, `skipped: <reason>`, `error: <reason>`.
  Lowercase, short, user-readable.
- Output file name: `<id>_<character>_<language>.<format>`, sanitized for
  Windows.
- Progress sheet is saved after **every** row via temp file + rename.
- All GPU work goes through the engine lock, inside `torch.inference_mode()`,
  with `torch.cuda.empty_cache()` after each batch row.
- Errors in one row never stop the batch; they go in that row's status.
- Whisper check results go in the sheet's `check` (`ok`, `ok after N tries`,
  `listen: best of N`, `listen: too long, best of N`, `fixed: spoken as` / `fixed: own recording` after a hand
  fix, or `ok: approved by you` when the user keeps a flagged line) and `heard` columns, never in `status`.
- `spoken_as` (optional column) is what the engine reads; `text` is what Whisper
  checks against and what names the file.
- Bump `__version__` in `nvg/__init__.py` (and `pyproject.toml`) in every PR: minor =
  PR number (PR 19 → 0.19.0). The header shows it with the git commit (`nvg/version.py`).
- Type hints on public functions; dataclasses for settings and requests.
- Tests use `FakeEngine` and `tmp_path`. FFmpeg tests are skipped with
  `pytest.mark.skipif` when `ffmpeg` isn't on PATH.

## Canonical examples

Profile (`voices/profile.example.json`):

```json
{"display_name": "Bubbles the Fox", "category": "animation", "native_language": "en",
 "exaggeration": 0.7, "cfg_weight": 0.3, "pace": 1.0, "temperature": 0.8}
```

FFmpeg call shape (second loudnorm pass):

```python
cmd = [
    ffmpeg,
    "-y",
    "-i",
    str(src),
    "-af",
    f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=...:linear=true,aresample=44100",
    "-ac",
    "1",
    "-c:a",
    "libmp3lame",
    "-q:a",
    "2",
    str(dst),
]
subprocess.run(cmd, check=True, capture_output=True)
```

## Do not

- Do not add paid or online TTS APIs (ElevenLabs etc.) unless the owner asks.
- Do not commit reference recordings or generated audio (`voices/**/*.wav`,
  `output/` are git-ignored; keep it that way).
- Do not use `shell=True`, `os.system`, or pydub for FFmpeg.
- Do not load the TTS model more than once per process, or per request.
- Do not write to the user's uploaded spreadsheet in place.
- Do not import `torch` at module top level in files the tests import without
  a GPU path; import it inside the engine that needs it.
- Do not change Gradio/transformers versions pinned by chatterbox-tts, and do not
  install chatterbox-tts without `--no-deps` (it would downgrade torch to 2.6).
- Do not put styling in tab files; it belongs in `nvg/ui/theme.py`.
- Do not hide a component with `gr.update(visible=False)` and expect a later
  `visible=True` update to show it again: in Gradio 6.8 it stays hidden. Use
  `interactive=False`, empty values, or start hidden and only ever show.
- Do not load fonts or scripts from online CDNs in the UI (the app must work offline);
  analytics are disabled in `app.py`.
