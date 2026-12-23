# Natural Voice Generator: design

Status: steps 1–3 built (design, core engine, UI). Step 4 is the first run on the owner's PC.

## 1. Goal

A free, 100% local web app that turns an Excel sheet of voicelines into
realistic character audio in Dutch (`nl`), French (`fr`) and English (`en`).
Each character is a cloned voice from a short reference recording. Output is
WAV, MP3 or OGG, true mono or stereo, 44.1 kHz, normalized to -16 LUFS.

Decisions taken in planning (2026-12-20):

| Topic | Decision |
|---|---|
| Hosting | Local only. No paid or online APIs (no ElevenLabs). |
| Main engine | Chatterbox Multilingual V3 (`ChatterboxMultilingualTTS`) on an NVIDIA GPU (CUDA). |
| Fallback engine | Pocket TTS (Kyutai), CPU. It supports English, French and Dutch and voice cloning. |
| Python | 3.11 (the version Chatterbox is developed and tested on). |
| OS | Windows first; nothing Windows-only in the code. |
| GPU | Owner has an RTX 5070 Ti 16 GB (Blackwell). Needs PyTorch 2.7+ with CUDA 12.8, so chatterbox-tts is installed with `--no-deps` (it pins torch 2.6). |
| Input files | `.xlsx`, `.xlsm`, `.xls`, `.csv`, `.ods`. |
| UI | Gradio, with a custom modern theme (section 8). |

## 2. Project structure

```
natural-voice-generator/
├── app.py                      # Entry point: python app.py → opens the Gradio UI
├── create_sample_excel.py      # Writes samples/voicelines_sample.xlsx
├── check_setup.py              # Checks Python, PyTorch/GPU, packages, FFmpeg, voice bank
├── config/
│   └── settings.toml           # Engine choice, output folder, chunk size, loudness target
├── nvg/                        # The application package
│   ├── settings.py             # Loads config/settings.toml into a dataclass
│   ├── voicebank.py            # Scans voices/, validates profiles → Character objects
│   ├── engines/
│   │   ├── base.py             # TTSEngine protocol + GenerationRequest/Result
│   │   ├── chatterbox_engine.py
│   │   ├── pocket_engine.py
│   │   ├── fake_engine.py      # Sine-wave engine for tests and for UI work without a GPU
│   │   └── factory.py          # Picks engine: "auto" → Chatterbox if CUDA, else Pocket
│   ├── languages.py            # nl/fr/en normalization
│   ├── synthesis.py            # One line → audio: chunks, engine lock, OOM retry
│   ├── text.py                 # Cleaning + sentence chunking
│   ├── emotions.py             # emotion name → exaggeration/cfg_weight/pace adjustments
│   ├── audio_export.py         # FFmpeg: loudnorm, resample, channels, format, tempo
│   ├── sheet_io.py             # Read any supported sheet format; write progress copy
│   ├── batch.py                # Row loop: validate, skip done, generate, export, save status
│   └── ui/
│       ├── theme.py            # Custom Gradio theme + CSS
│       ├── studio_tab.py       # Tab 1: Voice Studio
│       └── batch_tab.py        # Tab 2: Excel Batch Processor
├── voices/                     # Voice bank (section 3)
├── output/                     # Generated jobs (git-ignored)
├── samples/                    # Sample sheets (git-ignored when generated)
├── tests/                      # pytest; uses fake_engine, no GPU needed
├── docs/DESIGN.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml              # ruff + pytest config
└── CLAUDE.md
```

The UI layer only calls `batch.py`, `voicebank.py` and the engine factory, so
the same core can later get a command-line runner without touching Gradio.

## 3. Voice bank

```
voices/
├── boys/
│   └── tim/
│       ├── reference.wav       # 5–10 s, one speaker, clean, no music
│       └── profile.json
├── girls/
├── men/
├── women/
└── animation/
    └── bubbles_the_fox/
        ├── reference.wav
        └── profile.json
```

The character id is the folder name (lowercase, `a-z0-9_`). The Excel
`character` column matches it case-insensitively, and also matches
`display_name`.

`profile.json`:

```json
{
  "display_name": "Bubbles the Fox",
  "category": "animation",
  "native_language": "en",
  "reference_audio": "reference.wav",
  "exaggeration": 0.7,
  "cfg_weight": 0.3,
  "pace": 1.0,
  "temperature": 0.8,
  "max_rate": 4.5,
  "description": "Bright, bouncy cartoon fox",
  "tags": ["cute", "high-pitched"]
}
```

| Field | Required | Range / default | Notes |
|---|---|---|---|
| `display_name` | no | folder name | Shown in the UI. |
| `category` | no | parent folder | One of boys, girls, men, women, animation. |
| `native_language` | yes | `nl`/`fr`/`en` | Language spoken in `reference.wav`. Drives accent control. |
| `reference_audio` | no | `reference.wav` | Relative to the character folder. |
| `exaggeration` | no | 0.25–2.0, default 0.5 | Chatterbox emotion intensity. |
| `cfg_weight` | no | 0.0–1.0, default 0.5 | Lower = slower, more deliberate; 0 removes accent transfer. |
| `pace` | no | 0.7–1.3, default 1.0 | Applied after generation with FFmpeg `atempo` (keeps pitch). |
| `temperature` | no | 0.05–2.0, default 0.8 | Sampling variety. |
| `max_rate` | no | 3.0–10.0, default 4.5 | Max speaking speed in syllables per second; faster lines are slowed down (section 6). 10 = no limit. |

A profile that fails validation does not crash the app: the character is
listed as unavailable with the reason, shown in the UI.

**Consent.** Only clone voices you own or have written permission to use.
For children's voices that means a parent or guardian's permission. Reference
`.wav` files are git-ignored by default so recordings never land in the repo by
accident.

## 4. Engine abstraction

```python
class TTSEngine(Protocol):
    name: str
    sample_rate: int
    supported_languages: set[str]

    def load(self) -> None: ...  # heavy; called once
    def generate(self, req: GenerationRequest) -> np.ndarray: ...  # mono float32
    def unload(self) -> None: ...


@dataclass
class GenerationRequest:
    text: str  # one chunk, already cleaned
    language: str  # nl / fr / en
    reference_audio: Path
    exaggeration: float
    cfg_weight: float
    temperature: float
```

- **ChatterboxEngine**: `ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")`,
  `generate(text, language_id=..., audio_prompt_path=..., exaggeration=..., cfg_weight=..., temperature=...)`.
- **PocketEngine**: `TTSModel.load_model(...)`, one model per language loaded
  lazily (Pocket picks the language at load time), voice states from
  `get_state_for_audio_prompt(path)` cached per character and exported to
  `.safetensors` next to the reference so later runs load instantly.
  Pocket has no exaggeration/cfg controls; those values are ignored and the UI
  greys out those sliders.
- **Voice conversion** (optional, `supports_conversion = True`): `convert(source_audio,
  reference_audio)` says a recording in the character's voice, keeping its words,
  pronunciation and timing. Chatterbox does this with the S3Gen decoder of the
  already-loaded multilingual model (speech tokens of the recording + the character's
  `conds.gen`), so no second model is loaded; output is watermarked like TTS. Pocket
  has no conversion: the UI disables *New take from my recording*.
- **FakeEngine**: returns a short tone per chunk. Used by tests and by
  `python app.py --engine fake` for UI work on machines without a GPU.
- **factory**: `engine = "auto" | "chatterbox" | "pocket" | "fake"` in
  `settings.toml`. `auto` uses Chatterbox when `torch.cuda.is_available()`,
  otherwise Pocket, and the UI header shows which engine is active.

## 5. Accent control and emotions

Effective settings for one row are built in this order:

1. Character profile defaults.
2. Emotion preset adjustments (from the `emotion` column).
3. UI slider overrides (Voice Studio only).
4. **Accent rule:** if the row language differs from the character's
   `native_language`, set `cfg_weight = 0.0` (as Resemble recommends) so the
   reference accent doesn't carry over. The UI shows a small "accent guard on"
   badge when this fires.

Chatterbox has no emotion parameter, so `emotion` maps to presets:

| emotion | exaggeration | cfg_weight | pace |
|---|---|---|---|
| neutral (default) | ±0 | ±0 | ×1.0 |
| happy | +0.2 | -0.1 | ×1.05 |
| excited | +0.4 | -0.2 | ×1.1 |
| sad | -0.1 | +0.1 | ×0.92 |
| angry | +0.35 | -0.1 | ×1.05 |
| calm | -0.15 | +0.1 | ×0.95 |
| scared | +0.3 | -0.15 | ×1.08 |

Values are clamped to the ranges in section 3. Unknown emotions fall back to
neutral with a warning in the row status. These numbers are starting points
to tune by ear in step 4.

## 6. Text handling and long lines

- Clean: trim, collapse whitespace, normalize quotes and ellipses, drop
  control characters.
- Chunk: split on sentence ends (`.!?…` and `;` as a last resort), pack
  sentences into chunks of at most `max_chunk_chars` (default 250). A single
  sentence longer than that is split at commas, then at words.
- Join chunks with 120 ms of silence, then export once (loudness is measured
  on the whole line, not per chunk).
- Speaking speed (`nvg/pacing.py`): Chatterbox tends to rush longer lines. After
  generation the line's speed is measured as syllables per second of speech
  (vowel groups per word, silent endings dropped for fr/en; speech time = first to
  last sound minus pauses over 0.25 s). Lines under 4 syllables or 0.6 s aren't
  judged. If speed × pace is above the voice's `max_rate`, the export pace is
  lowered to land on it, never below 0.8 × pace or 0.7. FFmpeg `atempo` does the
  slowing, so pitch is unchanged. Emotion presets scale `max_rate` by their pace
  multiplier (excited may go a little faster). Fine-tune has a *Max speaking
  speed* slider; *Save as voice defaults* stores it for the batch. The default 4.5
  comes from the LOLO NL lines (2026-12-22): single words measured 1.8–4.5
  syllables/s, and the lines the owner found too fast 5.1–5.8.

## 7. GPU memory strategy

- Load the model **once** at startup (or on first use) and keep it on CUDA.
- All inference inside `torch.inference_mode()`.
- One generation at a time: a process-wide lock around the engine, and the
  Gradio queue set to `default_concurrency_limit=1`, so Studio previews and
  batch jobs never run on the GPU at the same time.
- Cache voice conditionals per (character, exaggeration) so the reference clip
  isn't re-encoded for every row.
- `torch.cuda.empty_cache()` after every row in batch mode and after a
  failed generation.
- On `torch.cuda.OutOfMemoryError`: empty the cache, halve `max_chunk_chars`
  for that row and retry, down to 80 characters; if it still fails, mark the
  row `error: out of GPU memory` and continue with the next row.

## 8. Modern UI

Gradio with a custom theme so it looks like a modern app rather than a default
form:

- **Theme:** custom `gr.themes.Base` with an indigo/violet accent, neutral slate
  greys, Inter font, rounded 12 px corners, soft shadows. Light and dark mode,
  following the system setting, with a toggle in the header.
- **Layout:** a slim header (app name, active engine and GPU name, VRAM use),
  then two tabs. Wide layout (`fill_width`), content in cards.
- **Voice Studio:** a grid of character cards (name, category icon, language
  flag, tags) with filter chips for Boys / Girls / Men / Women / Animation and
  a search box. Selecting a card opens a side panel with language picker,
  emotion picker, sliders (exaggeration, cfg weight, pace, temperature, max speaking speed) with a
  "reset to profile" button, a text box with a character counter, a big
  Generate button, a waveform player, and quick export buttons
  (WAV/MP3/OGG, mono/stereo). The original reference clip can be played next
  to the result for comparison.
- **Batch tab:** drag-and-drop zone, a validation summary before running
  (rows found, rows already done, errors such as unknown characters with the
  row numbers), Start / Stop buttons, a progress bar with "row 37 of 120 · ETA
  4 min", a live table where each row turns green (done), grey (skipped) or red
  (error), and download buttons for the `.zip` and the updated sheet.
- Small touches: toast notifications instead of error pop-ups, keyboard
  shortcut Ctrl+Enter to generate, remembers last character and language in the
  browser.

Also built: a **New voice** panel (name, category, language, upload or record a
clip, with its length shown under the player and a warning below 3 s or above
10 s, since the model only listens to the first 10 s. Uploads or recordings over
30 s are cut to their first 30 s (`voicebank.shorten_clip`): Gradio draws the waveform
at 20 px/s, so longer clips scroll and hide their end time; it creates the folder, converts the clip to mono WAV cut to 15 s and writes
`profile.json`), **Save as voice defaults** (writes the sliders to `profile.json`),
**Manage voice** (move a voice to another category, or delete it: deleted voices are
moved to `voices/_deleted/` so they can be restored), **Rescan voices**, and a preview that is already loudness-normalized so it sounds
like the export. Download buttons in the batch tab stay visible and are enabled once
results exist.

**Voice ID** box under the character panel: read-only, with a copy button, so the
exact id can be pasted into the sheet's `character` column. In the batch table a
clicked cell can be copied with Ctrl+C (Gradio Dataframe), and its copy button
copies the whole table. Clicking a line fills a box under the table: the line's ID
and file name (copy buttons), a player when the file exists, and *Show in folder*
(`export_folder.show_in_folder`: Explorer with the file selected; the copy in the
export folder when there is one, else the job folder).

**Fix pronunciation** (accordion under the selected line): a *Spoken as* box
(prefilled with the line's `spoken_as` or its text) and a recorder (microphone or
upload; the browser's microphone list picks the external mic). *New take from text*
or *New take from my recording* makes a take in `<job>/_takes/` with
`batch.make_take()`; Whisper (if on) compares it with the original text. A take from
text uses the batch's retries (`synthesize_verified`): up to `max_attempts` tries
until Whisper hears the text and nothing runs away; the best one is shown. Nothing
changes until **✓ Use this take** (`batch.accept_take()`): it replaces the line's
file (and the export-folder copy), sets status `done`, check `fixed: spoken as` or
`fixed: own recording`, and saves `spoken_as`. **↻ Try again** makes another take
the same way. Recordings are decoded by FFmpeg to 16 kHz mono and must be 0.3–30 s.
A microphone recording makes a take as soon as it stops. Text takes use the panel's
*Variation* slider as temperature (default 0.5, steadier than the voice's usual 0.8:
measured on the owner's PC, takes at 0.8 were NONA's voice but sounded different each
time, mostly on very short lines).

**Microphone on this PC** (`nvg/mic.py`): because the app runs on the user's own PC
it can also record straight from the PC's inputs with `sounddevice` (PortAudio), so
no browser microphone permission is needed. `list_inputs()` lists each physical input
once (Windows lists every device per host API: WASAPI is preferred, then MME,
DirectSound; WDM-KS and the "Sound Mapper" entries are skipped), default first.
*🔄 Find mics* lists them again, *⏺ Record* starts, *⏹ Stop + make take* saves a mono
WAV in `output/_recordings/` and makes the take. Without sounddevice or inputs the
dropdown says so and only the browser recorder is used. `start_windows.bat` installs
sounddevice when it is missing; `check_setup.py` lists the microphones.
The browser recorder hides microphones until the site has permission ("No microphone
found"); *🎤 Allow microphone access* asks for it with `getUserMedia`, releases it and
reloads the page.

With *Format = From sheet*, a line already rendered in another format (the progress
sheet's `file` column, e.g. `.ogg` while the sheet says `mp3`) keeps that format, so
it is found, played, flagged and fixed in place (`_use_rendered_format`).

**⚑ Fix all flagged lines, one by one** (above the panel) queues every line whose
`check` is `listen: …` and whose file exists (`batch.flagged_rows()`), opens the panel
on the first, and shows "Flagged line X of N", the text to say and what Whisper heard.
✓ Use this take saves and moves to the next line; **✓ Sounds OK, keep this line**
keeps the original (check `ok: approved by you`, no longer flagged) and moves on;
⏭ Skip moves on without saving.
Clicking another line in the table doesn't break the queue: it only advances when the
accepted line is the queued one.

The header shows the app version under the name: `v<__version__> · <git commit> ·
<commit date>` (`nvg/version.py`; just the version when git is missing), so the owner
can see which update is running. `app.py` prints the same line first in the console.

All styling lives in `nvg/ui/theme.py` (theme object + CSS string). Gradio 6.8 takes
`theme`, `css` and `head` in `launch()` (see `nvg/ui/app.py:launch_kwargs`). Fonts are
system fonts and Gradio analytics are off, so the UI makes no online requests.

## 9. Spreadsheet format and batch processing

Columns (header names case-insensitive, order free):

| Column | Required | Values | Default |
|---|---|---|---|
| `id` | yes | unique per row | – |
| `character` | yes | voice bank id or display name | – |
| `language` | yes | `nl`, `fr`, `en` (also accepts `NL`, `nl-BE`, `fr_FR`, `Dutch`, `Français`…) | – |
| `text` | yes | the line | – |
| `format` | no | `wav`, `mp3`, `ogg` | `wav` |
| `channels` | no | `mono`/`1`, `stereo`/`2` | `mono` |
| `emotion` | no | see section 5 | `neutral` |
| `status` | no | written by the app | empty |
| `file` | no | written by the app: the audio file name | empty |
| `spoken_as` | no | respelling to generate from, e.g. `paas-ei-jeren` (aliases `uitspraak`, `fonetisch`, `phonetic`, `prononciation`) | empty |
| `sound` | no | own sound file in `sounds/` (`koe`, `dieren/koe`, `koe.wav`; aliases `geluid`, `son`, `bruit`, `sfx`, `dierengeluid`) | empty |
| `sound_position` | no | `before` (`voor`, `avant`) or `after` (`na`, `après`): where the sound goes around the line (aliases `positie`, `position`, `sound_at`, `plaats`) | `before` |

**Own sounds** (`nvg/sounds.py`, `SoundLibrary`): the user's sound files (animal
sounds, effects) live in `paths.sounds_dir` (default `sounds/`, git-ignored, sub
folders allowed). A name matches the path without extension, with extension, or a
bare file name when only one file has it (case-insensitive); an unknown name is a
row error with a "did you mean" hint. A row with a sound and no text is a sound row:
`character` and `language` may be empty (a sheet with a `sound` column needs no
voice columns), the file is `<id>_<sound>[_<language>].<format>`, decoded by FFmpeg
at 44.1 kHz and exported like a voiceline (loudness, format, channels); no Whisper
check, `check` stays empty. A row with a sound and text plays the sound, 0.3 s of
silence, then the voiceline, or with `sound_position` `after` the voiceline first
("Wie zegt …" then the cow; `batch.with_sound()`, also for takes); Whisper checks
only the voice, and the pace slow-down applies to the whole file. The sound name and position
are part of the reuse key. Batch tab: *🐮 Animal sounds & effects* lists the sounds and
opens the folder (created with a `README.txt` on first use).

When `spoken_as` is filled, the engine reads that text, while the Whisper check and
the file name still use `text`. Fixes made in the app (below) are written to the
progress sheet's `spoken_as` and survive reloading the same sheet; a value in the
user's own sheet wins over the remembered one. Reloading also keeps `file`, `check`
and `heard` from the progress sheet.

The Excel Batch tab has *Format* and *Channels* choices: *From sheet* (default)
uses these columns, WAV/MP3/OGG or Mono/Stereo override them for every row
(`plan_batch(fmt=, channels=)`). Changing the choice re-plans the table; rows
whose file doesn't exist in the new format are generated again.

**Reusing earlier runs.** A changed sheet (one cell edited, rows removed, saved again
by Excel, or the downloaded *updated sheet* dropped instead of the original) has a new
content hash and so a new job folder. Before generating a row, `run_batch` looks for
the same line in every earlier job folder in `output/` (`earlier_lines()`): same file
name (id, voice, language, format), same `text` and emotion, status `done`, file
present. Hand fixes made in the app carry over: the file is the accepted take, and
`check` (`fixed: spoken as`, `fixed: own recording`, `ok: approved by you`), `heard`
and the app's `spoken_as` are copied with it (event status `reused`). A line is not
reused when the new sheet has its own, different `spoken_as`. When several earlier
runs have the line, the best take wins: a hand fix, then `ok: approved by you`, then
`ok…`, then a flagged one; the newest file only between equals. A take is passed over when the voice's
reference clip is newer than it or the channel count differs. Only new or changed lines are generated. Old job folders are only
read, never changed. On upload a message says how many lines will be reused
(`reusable_count()`). Profile setting changes (exaggeration etc.) are not detected:
change the reference clip's date or clear the status to force a line.

**Open from this PC / Reload:** a dropped file is a browser upload (a copy in a temp
folder), so edits made later in Excel can't be seen. Under the drop zone a path field
with **Open…** (`export_folder.pick_sheet()`, Tk file dialog in a child process) and
**🔄 Reload after editing in Excel** load the sheet from its real path. Each load copies
it to `output/_sheets/<sha256[:8]>/<name>` (`sheet_io.snapshot_sheet()`), so a run
reads a file that doesn't change under it and the original is never written. A changed
sheet gets a new job folder, and finished lines are reused (see above).

Supported files: `.xlsx`, `.xlsm` (openpyxl), `.xls` (xlrd), `.csv`
(auto-detects `,` or `;` and UTF-8 or Windows-1252), `.ods` (odfpy). The first
sheet is used unless one is named `voicelines`. The updated sheet is always
written back as `.xlsx` (or `.csv` for CSV input).

Batch flow:

1. Read and validate every row up front; show the summary.
2. Create a job folder `output/<sheet-name>_<short hash of file>/`. Re-uploading
   the same file reuses the folder, which is how resume works.
3. For each row: skip if `status == done` **and** its audio file exists;
   otherwise generate → export → write `status` (`done`, `skipped: empty text`,
   `error: <reason>`) and save the progress sheet immediately (written to a
   temp file then renamed, so a crash never corrupts it). Reads and writes of
   progress sheets share one lock (`PROGRESS_LOCK`, `read_progress()`), because on
   Windows an open file can't be replaced: clicking a table row during a run reads
   the sheet. A rename that still fails (Excel holding the file) is retried for 5 s;
   if it keeps failing the batch goes on and the next row saves again. Only the
   final save reports the error.
4. When finished (or stopped), build `voicelines_<job>.zip` with all audio plus
   the updated sheet.

Output file names: `<id>_<character>_<language>.<format>`, with characters that
Windows forbids in file names (`\ / : * ? " < > |`) replaced.

## 10. Audio export (FFmpeg)

Raw model audio is written to a temp float WAV, then FFmpeg (via
`subprocess`, argument list, no shell) does everything in one place:

- Two-pass `loudnorm` to `I=-16:TP=-1.5:LRA=11` (first pass measures, second
  applies with `linear=true`).
- `atempo=<pace>` when pace ≠ 1.0.
- Resample to 44.1 kHz (`-ar 44100`, high-quality `soxr` resampler when
  available).
- `-ac 1` (true mono) or `-ac 2` (stereo: the mono voice duplicated to both
  channels, identical left/right).
- Codecs: WAV `pcm_s16le`, MP3 `libmp3lame -q:a 2` (~190 kbps VBR), OGG
  `libvorbis -q:a 6`.

### Export folder

Both tabs have an *Export folder* field with a *Browse…* button. Browse opens the
system folder dialog (Tk `askdirectory` in a child process, since the app runs on
the user's own PC; on Windows that dialog has a *New folder* button). A typed path
that doesn't exist yet is created (`nvg/export_folder.py: resolve_export_folder`);
relative paths and files are refused with a readable message. Empty = download only.

- Voice Studio: the export is written to `output/studio/` as before (so the download
  still works: Gradio only serves `allowed_paths`) and copied into the folder.
- Excel Batch: the job folder under `output/` stays the working copy (resume, zip).
  Each finished audio file is copied into the export folder as soon as it is made,
  and at the end the updated sheet is copied as `<sheet>_updated.<ext>`
  (`batch.copy_results`, skips files that are already up to date). *Copy finished
  files to the export folder* does the same for a run that finished earlier.
- Each tab remembers its folder in the browser (`BrowserState`, created outside the
  tabs because a tab that isn't open yet doesn't load its state).

## 10b. Pronunciation check (Whisper)

Found on the first real run (LOLO, 38 English lines): Chatterbox sometimes invents
words ("Found it!" → "Found it! I know these walls."), repeats or swallows sounds
("the clock" → "the cock"), mostly on very short lines. So every generated line can be
checked with Whisper (`openai/whisper-large-v3-turbo` via transformers, on the GPU,
~1.6 GB download on first start):

1. Generate → transcribe (in the line's language) → compare normalized words.
2. Pass when the word error rate is ≤ `max_wer` (0.15); lines of 3 words or fewer must
   match exactly.
3. Otherwise generate again with a slightly lower temperature (−0.15 per try, min
   0.3), up to `max_attempts` (4), and keep the attempt with the lowest error.
**Runaways:** Chatterbox sometimes keeps going after a very short line ("drie",
"I", "oranje" became 30+ s on the owner's PC). A try longer than
`max(4 s, syllables / 1.5 + 2 s)` (`synthesis.runaway_limit`) counts as failed and is
retried like a Whisper miss, also when the check is off; if every try runs away the
shortest is kept and `check` says `listen: too long, best of N`.
**Ghost voices:** a very short line (≤ 3 syllables: "L", "K", "drie") sometimes gets
the word, a pause, then babble unrelated to the text. A line that short has no real
pause, so `synthesis.trim_ghost_tail()` cuts everything after the first silence of
0.3 s (below -30 dB of the loudest 20 ms frame) that follows at least 0.1 s of sound,
when more sound comes after it; it keeps 0.12 s of tail with a 30 ms fade.

Audio over 30 s (one Whisper window) is transcribed in long-form mode
(`return_timestamps=True`); without it transformers raises a ValueError.

4. The sheet gets `check` (`ok`, `ok after 2 tries`, `listen: best of 4`) and `heard`.

**Check & fix finished lines** (batch tab) transcribes the audio files of rows that
are already `done` and regenerates only the ones that fail, which is how an earlier
run is repaired. Settings live in `[verify]` in `config/settings.toml`;
`python app.py --no-check` turns it off. If Whisper fails to load, the app works
without it and shows a banner.

## 11. Edge cases

| Case | Handling |
|---|---|
| FFmpeg not on PATH | Checked at startup; the UI shows a banner with install steps; batch Start is disabled; Studio can still preview raw WAV. `settings.toml` can point to a full `ffmpeg.exe` path. |
| No NVIDIA GPU / CUDA build of PyTorch missing | `auto` falls back to Pocket TTS with a banner explaining why. |
| Missing reference audio | Character shown as unavailable with the reason; rows using it get `error: reference audio missing`. |
| Reference clip too short/long, stereo, or odd sample rate | < 3 s: error. 3–5 s or > 15 s: warning (quality may suffer; long clips are trimmed to the first 10 s). Stereo or other rates are converted automatically. |
| Unknown character in sheet | Listed in the validation summary with row numbers; those rows get `error: unknown character`. Suggests the closest name ("did you mean tim?"). |
| Invalid or unsupported language code | Normalized if possible (`NL`, `nl-BE`, `Dutch`, `Nederlands`); otherwise `error: unsupported language`. |
| Empty rows / empty text | Fully empty rows are ignored; empty text gets `skipped: empty text`. |
| Duplicate `id` | Flagged in validation; later duplicates get `_2`, `_3` suffixes in the file name. |
| Invalid format/channels | Fall back to defaults with a warning in the status. |
| Very long text | Chunked (section 6). |
| CUDA out of memory | Retry with smaller chunks (section 7). |
| Very short line (one word) | `loudnorm` is unreliable on clips under ~3 s, so the audio is padded with silence for measuring only, then trimmed back. |
| Sheet open in Excel while running (Windows file lock) | Progress is written to a copy in the job folder, never to the uploaded file, so this can't happen. |
| Resume partial runs | Same file → same job folder; `done` rows with existing audio are skipped (section 9). |
| User stops a batch | Current row finishes, progress is saved, zip of what's done is offered. |
| Model download on first run | Several GB from Hugging Face; the UI shows "downloading model" status. After that everything runs offline. |

## 12. Testing

- Unit tests for text chunking, language normalization, emotion/accent
  settings, sheet reading for every format, resume logic, and file naming.
- FFmpeg export tests run when FFmpeg is installed (skipped otherwise), and
  check sample rate, channel count and loudness of the output with `ffprobe`.
- Batch tests run end to end with `FakeEngine`. No test needs a GPU.

## 13. Not in scope (for now)

ElevenLabs or any online API, multi-speaker dialogue in one file, training or
fine-tuning models, running as a public web service.
