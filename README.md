# Natural Voice Generator

Free, local web app that turns a spreadsheet of voicelines into realistic character
audio in Dutch, French and English, using cloned reference voices. Everything runs on
your own PC; nothing is sent online.

## Quick start (Windows)

1. Install the tools once, in PowerShell:
   `winget install Python.Python.3.11`, `winget install Git.Git`, `winget install Gyan.FFmpeg`
2. Double-click **`install_windows.bat`** (downloads about 5 GB the first time).
3. Double-click **`start_windows.bat`**. The app opens in your browser at
   <http://127.0.0.1:7860>. The first start also downloads the voice model.

## Using it

- **Voice Studio:** pick a voice card, choose a language and emotion, type a line and
  click *Generate voice*. Use *Fine-tune* for expressiveness, guidance, pace and
  variation, and *Save as voice defaults* to keep settings you like. Export to WAV, MP3
  or OGG in mono or stereo.
- **Speaking speed:** lines spoken faster than the voice's *Max speaking speed*
  (Fine-tune, syllables per second) are slowed down automatically, without changing
  the pitch. Set it to 10 to turn it off.
- **Export folder:** in both tabs, type a folder path or click *Browse…* to pick or
  create one. Exported files are saved there too (missing folders are created).
  Leave it empty to only download.
- **New voice:** in the Voice Studio, open *New voice*, give it a name, category and
  language, and upload or record 5–10 seconds of clean speech.
- **Manage voice:** select a voice and open *Manage voice* to move it to another
  category or delete it (deleted voices are kept in `voices/_deleted/`).
- **Excel Batch:** pick *Format* and *Channels* (or keep *From sheet*), drop an `.xlsx`, `.xlsm`, `.xls`, `.csv` or `.ods` file with columns
  `id, character, language, text` (optional: `format, channels, emotion`). Check the
  summary, click *Start*, then download the zip and the updated sheet. Running the same
  file again continues where it stopped; after editing the sheet, lines that
  didn't change are reused from the earlier run. Open the sheet with *Open…* instead of
  dropping it, then after saving changes in Excel click *🔄 Reload after editing in Excel*. Click a line in the table to copy its ID or
  file name, listen to it, or open it in Explorer with *Show in folder*.
  Wrong pronunciation? Open *Fix pronunciation*, write the line the way it must sound
  (e.g. `paas-ei-jeren`) or record it yourself with your mic, then *✓ Use this take*
  or *↻ Try again*. A `spoken_as` column in the sheet does the same for a whole run.
  *⚑ Fix all flagged lines, one by one* walks through every line Whisper flagged;
  *✓ Sounds OK, keep this line* confirms one that is fine after all.
  **Animal sounds:** put your own sound files in the `sounds` folder (*🐮 Animal
  sounds & effects* → *Open sounds folder*) and type a name like `koe` in a `sound`
  column. Only a sound gives `<id>_koe.ogg`; a sound plus text plays the sound first,
  then the voiceline. Type `na` (or `after`) in a `positie` column for the line first:
  "Wie zegt…" and then the cow.
  `python create_sample_excel.py` makes a
  sample sheet.

- **Pronunciation check:** every line is checked with Whisper speech recognition and
  generated again when the words don't match (extra words, swallowed sounds). Lines
  that still don't match after 4 tries are marked *listen* in the `check` column. To
  repair an earlier run, drop the same sheet in the batch tab and click
  *Check & fix finished lines*.

Only clone voices you have permission to use (for children: a parent's or guardian's).

More: `docs/DESIGN.md` (design) and `CLAUDE.md` (developer notes).
