"""Create a ready-to-test voicelines spreadsheet.

Usage:
    python create_sample_excel.py                  # writes samples/voicelines_sample.xlsx
    python create_sample_excel.py -o my_lines.xlsx

The character ids refer to example folders in voices/. Rename them to match
your own voice bank before running a batch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

COLUMNS = ["id", "character", "language", "text", "format", "channels", "emotion", "status"]

ROWS = [
    # English
    (
        "en_001",
        "tim",
        "en",
        "Hi! I'm Tim, and today we're going on a big adventure!",
        "wav",
        "mono",
        "excited",
    ),
    (
        "en_002",
        "lily",
        "en",
        "Can you help me find my little kitten? She ran into the garden.",
        "mp3",
        "stereo",
        "sad",
    ),
    (
        "en_003",
        "captain_jack",
        "en",
        "Hold on tight, everyone. The storm is coming closer.",
        "ogg",
        "mono",
        "calm",
    ),
    (
        "en_004",
        "bubbles_the_fox",
        "en",
        "Yippee! Bubbles found the golden acorn!",
        "wav",
        "stereo",
        "happy",
    ),
    # Dutch
    (
        "nl_001",
        "tim",
        "nl",
        "Hoi! Ik ben Tim, en vandaag gaan we op een groot avontuur!",
        "wav",
        "mono",
        "excited",
    ),
    (
        "nl_002",
        "emma",
        "nl",
        "Goedemorgen allemaal. Welkom bij ons verhaal over het betoverde bos.",
        "mp3",
        "stereo",
        "neutral",
    ),
    (
        "nl_003",
        "bubbles_the_fox",
        "nl",
        "Joepie! Bubbles heeft de gouden eikel gevonden!",
        "ogg",
        "mono",
        "happy",
    ),
    # French
    (
        "fr_001",
        "lily",
        "fr",
        "Tu peux m'aider à retrouver mon petit chaton ? Il est parti dans le jardin.",
        "wav",
        "mono",
        "sad",
    ),
    (
        "fr_002",
        "captain_jack",
        "fr",
        "Accrochez-vous bien, tout le monde. La tempête approche !",
        "mp3",
        "stereo",
        "angry",
    ),
    (
        "fr_003",
        "bubbles_the_fox",
        "fr",
        "Youpi ! Bubbles a trouvé le gland doré !",
        "wav",
        "stereo",
        "happy",
    ),
    # A longer line to exercise chunking
    (
        "en_005",
        "emma",
        "en",
        "Once upon a time, in a forest where the trees whispered secrets to the wind, there "
        "lived a curious little fox. Every morning she would wake before the sun, stretch her "
        "fluffy tail, and set off to explore. One day, she discovered a path she had never "
        "seen before. It sparkled with tiny lights, and it seemed to lead straight into the "
        "clouds. Should she follow it? Of course she should!",
        "mp3",
        "mono",
        "neutral",
    ),
]

HEADER_FILL = PatternFill("solid", fgColor="4F46E5")
WIDTHS = {"A": 10, "B": 18, "C": 10, "D": 80, "E": 9, "F": 10, "G": 11, "H": 24}


def build_workbook() -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = "voicelines"
    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")
    for row in ROWS:
        ws.append([*row, ""])
    for col, width in WIDTHS.items():
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, min_col=4, max_col=4):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"

    last = len(ROWS) + 101  # leave room for new rows with the same dropdowns
    for col, options in {
        "C": "nl,fr,en",
        "E": "wav,mp3,ogg",
        "F": "mono,stereo",
        "G": "neutral,happy,excited,sad,angry,calm,scared",
    }.items():
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        dv.add(f"{col}2:{col}{last}")
        ws.add_data_validation(dv)
    return wb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=Path("samples/voicelines_sample.xlsx"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_workbook().save(args.output)
    print(f"Wrote {len(ROWS)} rows to {args.output}")


if __name__ == "__main__":
    main()
