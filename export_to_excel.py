"""
OPTIONAL - Export the datasets to one Excel file.

Reads:  data/Phishing_Email.csv   (raw dataset)
        data/cleaned_emails.csv   (made by clean_data.py)
Writes: data/phishing_emails.xlsx with three sheets:
          Summary         - counts and percentages (Excel formulas)
          Raw Emails      - the original emails and their labels
          Cleaned Emails  - the cleaned text the model was trained on

Run:    python export_to_excel.py

Excel limits this script handles:
  * A cell can hold at most 32,767 characters. Longer emails are cut to fit
    and marked "Yes" in the "Truncated" column. The CSV files still have
    the full text, and the model was trained on the full text.
  * Some control characters are not allowed in Excel files, so they are removed.
  * Text starting with "=" would be treated as a formula, so all email text
    is stored as plain text.
"""
import os
import re
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import RAW_DATA_FILE, CLEAN_DATA_FILE, DATA_DIR

EXCEL_FILE = os.path.join(DATA_DIR, "phishing_emails.xlsx")
MAX_CELL = 32767
ILLEGAL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", start_color="1F4E78")
BODY_FONT = Font(name=FONT)
TITLE_FONT = Font(name=FONT, bold=True, size=14)
BOLD_FONT = Font(name=FONT, bold=True)
NOTE_FONT = Font(name=FONT, italic=True, color="595959")

for path in (RAW_DATA_FILE, CLEAN_DATA_FILE):
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}\nRun python clean_data.py first.")


def fit_for_excel(value):
    """Return (text that fits in one Excel cell, original length, was it cut?)."""
    if pd.isna(value):
        return "", 0, False
    text = ILLEGAL_CHARS.sub("", str(value))
    length = len(text)
    if length > MAX_CELL:
        return text[:MAX_CELL], length, True
    return text, length, False


def write_sheet(ws, headers, rows, widths, text_cols):
    """Write a header row and data rows. text_cols are 1-based columns kept as plain text."""
    ws.append(headers)
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center")
    for row in rows:
        ws.append(row)
        r = ws.max_row
        for c in range(1, len(row) + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = BODY_FONT
            if c in text_cols:
                cell.data_type = "s"      # never treat email text as a formula
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


wb = Workbook()

# ---------------------------------------------------------------- Raw Emails
raw = pd.read_csv(RAW_DATA_FILE)
raw_rows = []
raw_cut = 0
for email_id, text, email_type in zip(raw["Unnamed: 0"], raw["Email Text"], raw["Email Type"]):
    fitted, length, cut = fit_for_excel(text)
    raw_cut += cut
    raw_rows.append([int(email_id), fitted, email_type, length, "Yes" if cut else "No"])

ws_raw = wb.active
ws_raw.title = "Raw Emails"
write_sheet(
    ws_raw,
    ["Email ID", "Email Text", "Email Type", "Text Length (characters)", "Truncated"],
    raw_rows, widths=[10, 100, 16, 24, 12], text_cols={2},
)
for row in ws_raw.iter_rows(min_row=2, min_col=4, max_col=4):
    row[0].number_format = "#,##0"
print("Raw Emails:", len(raw_rows), "rows,", raw_cut, "truncated")

# ------------------------------------------------------------ Cleaned Emails
clean = pd.read_csv(CLEAN_DATA_FILE)
clean_rows = []
clean_cut = 0
for text, label in zip(clean["clean_text"], clean["label"]):
    fitted, length, cut = fit_for_excel(text)
    clean_cut += cut
    clean_rows.append([fitted, int(label), "Phishing" if label == 1 else "Safe",
                       length, "Yes" if cut else "No"])

ws_clean = wb.create_sheet("Cleaned Emails")
write_sheet(
    ws_clean,
    ["Clean Text", "Label (0 = Safe, 1 = Phishing)", "Label Name",
     "Text Length (characters)", "Truncated"],
    clean_rows, widths=[100, 28, 14, 24, 12], text_cols={1},
)
for row in ws_clean.iter_rows(min_row=2, min_col=4, max_col=4):
    row[0].number_format = "#,##0"
print("Cleaned Emails:", len(clean_rows), "rows,", clean_cut, "truncated")

# ------------------------------------------------------------------- Summary
ws = wb.create_sheet("Summary", 0)
raw_n = len(raw_rows) + 1        # last data row on Raw Emails
clean_n = len(clean_rows) + 1    # last data row on Cleaned Emails
R = f"'Raw Emails'!"
C = f"'Cleaned Emails'!"

ws["A1"] = "Phishing Email Dataset"
ws["A1"].font = TITLE_FONT
ws["A2"] = "Source: Phishing_Email.csv, a public Kaggle phishing email dataset (provided by the user)."
ws["A2"].font = NOTE_FONT

table = [
    ("Raw dataset (sheet: Raw Emails)", None, None),
    ("Total emails", f"=COUNTA({R}A2:A{raw_n})", "#,##0"),
    ("Safe emails", f'=COUNTIF({R}C2:C{raw_n},"Safe Email")', "#,##0"),
    ("Phishing emails", f'=COUNTIF({R}C2:C{raw_n},"Phishing Email")', "#,##0"),
    ("Phishing share", "=IF(B5=0,0,B7/B5)", "0.0%"),
    ("Empty emails", f"=COUNTIF({R}D2:D{raw_n},0)", "#,##0"),
    ("Emails truncated to fit Excel", f'=COUNTIF({R}E2:E{raw_n},"Yes")', "#,##0"),
    (None, None, None),
    ("Cleaned dataset (sheet: Cleaned Emails)", None, None),
    ("Total emails", f"=COUNTA({C}B2:B{clean_n})", "#,##0"),
    ("Safe emails (label 0)", f"=COUNTIF({C}B2:B{clean_n},0)", "#,##0"),
    ("Phishing emails (label 1)", f"=COUNTIF({C}B2:B{clean_n},1)", "#,##0"),
    ("Phishing share", "=IF(B13=0,0,B15/B13)", "0.0%"),
    ("Median length (characters)", f"=MEDIAN({C}D2:D{clean_n})", "#,##0"),
    ("Emails truncated to fit Excel", f'=COUNTIF({C}E2:E{clean_n},"Yes")', "#,##0"),
    ("Removed by cleaning (empty or duplicate)", "=B5-B13", "#,##0"),
]
for i, (label, formula, fmt) in enumerate(table, start=4):
    if label is None:
        continue
    a = ws.cell(row=i, column=1, value=label)
    if formula is None:
        a.font = BOLD_FONT
        continue
    a.font = BODY_FONT
    b = ws.cell(row=i, column=2, value=formula)
    b.font = BODY_FONT
    b.number_format = fmt

notes = [
    "Notes",
    "All numbers above are formulas that count the rows in the other two sheets.",
    f"An Excel cell holds at most {MAX_CELL:,} characters. Longer emails are cut to fit and "
    "marked 'Yes' in the Truncated column.",
    "Text Length shows each email's full length before cutting. The CSV files in the data "
    "folder keep the full text, and the model was trained on the full text.",
    "Hidden control characters that Excel does not allow were removed from the email text.",
    "Created by export_to_excel.py. Run it again to rebuild this file.",
]
start = 4 + len(table) + 1
for j, line in enumerate(notes):
    cell = ws.cell(row=start + j, column=1, value=line)
    cell.font = BOLD_FONT if j == 0 else NOTE_FONT

ws.column_dimensions["A"].width = 44
ws.column_dimensions["B"].width = 14

wb.save(EXCEL_FILE)
print("\nSaved", EXCEL_FILE)
