"""
Reads emails from files uploaded on the website (used by app.py).

Supported files:
  .eml          a saved email (Outlook, Gmail, Thunderbird "Save as" / "Download")
  .txt          plain email text
  .html / .htm  an email saved as a web page
  .csv          many emails at once, one per row (for testing the model)

For a CSV, the email text column is found by name (for example "Email Text",
"text", "body" or "message"). If the CSV also has a label column (for
example "Email Type" or "label"), the website compares the model's answers
with the real labels and shows how accurate it was.
"""
import io
import os
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser

import pandas as pd

EMAIL_EXTENSIONS = {".eml", ".txt", ".html", ".htm"}
TABLE_EXTENSIONS = {".csv"}
ALLOWED_EXTENSIONS = EMAIL_EXTENSIONS | TABLE_EXTENSIONS

TEXT_COLUMNS = ["email text", "text", "body", "message", "email", "content", "clean_text"]
LABEL_COLUMNS = ["email type", "label", "type", "class", "category"]

PHISHING_WORDS = {"1", "phishing", "phishing email", "phish", "spam", "fraud", "fake", "malicious"}
SAFE_WORDS = {"0", "safe", "safe email", "legit", "legitimate", "ham", "real", "benign"}


def extension(filename):
    return os.path.splitext(filename or "")[1].lower()


# --------------------------------------------------------------- Text helpers
class _HTMLText(HTMLParser):
    """Collects the visible text of an HTML page (skips scripts and styles)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        self.parts.append(" ")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html):
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.parts).split())


def decode_bytes(data):
    """Turn file bytes into text, trying the most common encodings."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never fails


# ---------------------------------------------------------------- One email
def read_eml(data):
    """Return (subject, sender, text) from the bytes of a .eml file."""
    message = BytesParser(policy=policy.default).parsebytes(data)
    subject = str(message.get("subject", "") or "")
    sender = str(message.get("from", "") or "")

    body = message.get_body(preferencelist=("plain", "html"))
    content = ""
    if body is not None:
        try:
            content = body.get_content()
        except Exception:  # unknown character set or broken encoding
            content = decode_bytes(body.get_payload(decode=True) or b"")
        if body.get_content_type() == "text/html":
            content = html_to_text(content)

    return subject, sender, f"{subject}\n{content}".strip()


def read_email_file(filename, data):
    """Read one uploaded email file. Returns a dict with name, subject, sender, text."""
    ext = extension(filename)
    subject = sender = ""
    if ext == ".eml":
        subject, sender, text = read_eml(data)
    elif ext in (".html", ".htm"):
        text = html_to_text(decode_bytes(data))
    else:
        text = decode_bytes(data)
    return {"name": filename, "subject": subject, "sender": sender, "text": text}


# ------------------------------------------------------------ Many emails (CSV)
def _read_table(data):
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            break
    raise ValueError("This CSV file could not be read. Check that it is a normal comma-separated file.")


def _find_column(table, names, exclude=None):
    lookup = {str(c).strip().lower(): c for c in table.columns if c != exclude}
    for name in names:
        if name in lookup:
            return lookup[name]
    return None


def parse_label(value):
    """Turn a label like 'Phishing Email', 'safe' or 1 into 1 / 0 (None if unknown)."""
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text.endswith(".0"):
        text = text[:-2]
    if text in PHISHING_WORDS or "phish" in text:
        return 1
    if text in SAFE_WORDS or "safe" in text:
        return 0
    return None


def read_csv_file(data):
    """
    Read a CSV of emails. Returns (rows, text_column, label_column), where each
    row is {"text": ..., "label": 1 / 0 / None}. label_column is None when the
    CSV has no usable labels.
    """
    table = _read_table(data)
    if table.empty:
        raise ValueError("This CSV file has no rows.")

    text_col = _find_column(table, TEXT_COLUMNS)
    if text_col is None:
        # Fall back to the text column with the longest values
        text_cols = [c for c in table.columns if table[c].dtype == object]
        if not text_cols:
            raise ValueError("No email text column was found in this CSV. "
                             "Name the column 'Email Text', 'text' or 'body'.")
        text_col = max(text_cols, key=lambda c: table[c].astype(str).str.len().mean())

    label_col = _find_column(table, LABEL_COLUMNS, exclude=text_col)
    labels = [None] * len(table)
    if label_col is not None:
        labels = [parse_label(v) for v in table[label_col]]
        # Only use the labels if most of them could be understood
        if sum(label is not None for label in labels) < len(labels) / 2:
            label_col, labels = None, [None] * len(table)

    texts = table[text_col].fillna("").astype(str).tolist()
    rows = [{"text": t, "label": lab} for t, lab in zip(texts, labels)]
    return rows, str(text_col), (str(label_col) if label_col is not None else None)
