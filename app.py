"""
STEP 3 - The website.

Paste an email, or upload email files from your computer, and the trained
model says whether each one is Phishing (fake) or Safe (real), and which
words led to that answer.

Pages:
  /               the email checker (paste text or upload files)
  /how-it-works   how the model makes its decision
  /data           the dataset, the model's test scores and the charts
  /about          about the project, its limits and privacy

Uploads: .eml, .txt, .html and .csv (many emails, one per row).
Every single email check is added to results/prediction_log.csv (time,
answer, probability and word count). The email text itself is NOT saved.

Needs:  model/model.pkl and model/vectorizer.pkl   (made by train_model.py)
Run:    python app.py
Open:   http://127.0.0.1:5000
"""
import csv
import os
import sys
import threading
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, abort, render_template, request, send_from_directory
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATA_FILE, CLEAN_DATA_FILE, MODEL_FILE, VECTORIZER_FILE,
    TEMPLATE_DIR, TEST_SIZE, RANDOM_STATE, RESULTS_DIR, PREDICTION_LOG_FILE,
    SITE_NAME, SITE_TAGLINE
)
from email_reader import (
    ALLOWED_EXTENSIONS, TABLE_EXTENSIONS, extension, read_csv_file, read_email_file
)
from text_cleaning import clean_text
from warning_signs import find_warning_signs

app = Flask(__name__, template_folder=TEMPLATE_DIR)


@app.context_processor
def site_info():
    """Makes the site name available in every page template."""
    # The logo text shows the second word in color: "Inbox" + "Shield"
    words = [i for i, ch in enumerate(SITE_NAME) if ch.isupper()]
    cut = words[1] if len(words) > 1 else len(SITE_NAME)
    return {"site_name": SITE_NAME, "site_tagline": SITE_TAGLINE,
            "name_main": SITE_NAME[:cut], "name_accent": SITE_NAME[cut:]}

MAX_UPLOAD_MB = 60            # whole upload; big enough for the full Kaggle CSV
MAX_PASTE_CHARS = 1_000_000   # pasted text (about 1 MB)
MAX_FILES = 100               # email files in one upload
TABLE_ROWS_SHOWN = 300        # rows shown on the page for a big CSV

# Refuse very large requests so the server can't be overloaded
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Load the trained model and vectorizer once, when the app starts
if not (os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE)):
    sys.exit(
        "The trained model was not found in the 'model' folder.\n"
        "Run these first:\n"
        "  python clean_data.py\n"
        "  python train_model.py"
    )
model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)
feature_words = vectorizer.get_feature_names_out()
word_weights = model.coef_[0]


# ---------------------------------------------------------------------------
# Dataset statistics for the /data page (and the numbers on the home page).
# The dataset is big, so it is only loaded once, the first time it is needed.
# ---------------------------------------------------------------------------
data_stats = None
_stats_lock = threading.Lock()


def get_data_stats():
    global data_stats
    with _stats_lock:
        if data_stats is None:
            data_stats = _compute_data_stats()
        return data_stats


def _compute_data_stats():
    if not (os.path.exists(RAW_DATA_FILE) and os.path.exists(CLEAN_DATA_FILE)):
        return None

    # 1. Raw dataset
    raw = pd.read_csv(RAW_DATA_FILE)
    raw_rows = len(raw)
    missing_text = int(raw["Email Text"].isna().sum())
    raw_ok = raw.dropna(subset=["Email Text"])
    duplicates = int(raw_ok.duplicated(subset=["Email Text"]).sum())

    # 2. Cleaned dataset
    clean = pd.read_csv(CLEAN_DATA_FILE).dropna(subset=["clean_text"])
    safe_count = int((clean["label"] == 0).sum())
    phishing_count = int((clean["label"] == 1).sum())
    total = safe_count + phishing_count

    # 3. A few example emails from the raw file (5 of each type)
    samples = []
    for email_type in ["Phishing Email", "Safe Email"]:
        rows = raw_ok[raw_ok["Email Type"] == email_type].sample(5, random_state=1)
        for text in rows["Email Text"]:
            text = " ".join(str(text).split())
            samples.append({
                "type": "Phishing" if email_type == "Phishing Email" else "Safe",
                "text": text[:250] + ("..." if len(text) > 250 else ""),
            })

    # 4. Model results on the same test split used in train_model.py
    X_train, X_test, _, y_test = train_test_split(
        clean["clean_text"], clean["label"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=clean["label"]
    )
    y_pred = model.predict(vectorizer.transform(X_test))

    # 5. Words the model links most strongly to phishing and to safe emails
    order = word_weights.argsort()
    top_phishing = [feature_words[i] for i in order[::-1][:15]]
    top_safe = [feature_words[i] for i in order[:15]]

    return {
        "raw_rows": raw_rows,
        "missing_text": missing_text,
        "duplicates": duplicates,
        "total": total,
        "safe_count": safe_count,
        "phishing_count": phishing_count,
        "safe_pct": round(safe_count / total * 100, 1),
        "phishing_pct": round(phishing_count / total * 100, 1),
        "avg_words": int(clean["clean_text"].str.split().str.len().median()),
        "samples": samples,
        "train_size": len(X_train),
        "test_size": len(y_test),
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 1),
        "precision": round(precision_score(y_test, y_pred) * 100, 1),
        "recall": round(recall_score(y_test, y_pred) * 100, 1),
        "f1": round(f1_score(y_test, y_pred) * 100, 1),
        "cm": confusion_matrix(y_test, y_pred).tolist(),
        "top_phishing": top_phishing,
        "top_safe": top_safe,
    }


def ready_stats():
    """The stats if they are already loaded, otherwise None (never waits)."""
    return data_stats


def model_comparison():
    """Rows of results/model_comparison.csv (made by compare_models.py), if it exists."""
    path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    rows = []
    for _, r in table.iterrows():
        rows.append({
            "model": r["Model"],
            "accuracy": round(r["Accuracy"] * 100, 1),
            "precision": round(r["Precision"] * 100, 1),
            "recall": round(r["Recall"] * 100, 1),
            "f1": round(r["F1"] * 100, 1),
            "missed": int(r["Missed phishing"]),
            "false_alarms": int(r["False alarms"]),
            "used": r["Model"] == "Logistic Regression",
        })
    return rows


CHARTS = [
    ("class_balance.png", "Safe vs phishing emails in the dataset"),
    ("confusion_matrix.png", "Confusion matrix on the test emails"),
    ("top_words.png", "Words with the strongest pull"),
    ("model_comparison.png", "Three models compared"),
    ("calibration_curve.png", "How trustworthy the probabilities are"),
]


# ---------------------------------------------------------------------------
# Checking emails
# ---------------------------------------------------------------------------
def log_prediction(result, phishing_score, word_count):
    """Add one row to results/prediction_log.csv. The email text is not saved."""
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        new_file = not os.path.exists(PREDICTION_LOG_FILE)
        with open(PREDICTION_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["timestamp", "result", "phishing_probability_percent", "word_count"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"),
                             result, phishing_score, word_count])
    except OSError as e:
        # Logging must never break the website (e.g. the CSV is open in Excel)
        app.logger.warning("Could not write prediction log: %s", e)


def explain(features, n=6):
    """
    The words in this email that pushed the answer most towards phishing and
    most towards safe. Each word's push = its TF-IDF score x the model's weight.
    """
    row = features.tocsr()
    pushes = row.data * word_weights[row.indices]
    order = pushes.argsort()
    phishing = [(feature_words[row.indices[i]], pushes[i]) for i in order[::-1] if pushes[i] > 0][:n]
    safe = [(feature_words[row.indices[i]], -pushes[i]) for i in order if pushes[i] < 0][:n]
    biggest = max([p for _, p in phishing + safe], default=1) or 1
    as_dicts = lambda items: [{"word": w, "width": round(p / biggest * 100)} for w, p in items]
    return {"phishing": as_dicts(phishing), "safe": as_dicts(safe)}


def check_email(text, sender="", log=True):
    """Check one email. Returns None if there are no words to check."""
    cleaned = clean_text(text)
    if not cleaned:
        return None
    features = vectorizer.transform([cleaned])
    score = round(float(model.predict_proba(features)[0][1]) * 100, 1)
    result = "Phishing" if model.predict(features)[0] == 1 else "Safe"
    if log:
        log_prediction(result, score, len(cleaned.split()))
    return {"result": result, "phishing_score": score, "explanation": explain(features),
            "signs": find_warning_signs(text, sender), "word_count": len(cleaned.split())}


def check_many(rows):
    """
    Check a list of {"name", "text", "label", ...} rows at once.
    Returns the rows with result and score added, plus a summary.
    """
    cleaned = [clean_text(r["text"]) for r in rows]
    usable = [i for i, c in enumerate(cleaned) if c]
    if usable:
        features = vectorizer.transform([cleaned[i] for i in usable])
        scores = model.predict_proba(features)[:, 1]
        predictions = model.predict(features)
        for i, score, pred in zip(usable, scores, predictions):
            rows[i]["result"] = "Phishing" if pred == 1 else "Safe"
            rows[i]["phishing_score"] = round(float(score) * 100, 1)
    for r in rows:
        if "result" not in r and not r.get("error"):
            r["error"] = "No words to check"

    checked = [r for r in rows if "result" in r]
    summary = {
        "total": len(rows),
        "checked": len(checked),
        "phishing": sum(r["result"] == "Phishing" for r in checked),
        "safe": sum(r["result"] == "Safe" for r in checked),
        "skipped": len(rows) - len(checked),
    }

    labelled = [r for r in checked if r.get("label") is not None]
    if labelled:
        y_true = [r["label"] for r in labelled]
        y_pred = [1 if r["result"] == "Phishing" else 0 for r in labelled]
        for r, p in zip(labelled, y_pred):
            r["actual"] = "Phishing" if r["label"] == 1 else "Safe"
            r["correct"] = r["label"] == p
        summary["labelled"] = len(labelled)
        summary["accuracy"] = round(accuracy_score(y_true, y_pred) * 100, 1)
        summary["correct"] = sum(r["correct"] for r in labelled)
        summary["missed"] = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
        summary["false_alarms"] = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    return rows, summary


def preview(text, length=110):
    text = " ".join(str(text).split())
    return text[:length] + ("..." if len(text) > length else "")


def render_home(status=200, **context):
    defaults = dict(text="", result=None, phishing_score=None, error=None,
                    explanation=None, signs=None, word_count=None,
                    source=None, batch=None, tab="paste",
                    stats=ready_stats(), max_upload_mb=MAX_UPLOAD_MB, max_files=MAX_FILES)
    defaults.update(context)
    return render_template("index.html", **defaults), status


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    """Main page: paste an email, get Phishing or Safe."""
    if request.method == "GET":
        return render_home()

    text = request.form.get("email_text", "").strip()
    if len(text) > MAX_PASTE_CHARS:
        return render_home(413, error="That email is too long. Please paste less than 1 MB of text.")

    checked = check_email(text)
    if checked is None:
        return render_home(text=text, error="Please paste some email text first.")
    return render_home(text=text, **checked)


@app.route("/upload", methods=["POST"])
def upload():
    """Upload one or more email files (.eml, .txt, .html) or one CSV of emails."""
    files = [f for f in request.files.getlist("email_files") if f and f.filename]
    if not files:
        return render_home(tab="upload", error="Please choose at least one file to upload.")
    if len(files) > MAX_FILES:
        return render_home(tab="upload", error=f"Please upload at most {MAX_FILES} files at a time.")

    bad = [f.filename for f in files if extension(f.filename) not in ALLOWED_EXTENSIONS]
    if bad:
        return render_home(tab="upload", error=(
            f"These files can't be checked: {', '.join(bad)}. "
            "Use .eml, .txt, .html or .csv files. For Outlook emails, use "
            "File > Save As and pick 'Text Only' (.txt), or drag the email to your desktop."))

    tables = [f for f in files if extension(f.filename) in TABLE_EXTENSIONS]
    if tables and len(files) > 1:
        return render_home(tab="upload", error="Upload a CSV file on its own, not together with other files.")

    # ---- One CSV with many emails
    if tables:
        file = tables[0]
        try:
            csv_rows, text_col, label_col = read_csv_file(file.read())
        except ValueError as e:
            return render_home(tab="upload", error=str(e))
        rows = [{"name": f"Row {i}", "text": r["text"], "label": r["label"]}
                for i, r in enumerate(csv_rows, start=1)]
        source = {"kind": "csv", "name": file.filename, "text_col": text_col, "label_col": label_col}
        return render_batch(rows, source)

    # ---- Email files
    rows = []
    for file in files:
        try:
            email = read_email_file(file.filename, file.read())
        except Exception:  # a damaged file shouldn't stop the others
            rows.append({"name": file.filename, "text": "", "error": "Could not read this file"})
            continue
        email["label"] = None
        rows.append(email)

    # A single email: show the full result with the explanation
    if len(rows) == 1 and not rows[0].get("error"):
        email = rows[0]
        checked = check_email(email["text"], sender=email["sender"])
        source = {"kind": "file", "name": email["name"],
                  "subject": email["subject"], "sender": email["sender"]}
        if checked is None:
            return render_home(tab="upload", source=source,
                               error=f"{email['name']} has no words to check.")
        return render_home(tab="upload", source=source, text=email["text"], **checked)

    return render_batch(rows, {"kind": "files", "name": f"{len(rows)} files"})


def render_batch(rows, source):
    rows, summary = check_many(rows)
    if source["kind"] == "files":
        for r in rows:
            if "result" in r:
                log_prediction(r["result"], r["phishing_score"], len(clean_text(r["text"]).split()))

    table = []
    for r in rows:
        table.append({
            "name": r["name"],
            "subject": r.get("subject", ""),
            "preview": preview(r["text"]),
            "result": r.get("result"),
            "phishing_score": r.get("phishing_score"),
            "actual": r.get("actual"),
            "correct": r.get("correct"),
            "error": r.get("error"),
        })
    batch = {"source": source, "summary": summary,
             "rows": table[:TABLE_ROWS_SHOWN], "all_rows": table,
             "hidden": max(0, len(table) - TABLE_ROWS_SHOWN)}
    return render_home(tab="upload", batch=batch)


@app.route("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html", stats=get_data_stats())


@app.route("/data")
def data_page():
    """Dataset page: what the model was trained on and how well it scored."""
    charts = [(name, title) for name, title in CHARTS
              if os.path.exists(os.path.join(RESULTS_DIR, name))]
    return render_template("data.html", stats=get_data_stats(),
                           comparison=model_comparison(), charts=charts)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/charts/<name>")
def chart(name):
    """Serve a chart image from the results folder (only the known charts)."""
    if name not in {n for n, _ in CHARTS}:
        abort(404)
    return send_from_directory(RESULTS_DIR, name)


@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(413)
def too_large(e):
    return render_home(413, tab="upload", error=(
        f"That upload is too large. Please keep uploads under {MAX_UPLOAD_MB} MB."))


if __name__ == "__main__":
    # Load the dataset statistics in the background so the pages open quickly
    threading.Thread(target=get_data_stats, daemon=True).start()

    # Debug mode (detailed error pages, auto-reload when you save a file) is OFF
    # by default because it is unsafe online. To turn it on while developing:
    #   PowerShell:  $env:FLASK_DEBUG = "1"; python app.py
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug)
