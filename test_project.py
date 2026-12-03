"""
STEP 6 (optional) - Automatic tests for the whole project.

Checks that the text cleaning, the saved model and the website all work,
then saves a report.

Writes: results/functional_test_results.csv
Run:    python test_project.py

Exit code is 0 if every test passes and 1 if any fail, so it can also be
used in automated checks. "Known limitation" rows are recorded for your
report but don't count as failures.
"""
import csv
import io
import os
import sys
import tempfile
import time
from datetime import datetime

from config import RESULTS_DIR, MAX_FEATURES
from text_cleaning import clean_text
import app as website

# Send the website's prediction log to a temporary file during the tests,
# so test runs don't fill up results/prediction_log.csv
temp_log = os.path.join(tempfile.mkdtemp(), "prediction_log_test.csv")
website.PREDICTION_LOG_FILE = temp_log

client = website.app.test_client()
tests = []


def test(category, name, known_limitation=False):
    """Decorator that registers a test. A test returns (passed, detail)."""
    def register(func):
        tests.append((category, name, func, known_limitation))
        return func
    return register


def predict(text):
    features = website.vectorizer.transform([clean_text(text)])
    label = website.model.predict(features)[0]
    score = float(website.model.predict_proba(features)[0][1] * 100)
    return ("Phishing" if label == 1 else "Safe"), round(score, 1)


def post(text):
    return client.post("/", data={"email_text": text})


PHISHING_EMAILS = [
    "Congratulations! You have won a free iPhone. Click here http://claim-prize.example.com "
    "and enter your bank details to receive your prize.",
    "Your PayPal account is limited. Click http://paypa1-secure.example.com to confirm "
    "your card details now.",
    "Dear customer, your account has been suspended. Verify your password immediately by "
    "clicking http://secure-login-verify.example.com or your account will be closed within "
    "24 hours. Winner! Claim your free prize now.",
]
SAFE_EMAILS = [
    "Hi team, just a reminder that our project meeting is tomorrow at 2pm in room 4. "
    "Please bring your progress notes and the updated schedule. Thanks, Sam.",
    "Hi Sarah, attached are the notes from Monday's lecture. Let me know if you want to meet "
    "in the library before the exam. Cheers, Tom",
    "Please find attached the revised contract for review. Let me know if you have any "
    "questions before Friday's call. Regards, David",
]

# ------------------------------------------------------------- Text cleaning
@test("Text cleaning", "Converts text to lowercase")
def _():
    out = clean_text("HELLO World")
    return out == "hello world", out


@test("Text cleaning", "Replaces links with 'url'")
def _():
    out = clean_text("visit http://bad.example.com and www.test.com now")
    return out == "visit url and url now", out


@test("Text cleaning", "Replaces email addresses with 'emailaddr'")
def _():
    out = clean_text("contact admin@bank.com today")
    return out == "contact emailaddr today", out


@test("Text cleaning", "Removes numbers and punctuation")
def _():
    out = clean_text("Win $1,000!!! Now...")
    return out == "win now", out


@test("Text cleaning", "Empty or symbol-only text becomes empty")
def _():
    outs = [clean_text(""), clean_text("123 !!! ???"), clean_text("   ")]
    return outs == ["", "", ""], str(outs)


@test("Text cleaning", "Handles missing values without crashing")
def _():
    out = clean_text(None)
    return isinstance(out, str), repr(out)

# --------------------------------------------------------------- Saved model
@test("Saved model", "Model and vectorizer load")
def _():
    ok = hasattr(website.model, "predict_proba") and hasattr(website.vectorizer, "transform")
    return ok, f"{type(website.model).__name__}, {type(website.vectorizer).__name__}"


@test("Saved model", f"Vectorizer has {MAX_FEATURES} words")
def _():
    n = len(website.vectorizer.get_feature_names_out())
    return n == MAX_FEATURES, f"{n} words"


@test("Saved model", "Model predicts the two classes 0 (Safe) and 1 (Phishing)")
def _():
    classes = [int(c) for c in website.model.classes_]
    return classes == [0, 1], str(classes)


@test("Saved model", "Probabilities are between 0% and 100%")
def _():
    scores = [predict(t)[1] for t in PHISHING_EMAILS + SAFE_EMAILS]
    return all(0 <= s <= 100 for s in scores), str(scores)


for i, email in enumerate(PHISHING_EMAILS, start=1):
    @test("Model predictions", f"Clear phishing email {i} is flagged as Phishing")
    def _(email=email):
        result, score = predict(email)
        return result == "Phishing", f"{result} ({score}%)"

for i, email in enumerate(SAFE_EMAILS, start=1):
    @test("Model predictions", f"Clear safe email {i} is marked Safe")
    def _(email=email):
        result, score = predict(email)
        return result == "Safe", f"{result} ({score}%)"

# ------------------------------------------------------------------- Website
@test("Website", "Home page loads with the email form")
def _():
    r = client.get("/")
    html = r.get_data(as_text=True)
    return r.status_code == 200 and 'name="email_text"' in html, f"status {r.status_code}"


@test("Website", "Phishing email shows 'Result: Phishing' and a probability")
def _():
    html = post(PHISHING_EMAILS[0]).get_data(as_text=True)
    return "Result: Phishing" in html and "Phishing probability" in html, "result shown"


@test("Website", "Safe email shows 'Result: Safe'")
def _():
    html = post(SAFE_EMAILS[0]).get_data(as_text=True)
    return "Result: Safe" in html, "result shown"


@test("Website", "Empty box shows a friendly message")
def _():
    r = post("")
    ok = r.status_code == 200 and "Please paste some email text first." in r.get_data(as_text=True)
    return ok, f"status {r.status_code}"


@test("Website", "Numbers and symbols only shows a friendly message")
def _():
    html = post("12345 !!! ???").get_data(as_text=True)
    return "Please paste some email text first." in html, "message shown"


@test("Website", "Pasted HTML/script is shown as text, not run")
def _():
    html = post("<script>alert(1)</script> verify your account").get_data(as_text=True)
    return "&lt;script&gt;" in html and "<script>alert(1)</script>" not in html, "escaped"


@test("Website", "Very long email (100,000 characters) still works")
def _():
    r = post("please read this message " * 4000)
    return r.status_code == 200 and "Result:" in r.get_data(as_text=True), f"status {r.status_code}"


@test("Website", "Email over 1 MB is refused with a message")
def _():
    r = post("a" * 1_200_000)
    ok = r.status_code == 413 and "too long" in r.get_data(as_text=True)
    return ok, f"status {r.status_code}"


@test("Website", "/data page loads with the model scores")
def _():
    r = client.get("/data")
    html = r.get_data(as_text=True)
    return r.status_code == 200 and "Accuracy" in html and "Confusion matrix" in html, \
        f"status {r.status_code}"


@test("Website", "Unknown page returns 404")
def _():
    r = client.get("/this-page-does-not-exist")
    return r.status_code == 404, f"status {r.status_code}"


@test("Website", "Result shows 'Why this result?' with the words that mattered")
def _():
    html = post(PHISHING_EMAILS[1]).get_data(as_text=True)
    return "Why this result?" in html and "Words pointing to phishing" in html, "explanation shown"


@test("Website", "Scan report lists warning signs (urgency, password request, links)")
def _():
    html = post(PHISHING_EMAILS[2]).get_data(as_text=True)
    found = [t for t in ("Urgent or threatening language", "Asks for passwords",
                         "Contains 1 link") if t in html]
    return len(found) == 3, ", ".join(found)


@test("Website", "How it works and About pages load")
def _():
    codes = [client.get(p).status_code for p in ("/how-it-works", "/about")]
    return codes == [200, 200], str(codes)


@test("Website", "Chart images are served, other files are not")
def _():
    known = client.get("/charts/confusion_matrix.png").status_code
    other = client.get("/charts/prediction_log.csv").status_code
    return known == 200 and other == 404, f"chart {known}, csv {other}"


# -------------------------------------------------------------------- Uploads
SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_emails")


def upload(*files):
    """files = (filename, bytes) pairs. Returns the page HTML and status."""
    data = {"email_files": [(io.BytesIO(content), name) for name, content in files]}
    r = client.post("/upload", data=data, content_type="multipart/form-data")
    return r.get_data(as_text=True), r.status_code


def sample(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        return name, f.read()


@test("Uploads", "A phishing .eml file is read and flagged as Phishing")
def _():
    html, code = upload(sample("phishing_paypal.eml"))
    ok = code == 200 and "Result: Phishing" in html and "Your account has been limited" in html
    return ok, f"status {code}"


@test("Uploads", "A safe .eml file (plain + HTML parts) is marked Safe")
def _():
    html, code = upload(sample("safe_meeting.eml"))
    return code == 200 and "Result: Safe" in html, f"status {code}"


@test("Uploads", "A .txt file is checked")
def _():
    html, code = upload(sample("phishing_prize.txt"))
    return code == 200 and "Result: Phishing" in html, f"status {code}"


@test("Uploads", "An .html file is read as text, without running scripts")
def _():
    page = b"<html><script>alert(1)</script><body><p>Verify your password now</p></body></html>"
    html, code = upload(("email.html", page))
    return code == 200 and "Result:" in html and "alert(1)" not in html, f"status {code}"


@test("Uploads", "Several files at once give a results table")
def _():
    html, code = upload(sample("phishing_paypal.eml"), sample("safe_meeting.eml"),
                        sample("phishing_prize.txt"), sample("safe_lecture_notes.txt"))
    ok = code == 200 and "emails checked" in html and html.count('class="tag Phishing"') >= 2
    return ok, f"status {code}"


@test("Uploads", "A labelled CSV shows the model's accuracy")
def _():
    html, code = upload(sample("test_emails.csv"))
    ok = code == 200 and "accuracy (" in html and "Real label" in html
    return ok, f"status {code}"


@test("Uploads", "A CSV without a text column gives a friendly message")
def _():
    html, code = upload(("numbers.csv", b"a,b\n1,2\n3,4\n"))
    return code == 200 and "No email text column" in html, f"status {code}"


@test("Uploads", "Unsupported file types are refused with a message")
def _():
    html, code = upload(("virus.exe", b"MZ..."))
    return code == 200 and "virus.exe" in html and "be checked" in html, f"status {code}"


@test("Uploads", "Submitting without a file gives a friendly message")
def _():
    r = client.post("/upload", data={}, content_type="multipart/form-data")
    return "Please choose at least one file" in r.get_data(as_text=True), f"status {r.status_code}"


@test("Website", "Each check is logged without saving the email text")
def _():
    marker = "uniquewordxyz"
    post(f"Verify your account now {marker} http://example.com")
    with open(temp_log, encoding="utf-8") as f:
        content = f.read()
    rows = content.strip().splitlines()
    ok = rows[0].startswith("timestamp,result") and len(rows) >= 2 and marker not in content
    return ok, f"{len(rows) - 1} rows logged, email text saved: {marker in content}"

# ------------------------------------------------------- Known limitations
@test("Known limitation", "Casual personal message (dataset has few of these)", known_limitation=True)
def _():
    result, score = predict("Hey mum, I'll be home for dinner on Sunday. Can you save me some "
                            "of that lasagne? Love, Alex")
    return result == "Safe", f"{result} ({score}%)"


@test("Known limitation", "Adding a link should not make an email look safer", known_limitation=True)
def _():
    text = "Your account has been locked. Please confirm your details to restore access."
    _, without_link = predict(text)
    _, with_link = predict(text + " http://secure-check.example.com")
    return with_link >= without_link, f"without link {without_link}%, with link {with_link}%"


# ------------------------------------------------------------------- Run all
def main():
    print(f"Running {len(tests)} tests...\n")
    rows = []
    failed = 0
    for number, (category, name, func, known) in enumerate(tests, start=1):
        start = time.perf_counter()
        try:
            passed, detail = func()
        except Exception as e:          # a crash counts as a failure
            passed, detail = False, f"ERROR: {type(e).__name__}: {e}"
        ms = (time.perf_counter() - start) * 1000

        if known:
            status = "INFO"
        else:
            status = "PASS" if passed else "FAIL"
            failed += not passed
        print(f"  [{status}] {category}: {name}  ->  {detail}")
        rows.append([number, category, name, status, detail, round(ms, 1)])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "functional_test_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        run_at = datetime.now().isoformat(timespec="seconds")
        writer.writerow(["Test #", "Category", "Test", "Status", "Detail", "Time (ms)", "Run at"])
        writer.writerows(row + [run_at] for row in rows)

    counted = sum(1 for r in rows if r[3] != "INFO")
    print(f"\n{counted - failed} of {counted} tests passed"
          + (f", {failed} FAILED" if failed else "") + ".")
    print("Saved", out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
