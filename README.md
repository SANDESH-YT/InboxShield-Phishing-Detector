# InboxShield: Phishing Email Detector

<img src="static/logo-full.svg" alt="InboxShield logo" height="56">

A website that checks whether an email is **Phishing (fake)** or **Safe (real)**.
You paste the email text into the page, or upload email files from your
computer, and a machine learning model trained on about 17,500 real emails
gives its answer with a phishing probability and the words that led to it.

## Project structure

Files are listed in the order you use them.

```
EmailPhisingDatasets/
│
├── README.md            ← this file
├── requirements.txt     ← Python packages the website needs
├── requirements-dev.txt ← extra tools for charts and security scans
├── config.py            ← all file paths and training settings in one place
├── text_cleaning.py     ← cleans email text (shared by training and the website)
├── email_reader.py      ← reads uploaded .eml / .txt / .html / .csv files
├── warning_signs.py     ← simple rule checks shown in the scan report
├── chart_style.py       ← shared colors and fonts for every chart
│
├── clean_data.py        ← STEP 1: cleans the raw dataset
├── train_model.py       ← STEP 2: trains and tests the model, saves it
├── app.py               ← STEP 3: runs the website
├── compare_models.py    ← STEP 4 (optional): compares 3 models
├── make_charts.py       ← STEP 5 (optional): charts of the data and model
├── test_project.py      ← STEP 6 (optional): automatic tests
├── export_to_excel.py   ← optional: saves both datasets to one Excel file
│
├── data/
│   ├── Phishing_Email.csv   ← raw dataset (from Kaggle)
│   ├── cleaned_emails.csv   ← made by clean_data.py
│   └── phishing_emails.xlsx ← made by export_to_excel.py
│
├── model/
│   ├── model.pkl            ← trained model, made by train_model.py
│   └── vectorizer.pkl       ← TF-IDF vectorizer, made by train_model.py
│
├── results/
│   ├── model_comparison.csv / .png    ← compare_models.py
│   ├── calibration_curve.png          ← compare_models.py
│   ├── calibration_results.csv        ← compare_models.py
│   ├── class_balance.png              ← make_charts.py
│   ├── confusion_matrix.png           ← make_charts.py
│   ├── top_words.png                  ← make_charts.py
│   ├── functional_test_results.csv    ← test_project.py
│   ├── bandit_report.txt              ← security scan of the code
│   ├── pip_audit_report.txt           ← security scan of the packages
│   └── prediction_log.csv             ← app.py logs each check (no email text)
│
├── sample_emails/           ← example files to try the upload feature
│   ├── phishing_paypal.eml, safe_meeting.eml
│   ├── phishing_prize.txt, safe_lecture_notes.txt
│   └── test_emails.csv      ← 10 labelled emails (shows accuracy)
│
├── static/
│   ├── style.css            ← the look of every page
│   ├── logo.svg             ← logo icon (also the browser tab icon)
│   └── logo-full.svg        ← logo with the name, for reports and slides
│
└── templates/
    ├── base.html            ← shared layout: navigation bar and footer
    ├── index.html           ← home page: the email checker (paste or upload)
    ├── how_it_works.html    ← /how-it-works: how the model decides
    ├── data.html            ← /data: dataset, scores, model comparison, charts
    ├── about.html           ← /about: project, limitations, privacy
    └── 404.html             ← shown for pages that don't exist
```

## Setup (one time)

You need Python 3 installed.

The dataset isn't included in this repository (it's 52 MB and belongs to the
Kaggle author). Download **Phishing_Email.csv** from
[Kaggle](https://www.kaggle.com/datasets/subhajournal/phishingemails) and put
it in the `data/` folder. The trained model is already in `model/`, so
`python app.py` works without it; only the `/data` page and the training
scripts need the dataset.

```
pip install -r requirements.txt
```

## How to run

From inside the project folder:

```
python clean_data.py      # step 1: makes data/cleaned_emails.csv
python train_model.py     # step 2: makes model/model.pkl and model/vectorizer.pkl
python app.py             # step 3: starts the website
```

Then open **http://127.0.0.1:5000** in your browser.

- Steps 1 and 2 only need to be run once. Run them again only if you change
  the data or the cleaning or training code. The trained model is already in
  `model/`, so you can go straight to `python app.py`.
- Keep the terminal open while you use the website. Press `Ctrl + C` to stop it.
- Don't open `templates/index.html` by double-clicking it. The page only works
  when Flask serves it.
- Debug mode is off by default. To turn it on while you are changing the code
  (detailed error pages, auto-reload): `$env:FLASK_DEBUG = "1"; python app.py`

## Results, charts and tests (optional)

```
pip install -r requirements-dev.txt
python compare_models.py   # step 4: compares Naive Bayes, Logistic Regression, Linear SVM
python make_charts.py      # step 5: class balance, confusion matrix, top words charts
python test_project.py     # step 6: 40 automatic tests, saves the results
```

Security scans:

```
python -m bandit -r . -f txt -o results/bandit_report.txt
python -m pip_audit -r requirements.txt
```

Every check made on the website (pasted text and uploaded email files, but not
rows of an uploaded CSV) is added to `results/prediction_log.csv` (time,
answer, probability, word count). The email text is **not** saved.

## Excel version of the data (optional)

```
python export_to_excel.py
```

This makes `data/phishing_emails.xlsx` with three sheets:

| Sheet | Contents |
|---|---|
| Summary | Email counts, safe/phishing split, and lengths, all as Excel formulas |
| Raw Emails | All 18,650 original emails with their label |
| Cleaned Emails | The 17,535 cleaned emails the model was trained on |

An Excel cell holds at most 32,767 characters, so 44 very long raw emails (38
cleaned) are cut to fit and marked "Yes" in the Truncated column. The CSV files
keep the full text, and the website and model only use the CSV files, so this
doesn't affect the model.

## Website pages

| Page | What it does |
|---|---|
| `/` | The scanner. **Paste text** or **Upload files**, then get a **scan report**: a risk gauge, Phishing or Safe, "Why this result?" (the words that pushed the answer each way) and "Warning signs" (simple rule checks for urgency, password requests, prizes, generic greetings and links; these never change the model's verdict). Also has How it works, features, test scores, warning signs and FAQ. |
| `/how-it-works` | Step-by-step explanation: cleaning, TF-IDF, Logistic Regression, training/testing and what the scores mean. |
| `/data` | Dataset size, the safe/phishing split, test scores, confusion matrix, top words, model comparison, the charts from `results/`, and example emails. |
| `/about` | The project, tools used, limitations, privacy and future improvements. |

### Uploading files

| File | What happens |
|---|---|
| `.eml` | A saved email. The subject, sender and body are read (HTML emails are turned into text). Gmail: ⋮ > *Download message*. Outlook: drag the email to the desktop, or *File > Save As > Text Only*. |
| `.txt` / `.html` | The text is checked as one email. |
| several files | Up to 100 at once. You get a results table. |
| `.csv` | Many emails, one per row. The text column is found by name (`Email Text`, `text`, `body`, `message`...). If there is a label column (`Email Type` or `label`), the page also shows the accuracy, missed phishing emails and false alarms. |

Results tables can be downloaded as a CSV. Try the files in `sample_emails/`.
Uploads are limited to 60 MB, so even the full `Phishing_Email.csv` can be
uploaded. Uploaded files are never saved.

## How it works

1. **Cleaning** (`text_cleaning.py`): the text is lowercased, links become the
   word `url`, email addresses become `emailaddr`, and everything except letters
   is removed.
2. **TF-IDF**: turns each email into numbers by scoring how important each word
   is, keeping the 5,000 most useful words and ignoring common words like "the".
3. **Logistic Regression**: learns which words point towards phishing and which
   towards safe, then gives a probability for each new email.

The website runs the pasted email through exactly the same cleaning and TF-IDF
steps before asking the model, which is why `text_cleaning.py` is shared.

## Dataset

- **Phishing_Email.csv**: a public Kaggle phishing email dataset, with columns
  `Email Text` and `Email Type` (`Safe Email` or `Phishing Email`).
- 18,650 emails in the raw file. After removing 16 empty emails and 1,097
  duplicates, **17,535** remain: 10,979 safe (62.6%) and 6,556 phishing (37.4%).
- 80% of the emails (14,028) are used for training and 20% (3,507) for testing.

## Results (on the 3,507 test emails)

| Metric | Score | Meaning |
|---|---|---|
| Accuracy | 97.2% | answers that were right |
| Precision | 97.5% | emails flagged as phishing that really were phishing |
| Recall | 95.0% | real phishing emails that were caught |
| F1-score | 96.2% | precision and recall combined |

Confusion matrix: 32 safe emails were wrongly flagged as phishing, and 66
phishing emails were missed.

### Model comparison (`compare_models.py`)

All models use the same TF-IDF features and the same test emails. "CV F1" is
the average F1 over 5-fold cross-validation on the training emails.

| Model | CV F1 | Accuracy | Precision | Recall | F1 | Missed phishing | False alarms |
|---|---|---|---|---|---|---|---|
| Baseline (always says Safe) | – | 62.6% | 0.0% | 0.0% | 0.0% | 1,311 | 0 |
| Naive Bayes | 94.7% | 96.5% | 97.0% | 93.5% | 95.2% | 85 | 38 |
| **Logistic Regression** (used by the website) | 96.2% | 97.2% | 97.5% | 95.0% | 96.2% | 66 | 32 |
| Linear SVM | 96.9% | 97.7% | 97.3% | 96.6% | 97.0% | 44 | 35 |

Linear SVM scored best and missed the fewest phishing emails. Its
probabilities were also the most trustworthy (lowest Brier score, 0.017 vs
0.028; see `results/calibration_curve.png`). Logistic Regression is still
used by the website because it is simpler to explain, and its word weights
can be shown directly (`results/top_words.png`).

### Tests and security

- `test_project.py`: 40 of 40 tests pass (text cleaning, saved model,
  predictions, every page, and file uploads). Two known limitations are
  recorded as INFO.
- `bandit`: no security issues found in the code.
- `pip-audit`: no known vulnerabilities in the required packages.

## Limitations

- **Links make an email look safer, not riskier.** In this dataset, real links
  appear far more often in safe emails (3,345) than in phishing ones (794), so
  the model learned that `url` means *safe*. Adding a link to a suspicious
  "account locked" message drops it from 72.5% to 35.7% phishing.
- Many safe emails in the dataset come from the Enron company email archive,
  so words like "enron" and "vince" push the model towards *safe*. Short,
  casual personal messages (for example "Hey mum, I'll be home for dinner")
  can be wrongly flagged as phishing.
- The model only looks at words. It does not check where a link really goes,
  who sent the email, or attachments.
- It's a student project. Don't rely on it to judge real emails.

## Troubleshooting

| Error | Fix |
|---|---|
| `The trained model was not found` | Run `python clean_data.py` then `python train_model.py`. |
| `Could not find ...Phishing_Email.csv` | Download it from [Kaggle](https://www.kaggle.com/datasets/subhajournal/phishingemails) and put it in the `data/` folder. |
| `ModuleNotFoundError: No module named 'flask'` (or pandas, sklearn) | Run `pip install -r requirements.txt`. |
| `TemplateNotFound: index.html` | Make sure `templates/index.html` exists next to `app.py`. |
| Port 5000 already in use | Another copy of the website is still running. Close that terminal, or stop it in Task Manager (python.exe). |
| Warning about an "InconsistentVersionWarning" when loading the model | Your scikit-learn version differs from the one used for training. Run `python train_model.py` again. |

## Name and logo

The site is called **InboxShield**. To rename it, change `SITE_NAME` and
`SITE_TAGLINE` in `config.py`. The logo (an envelope inside a shield) was
drawn for this project as SVG files in `static/`, so it is free to use in
your report and slides. `logo-full.svg` opens in any browser and can be
inserted into Word or PowerPoint.
