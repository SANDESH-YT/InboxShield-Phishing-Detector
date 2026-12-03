"""
Settings shared by every part of the project.

All file paths live here, so if you move a file you only change it in one place.
Paths are built from this file's own folder, so the scripts work no matter
which folder you run them from.
"""
import os

# Project folder (the folder this file is in)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data files
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_FILE = os.path.join(DATA_DIR, "Phishing_Email.csv")      # downloaded from Kaggle
CLEAN_DATA_FILE = os.path.join(DATA_DIR, "cleaned_emails.csv")    # made by clean_data.py

# Trained model files (made by train_model.py, used by app.py)
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_FILE = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_FILE = os.path.join(MODEL_DIR, "vectorizer.pkl")

# Website page templates
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

# Website name and tagline, shown in the header, footer and browser tab.
# Change them here to rename the whole site.
SITE_NAME = "InboxShield"
SITE_TAGLINE = "Phishing Email Detector"

# Results: charts, model comparison, test results, security reports, prediction log
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PREDICTION_LOG_FILE = os.path.join(RESULTS_DIR, "prediction_log.csv")

# Training settings (train_model.py and the /data page both use these,
# so the scores on the website match the scores the training script prints)
TEST_SIZE = 0.2          # 20% of emails are kept back for testing
RANDOM_STATE = 42        # fixed seed, so the split is the same every time
MAX_FEATURES = 5000      # how many words TF-IDF keeps

# Labels: what the numbers in the "label" column mean
LABELS = {"Safe Email": 0, "Phishing Email": 1}
