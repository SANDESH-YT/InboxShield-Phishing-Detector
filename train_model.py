"""
STEP 2 - Train the phishing detection model.

Reads:  data/cleaned_emails.csv   (made by clean_data.py)
Writes: model/model.pkl           (trained Logistic Regression model)
        model/vectorizer.pkl      (TF-IDF vectorizer that turns text into numbers)

Run:    python train_model.py
"""
import os
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split

from config import (
    CLEAN_DATA_FILE, MODEL_DIR, MODEL_FILE, VECTORIZER_FILE,
    TEST_SIZE, RANDOM_STATE, MAX_FEATURES
)

# 0. Make sure the cleaned dataset is there
if not os.path.exists(CLEAN_DATA_FILE):
    sys.exit(f"Could not find {CLEAN_DATA_FILE}\nRun this first: python clean_data.py")

# 1. Load the cleaned data
data = pd.read_csv(CLEAN_DATA_FILE)
data = data.dropna(subset=["clean_text"])

X = data["clean_text"]
y = data["label"]

# 2. Split: 80% train, 20% test (stratify keeps the class balance equal)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print("Training emails:", len(X_train))
print("Testing emails: ", len(X_test))

# 3. TF-IDF: turn text into numbers (fit on training data only)
vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("TF-IDF matrix shape:", X_train_tfidf.shape)

# 4. Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 5. Evaluate on the unseen test set
y_pred = model.predict(X_test_tfidf)

print("\nRESULTS")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1-score :", round(f1_score(y_test, y_pred), 4))

print("\nCONFUSION MATRIX (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, y_pred))

print("\nFULL REPORT:")
print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

# 6. Save the trained model and vectorizer for the website
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, MODEL_FILE)
joblib.dump(vectorizer, VECTORIZER_FILE)
print("\nSaved", MODEL_FILE)
print("Saved", VECTORIZER_FILE)
print("Next step: python app.py   then open http://127.0.0.1:5000")
