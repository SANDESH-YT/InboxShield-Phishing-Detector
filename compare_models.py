"""
STEP 4 (optional) - Compare different models on the same data.

Trains three common text classifiers with the same TF-IDF features and the
same 80/20 split as train_model.py, then compares them:
  * Naive Bayes           - simple and very fast, a classic for spam/phishing
  * Logistic Regression   - the model the website uses (train_model.py)
  * Linear SVM            - often the strongest for text

Each model is checked two ways:
  1. 5-fold cross-validation on the training emails (how stable it is)
  2. The 20% test emails it never saw (the final score)

Reads:  data/cleaned_emails.csv
Writes: results/model_comparison.csv
        results/model_comparison.png
        results/calibration_results.csv
        results/calibration_curve.png

This script does NOT change model/model.pkl. The website keeps using the
Logistic Regression model from train_model.py.

Run:    python compare_models.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss
)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from config import CLEAN_DATA_FILE, RESULTS_DIR, TEST_SIZE, RANDOM_STATE, MAX_FEATURES
from chart_style import plt, MODEL_COLORS, TEXT, TEXT_SECONDARY, AXIS, subtitle

if not os.path.exists(CLEAN_DATA_FILE):
    sys.exit(f"Could not find {CLEAN_DATA_FILE}\nRun this first: python clean_data.py")
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Load data and make the same split as train_model.py
data = pd.read_csv(CLEAN_DATA_FILE).dropna(subset=["clean_text"])
X_train, X_test, y_train, y_test = train_test_split(
    data["clean_text"], data["label"],
    test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["label"]
)
print("Training emails:", len(X_train), "| Testing emails:", len(X_test))


def tfidf():
    return TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english")


# 2. The models. Each one is a pipeline (TF-IDF + classifier) so that during
#    cross-validation the TF-IDF is fitted only on each training fold.
#    LinearSVC has no probabilities, so it is wrapped in CalibratedClassifierCV.
models = {
    "Naive Bayes": make_pipeline(tfidf(), MultinomialNB()),
    "Logistic Regression": make_pipeline(tfidf(), LogisticRegression(max_iter=1000)),
    "Linear SVM": make_pipeline(tfidf(), CalibratedClassifierCV(LinearSVC(), cv=3)),
}

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
probabilities = {}

# A "baseline" that always guesses the most common class (Safe).
# Any real model must beat this to be worth anything.
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
base_pred = baseline.predict(X_test)
rows.append({
    "Model": "Baseline (always Safe)",
    "CV F1 mean": np.nan, "CV F1 std": np.nan,
    "Accuracy": accuracy_score(y_test, base_pred),
    "Precision": precision_score(y_test, base_pred, zero_division=0),
    "Recall": recall_score(y_test, base_pred),
    "F1": f1_score(y_test, base_pred),
    "ROC AUC": 0.5,
    "Brier score": np.nan,
    "Missed phishing": int(((y_test == 1) & (base_pred == 0)).sum()),
    "False alarms": int(((y_test == 0) & (base_pred == 1)).sum()),
    "Train time (s)": 0.0,
})

for name, model in models.items():
    print(f"\n{name}")
    cv_f1 = cross_val_score(model, X_train, y_train, cv=folds, scoring="f1")
    print(f"  5-fold CV F1: {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    probabilities[name] = y_prob

    row = {
        "Model": name,
        "CV F1 mean": cv_f1.mean(),
        "CV F1 std": cv_f1.std(),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC AUC": roc_auc_score(y_test, y_prob),
        "Brier score": brier_score_loss(y_test, y_prob),
        "Missed phishing": int(((y_test == 1) & (y_pred == 0)).sum()),
        "False alarms": int(((y_test == 0) & (y_pred == 1)).sum()),
        "Train time (s)": train_time,
    }
    rows.append(row)
    print(f"  Test: accuracy {row['Accuracy']:.4f}, precision {row['Precision']:.4f}, "
          f"recall {row['Recall']:.4f}, F1 {row['F1']:.4f}, ROC AUC {row['ROC AUC']:.4f}")

# 3. Save the comparison table
results = pd.DataFrame(rows)
results.round(4).to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
print("\nMODEL COMPARISON (test set)")
print(results[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC",
               "Missed phishing", "False alarms"]].round(4).to_string(index=False))

best = results.iloc[1:].sort_values("F1", ascending=False).iloc[0]
print(f"\nBest F1 on the test set: {best['Model']} ({best['F1']:.4f})")

# 4. Chart: grouped bars, one group per metric, one bar per model
names = list(models)
metrics = ["Accuracy", "Precision", "Recall", "F1"]
real = results.set_index("Model").loc[names]

fig, ax = plt.subplots(figsize=(10, 5.5))
width = 0.26
x = np.arange(len(metrics))
for i, name in enumerate(names):
    values = real.loc[name, metrics].values * 100
    bars = ax.bar(x + (i - 1) * width, values, width - 0.02,
                  color=MODEL_COLORS[i], label=name, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3,
                 fontsize=9, color=TEXT)
ax.set_xticks(x, metrics)
ax.set_ylim(80, 100.9)
ax.set_ylabel("Score on test emails (%)")
ax.yaxis.grid(True, zorder=0)
ax.set_title("Model comparison", pad=28)
subtitle(ax, f"Same TF-IDF features and the same {len(y_test):,} test emails. "
             "The y-axis starts at 80% to show the differences.")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
fig.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"))
plt.close(fig)

# 5. Calibration: when a model says "80% phishing", is it right about 80% of the time?
cal_rows = []
fig, ax = plt.subplots(figsize=(7, 6.5))
ax.plot([0, 1], [0, 1], linestyle="--", color=AXIS, linewidth=1.5,
        label="Perfectly calibrated", zorder=2)
for i, name in enumerate(names):
    frac_pos, mean_pred = calibration_curve(y_test, probabilities[name], n_bins=10)
    ax.plot(mean_pred, frac_pos, marker="o", markersize=7, linewidth=2,
            color=MODEL_COLORS[i], markeredgecolor="white", markeredgewidth=1.5,
            label=f"{name} (Brier {brier_score_loss(y_test, probabilities[name]):.3f})",
            zorder=3)
    for p, f in zip(mean_pred, frac_pos):
        cal_rows.append({"Model": name, "Predicted probability (bin mean)": round(p, 4),
                         "Actual phishing fraction": round(f, 4)})
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Phishing probability the model gave")
ax.set_ylabel("Share of those emails that really were phishing")
ax.grid(True, zorder=0)
ax.set_title("Calibration curve", pad=28)
subtitle(ax, "Closer to the dashed line = the probability shown on the website is more trustworthy.")
ax.legend(loc="upper left", fontsize=9.5)
fig.savefig(os.path.join(RESULTS_DIR, "calibration_curve.png"))
plt.close(fig)
pd.DataFrame(cal_rows).to_csv(os.path.join(RESULTS_DIR, "calibration_results.csv"), index=False)

print("\nSaved results/model_comparison.csv, model_comparison.png,")
print("      results/calibration_results.csv, calibration_curve.png")
