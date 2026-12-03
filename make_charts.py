"""
STEP 5 (optional) - Charts of the data and the trained model.

Reads:  data/cleaned_emails.csv, model/model.pkl, model/vectorizer.pkl
Writes: results/class_balance.png     - how many safe vs phishing emails
        results/confusion_matrix.png  - right and wrong answers on the test emails
        results/top_words.png         - words that push the model towards each answer

Uses the same test split as train_model.py, so the numbers match.

Run:    python make_charts.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from config import (
    CLEAN_DATA_FILE, MODEL_FILE, VECTORIZER_FILE, RESULTS_DIR, TEST_SIZE, RANDOM_STATE
)
from chart_style import (
    plt, SAFE_COLOR, PHISHING_COLOR, BLUE_SCALE, TEXT, TEXT_SECONDARY, subtitle
)

for path in (CLEAN_DATA_FILE, MODEL_FILE, VECTORIZER_FILE):
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}\nRun python clean_data.py and python train_model.py first.")
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_csv(CLEAN_DATA_FILE).dropna(subset=["clean_text"])
model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)

# ------------------------------------------------------------ 1. Class balance
safe = int((data["label"] == 0).sum())
phishing = int((data["label"] == 1).sum())
total = safe + phishing

fig, ax = plt.subplots(figsize=(8, 3.2))
bars = ax.barh(["Phishing", "Safe"], [phishing, safe],
               color=[PHISHING_COLOR, SAFE_COLOR], height=0.55, zorder=3)
ax.bar_label(bars, labels=[f"{phishing:,}  ({phishing / total:.1%})",
                           f"{safe:,}  ({safe / total:.1%})"],
             padding=6, color=TEXT)
ax.set_xlim(0, safe * 1.3)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.set_xlabel("Number of emails")
ax.xaxis.grid(True, zorder=0)
ax.tick_params(axis="y", length=0, labelsize=12, labelcolor=TEXT)
ax.set_title("Class balance", pad=28)
subtitle(ax, f"{total:,} emails after cleaning. There are more safe emails than phishing ones.")
fig.savefig(os.path.join(RESULTS_DIR, "class_balance.png"))
plt.close(fig)

# ------------------------------------------------------- 2. Confusion matrix
_, X_test, _, y_test = train_test_split(
    data["clean_text"], data["label"],
    test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data["label"]
)
y_pred = model.predict(vectorizer.transform(X_test))
cm = confusion_matrix(y_test, y_pred)

blues = LinearSegmentedColormap.from_list("blues", BLUE_SCALE)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm, cmap=blues, vmin=0, vmax=cm.max())
names = [["Correct: safe", "False alarm"], ["Missed phishing", "Correct: phishing"]]
for i in range(2):
    for j in range(2):
        dark = cm[i, j] > cm.max() * 0.5
        color = "white" if dark else TEXT
        ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center",
                fontsize=22, fontweight="bold", color=color)
        ax.text(j, i + 0.18, names[i][j], ha="center", va="center", fontsize=10, color=color)
ax.set_xticks([0, 1], ["Safe", "Phishing"])
ax.set_yticks([0, 1], ["Safe", "Phishing"])
ax.set_xlabel("What the model predicted")
ax.set_ylabel("What the email really was")
ax.tick_params(length=0, labelsize=11, labelcolor=TEXT)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_title("Confusion matrix", pad=28)
subtitle(ax, f"Logistic Regression on {len(y_test):,} test emails it never saw.")
fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
plt.close(fig)

# --------------------------------------------------------------- 3. Top words
words = vectorizer.get_feature_names_out()
weights = model.coef_[0]
order = weights.argsort()
n = 15
top_phish = order[::-1][:n]
top_safe = order[:n]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 6.5))
for ax, idx, color, title in [
    (ax1, top_phish, PHISHING_COLOR, "Point towards phishing"),
    (ax2, top_safe, SAFE_COLOR, "Point towards safe"),
]:
    vals = np.abs(weights[idx])[::-1]
    labels = [words[i] for i in idx][::-1]
    bars = ax.barh(labels, vals, color=color, height=0.65, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=4,
                 fontsize=9, color=TEXT_SECONDARY)
    ax.set_xlim(0, vals.max() * 1.18)
    ax.xaxis.grid(True, zorder=0)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=TEXT)
    ax.set_xlabel("Strength (size of the model's weight)")
    ax.set_title(title, fontsize=12, pad=10)
fig.suptitle("Words the model relies on most", x=0.01, ha="left",
             fontsize=14, fontweight="bold", y=1.03)
fig.text(0.01, 0.975, '"url" stands for any link and "emailaddr" for any email address. '
         'Words like "enron" and "vince" show the safe emails mostly come from one company.',
         color=TEXT_SECONDARY, fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "top_words.png"))
plt.close(fig)

print("Saved results/class_balance.png, confusion_matrix.png, top_words.png")
