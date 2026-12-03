"""
STEP 1 - Clean the raw dataset.

Reads:  data/Phishing_Email.csv   (raw Kaggle dataset)
Writes: data/cleaned_emails.csv   (cleaned text + 0/1 label)

Run:    python clean_data.py
"""
import os
import sys

import pandas as pd

from config import RAW_DATA_FILE, CLEAN_DATA_FILE, DATA_DIR, LABELS
from text_cleaning import clean_text

# 0. Make sure the raw dataset is there
if not os.path.exists(RAW_DATA_FILE):
    sys.exit(
        f"Could not find {RAW_DATA_FILE}\n"
        "Download Phishing_Email.csv from Kaggle and put it in the 'data' folder."
    )

# 1. Load the raw Kaggle dataset
data = pd.read_csv(RAW_DATA_FILE)
print("Raw emails:", len(data))

# 2. Drop the leftover index column (if it is there)
data = data.drop(columns=["Unnamed: 0"], errors="ignore")

# 3. Drop rows with missing text
before = len(data)
data = data.dropna(subset=["Email Text"])
print("Empty emails removed:", before - len(data))

# 4. Drop exact duplicate emails
before = len(data)
data = data.drop_duplicates(subset=["Email Text"])
print("Duplicates removed:", before - len(data))

# 5. Convert labels to numbers: Safe = 0, Phishing = 1
data["label"] = data["Email Type"].map(LABELS)
data = data.dropna(subset=["label"])          # drop any row with an unknown label
data["label"] = data["label"].astype(int)

# 6. Clean the text (same function the website uses)
data["clean_text"] = data["Email Text"].apply(clean_text)

# 7. Drop emails that became empty after cleaning
data = data[data["clean_text"] != ""]

# 8. Save the cleaned dataset
os.makedirs(DATA_DIR, exist_ok=True)
data[["clean_text", "label"]].to_csv(CLEAN_DATA_FILE, index=False)

print("\nFinal size:", data.shape)
print("\nLabel counts (0 = Safe, 1 = Phishing):")
print(data["label"].value_counts())
print("\nExample cleaned email:")
print(data["clean_text"].iloc[0][:300])
print("\nSaved", CLEAN_DATA_FILE)
print("Next step: python train_model.py")
