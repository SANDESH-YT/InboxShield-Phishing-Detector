"""
Text cleaning shared by clean_data.py (training) and app.py (website).

Both MUST use this same function: the model only understands text that was
cleaned exactly the way its training emails were.
"""
import re


def clean_text(text):
    """Clean one email so it matches the text the model was trained on."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)   # replace links
    text = re.sub(r"\S+@\S+", " emailaddr ", text)    # replace email addresses
    text = re.sub(r"[^a-z\s]", " ", text)             # keep letters only
    text = re.sub(r"\s+", " ", text).strip()          # tidy spaces
    return text
