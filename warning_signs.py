"""
Simple rule-based warning signs shown next to the model's answer (used by app.py).

These rules do NOT change the model's verdict. They point out common phishing
signs that a person can check for themselves, which makes the result easier
to understand. The verdict always comes from the machine learning model.
"""
import re

LINK = re.compile(r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+)", re.IGNORECASE)
IP_LINK = re.compile(r"https?://\d{1,3}(\.\d{1,3}){3}", re.IGNORECASE)

RULES = [
    ("Urgent or threatening language",
     "Pressure to act fast is the most common phishing trick.",
     r"\b(urgent|immediately|within \d+ ?(hours|hrs|days)|suspend(ed)?|act now|final (notice|warning)"
     r"|expires? (today|soon)|right away|as soon as possible|account (will be )?(closed|locked|limited))\b"),
    ("Asks for passwords or personal details",
     "Real companies don't ask for passwords, card numbers or logins by email.",
     r"\b(password|passcode|pin|bank details|card (number|details)|credit card|social security|ssn"
     r"|login details|verify your (account|identity)|confirm your (account|identity|details|information))\b"),
    ("Prize, money or free offer",
     "Offers that seem too good to be true usually are.",
     r"\b(you (have )?won|winner|prize|lottery|free gift|gift card|claim your|refund|inheritance"
     r"|million (dollars|usd)|cash reward|selected to receive)\b"),
    ("Generic greeting",
     "Phishing emails are sent to many people, so they often don't use your name.",
     r"\bdear (customer|user|member|client|valued|account holder|sir|madam|friend|beneficiary)\b"),
    ("Tells you to click or open something",
     "Hover over links before clicking, and don't open unexpected attachments.",
     r"\b(click (here|the link|below)|open the attachment|download (the|this) (file|attachment)|log ?in here)\b"),
]


def find_warning_signs(text, sender=""):
    """Return a list of {"title", "detail", "evidence"} for each sign found in the email."""
    text = text or ""
    signs = []
    for title, detail, pattern in RULES:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            words = sorted({(m if isinstance(m, str) else m[0]).lower() for m in matches})
            signs.append({"title": title, "detail": detail, "evidence": ", ".join(words[:4])})

    links = LINK.findall(text)
    if links:
        signs.append({"title": f"Contains {len(links)} link{'s' if len(links) != 1 else ''}",
                      "detail": "Check where each link really goes before clicking it.",
                      "evidence": ", ".join(links[:2])[:120]})
    if IP_LINK.search(text):
        signs.append({"title": "Link uses a number address (IP) instead of a name",
                      "detail": "Real companies almost always use their own website name.",
                      "evidence": IP_LINK.search(text).group(0)})

    sender_domain = re.search(r"@([\w.-]+)", sender or "")
    if sender_domain and re.search(r"\d", sender_domain.group(1).split(".")[0]):
        signs.append({"title": "Sender's address contains numbers",
                      "detail": "Look-alike addresses (paypa1 instead of paypal) are a classic trick.",
                      "evidence": sender_domain.group(1)})
    return signs
