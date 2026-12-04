"""
Small helpers for cleaning and comparing text values.

These are used by conflict detection AND by the evaluation script, so that
"John  Smith" and "john smith" are treated as the same value.
"""

import re
from datetime import date, datetime

# Common date formats seen in documents. Add more here if needed.
DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d.%m.%Y",
]

NAME_TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof"}


def normalize_text(value):
    """Lowercase, trim, collapse whitespace, and remove trailing punctuation."""
    if value is None:
        return None
    text = str(value).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .,;:")
    return text or None


def normalize_name(name):
    """
    Normalize a person's name for comparison.
    "Dr. Priya  Sharma" -> "priya sharma"
    """
    text = normalize_text(name)
    if text is None:
        return None
    text = re.sub(r"[^a-z\s]", " ", text)  # keep letters only
    words = [w for w in text.split() if w not in NAME_TITLES]
    return " ".join(words) or None


def normalize_id(value):
    """IDs are compared without spaces, dashes or case: 'POL-123 45' -> 'pol12345'."""
    text = normalize_text(value)
    if text is None:
        return None
    return re.sub(r"[\s\-_/.]", "", text) or None


def parse_date(value):
    """
    Try to turn a date string into a datetime.date.
    Returns None if the value is empty or matches none of DATE_FORMATS.

    Note: "03/04/2026" is ambiguous (day-first vs month-first). We try
    day-first first because the sample documents use that format.
    """
    if value is None:
        return None
    text = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def normalize_date(value):
    """Return an ISO date string if parseable, otherwise the normalized text."""
    parsed = parse_date(value)
    if isinstance(parsed, date):
        return parsed.isoformat()
    return normalize_text(value)


# Long free-text fields: an LLM may copy slightly more or less text than the
# ground truth (e.g. include "Mr. Smith presents with"). For these we accept a
# match when the words mostly overlap, instead of requiring an exact match.
FREE_TEXT_FIELDS = {"symptoms", "medical_history", "previous_treatments", "diagnosis", "coverage_details"}
FREE_TEXT_MATCH_THRESHOLD = 0.8


def token_f1(predicted, expected):
    """Word-overlap F1 between two strings (0 = nothing in common, 1 = same words)."""
    predicted_words = re.findall(r"[a-z0-9%.]+", normalize_text(predicted) or "")
    expected_words = re.findall(r"[a-z0-9%.]+", normalize_text(expected) or "")
    if not predicted_words or not expected_words:
        return 0.0
    common = 0
    remaining = list(expected_words)
    for word in predicted_words:
        if word in remaining:
            common += 1
            remaining.remove(word)
    if common == 0:
        return 0.0
    precision = common / len(predicted_words)
    recall = common / len(expected_words)
    return 2 * precision * recall / (precision + recall)


def values_match(predicted, expected, field_name=""):
    """
    Decide whether two extracted values mean the same thing.
    Used by evaluation. Picks a normalizer based on the field name.
    """
    if predicted is None or expected is None:
        return predicted is None and expected is None
    if field_name in FREE_TEXT_FIELDS:
        return token_f1(predicted, expected) >= FREE_TEXT_MATCH_THRESHOLD
    if field_name.endswith("_date") or field_name in ("date_of_birth", "policy_start_date", "policy_end_date"):
        return normalize_date(predicted) == normalize_date(expected)
    if field_name.endswith("_id") or field_name in ("policy_number", "member_id"):
        return normalize_id(predicted) == normalize_id(expected)
    if field_name.endswith("_name") and field_name not in ("test_name", "medication_name"):
        return normalize_name(predicted) == normalize_name(expected)
    return normalize_text(predicted) == normalize_text(expected)
