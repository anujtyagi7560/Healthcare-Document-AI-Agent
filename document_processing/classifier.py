"""
Document classification using weighted keywords.

Why keywords and not an LLM?
  - It is deterministic: the same document always gets the same label.
  - It is free, instant, and easy to explain and test.
  - Administrative documents usually announce what they are
    ("PRESCRIPTION", "LABORATORY REPORT", "Policy Number"...).

How it works:
  1. For each category, add up the weights of its keywords found in the text.
  2. The category with the highest score wins.
  3. Confidence = winning score / total score of all categories.
     If two categories score similarly, confidence is low and the UI asks a
     human to confirm the category.
"""

import re

from config import settings

# Strong keywords (document titles) get weight 3, ordinary keywords weight 1.
CATEGORY_KEYWORDS = {
    "medical_report": {
        "medical report": 3, "clinical note": 3, "consultation note": 3, "discharge summary": 3,
        "diagnosis": 1, "symptoms": 1, "medical history": 1, "previous treatments": 1,
        "examination": 1, "chief complaint": 1, "assessment": 1, "clinical findings": 1,
    },
    "prescription": {
        "prescription": 3, "rx": 2,
        "medication": 1, "dosage": 1, "frequency": 1, "duration": 1, "refills": 1,
        "tablet": 1, "capsule": 1, "sig": 1,
    },
    "insurance": {
        "insurance": 3, "insurance card": 3, "health plan": 2,
        "policy number": 1, "member id": 1, "group number": 1, "coverage": 1,
        "insurer": 1, "policy start": 1, "policy end": 1, "subscriber": 1, "copay": 1,
    },
    "lab_report": {
        "laboratory report": 3, "lab report": 3, "laboratory": 2,
        "test name": 1, "result": 1, "reference range": 1, "specimen": 1,
        "units": 1, "collected": 1, "sample": 1,
    },
}


def score_categories(text):
    """Return {category: score} for the given text."""
    lowered = text.lower()
    scores = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword, weight in keywords.items():
            # \b = word boundary, so "rx" does not match inside "proxy"
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                score += weight
        scores[category] = score
    return scores


def classify_document(text):
    """
    Classify a document's text.

    Returns:
        {"category": "prescription", "confidence": 0.82,
         "needs_confirmation": False, "scores": {...}}
    """
    scores = score_categories(text or "")
    total = sum(scores.values())

    if total == 0:
        return {"category": "unknown", "confidence": 0.0, "needs_confirmation": True, "scores": scores}

    best_category = max(scores, key=scores.get)
    confidence = round(scores[best_category] / total, 2)
    needs_confirmation = confidence < settings.CLASSIFICATION_CONFIDENCE_THRESHOLD

    return {
        "category": best_category,
        "confidence": confidence,
        "needs_confirmation": needs_confirmation,
        "scores": scores,
    }
