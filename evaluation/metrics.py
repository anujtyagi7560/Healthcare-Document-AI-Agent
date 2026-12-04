"""
Evaluation metrics.

Field-level extraction (for every field in the ground truth):
    TP (true positive)  - model gave a value and it matches the ground truth
    FP (false positive) - model gave a value that is wrong, or gave a value
                          when the ground truth is null (invented value)
    FN (false negative) - ground truth has a value but the model returned
                          null or a wrong value

    A WRONG value counts as both FP and FN: the model said something false
    AND missed the right answer.

    precision = TP / (TP + FP)   "When the model gives a value, how often is it right?"
    recall    = TP / (TP + FN)   "Of the values that exist, how many did it get right?"
    F1        = 2 * P * R / (P + R)
    accuracy  = fields where prediction == ground truth (null == null counts) / all fields

Set-based metrics (missing-field detection, conflict detection) use the same
precision/recall/F1, comparing the set of predicted items to the expected set.
"""

from utils.normalize import values_match


def safe_divide(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def precision_recall_f1(tp, fp, fn):
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    if precision and recall:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    elif precision == 0 or recall == 0:
        f1 = 0.0
    else:
        f1 = None
    return {"precision": precision, "recall": recall, "f1": f1}


def compare_fields(predicted, expected):
    """
    Compare one document's predicted fields to its ground truth.

    predicted: {field: value or None}
    expected:  {field: value or None}
    Returns per-field outcome dicts like
        {"field": "dosage", "expected": "40 mg", "predicted": None,
         "tp": 0, "fp": 0, "fn": 1, "correct": False}
    """
    outcomes = []
    for field, expected_value in expected.items():
        predicted_value = predicted.get(field)
        correct = values_match(predicted_value, expected_value, field)
        outcome = {"field": field, "expected": expected_value, "predicted": predicted_value,
                   "tp": 0, "fp": 0, "fn": 0, "correct": correct}
        if predicted_value is not None and correct:
            outcome["tp"] = 1
        if predicted_value is not None and not correct:
            outcome["fp"] = 1
        if expected_value is not None and not correct:
            outcome["fn"] = 1
        outcomes.append(outcome)
    return outcomes


def summarize_outcomes(outcomes):
    """Add up TP/FP/FN over many field outcomes and compute the metrics."""
    tp = sum(o["tp"] for o in outcomes)
    fp = sum(o["fp"] for o in outcomes)
    fn = sum(o["fn"] for o in outcomes)
    correct = sum(1 for o in outcomes if o["correct"])
    result = {"tp": tp, "fp": fp, "fn": fn, "fields": len(outcomes),
              "accuracy": safe_divide(correct, len(outcomes))}
    result.update(precision_recall_f1(tp, fp, fn))
    return result


def per_field_metrics(outcomes):
    """Metrics broken down by field name - shows WHICH fields are weak."""
    by_field = {}
    for outcome in outcomes:
        by_field.setdefault(outcome["field"], []).append(outcome)
    return {field: summarize_outcomes(items) for field, items in sorted(by_field.items())}


def set_metrics(predicted_items, expected_items):
    """Precision/recall/F1 for two sets (e.g. detected conflicts vs expected conflicts)."""
    predicted_items, expected_items = set(predicted_items), set(expected_items)
    tp = len(predicted_items & expected_items)
    fp = len(predicted_items - expected_items)
    fn = len(expected_items - predicted_items)
    result = {"tp": tp, "fp": fp, "fn": fn}
    result.update(precision_recall_f1(tp, fp, fn))
    return result
