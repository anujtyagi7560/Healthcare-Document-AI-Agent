"""
Cross-document conflict detection.

We compare the same field across different documents of one case, e.g. the
patient name on the medical report vs. the insurance card.

Values are NORMALIZED before comparing, so formatting differences are not
conflicts:  "Dr. Priya Sharma" == "priya sharma",  "POL-123" == "pol123",
"05/03/1980" == "1980-03-05".

We never decide which value is correct. We only report the disagreement so a
human can check it.
"""

from difflib import SequenceMatcher

from utils.doc_helpers import get_field_value
from utils.normalize import normalize_date, normalize_id, normalize_name, normalize_text

# Fields that identify the patient: compared across ALL documents.
IDENTITY_FIELDS = {
    "patient_name": normalize_name,
    "patient_id": normalize_id,
    "date_of_birth": normalize_date,
}


def collect_values(documents, field, normalizer, categories=None):
    """
    Gather [(document, raw_value, normalized_value)] for one field.
    Only processed documents with a non-null value are included.
    """
    collected = []
    for document in documents:
        if document.get("status") != "extracted":
            continue
        if categories and document.get("category") not in categories:
            continue
        value = get_field_value(document, field)
        if value is None:
            continue
        collected.append((document, value, normalizer(value)))
    return collected


def explain_name_difference(values):
    """Give a more helpful message when names are similar (typo/nickname) vs totally different."""
    first, second = values[0], values[1]
    similarity = SequenceMatcher(None, first, second).ratio()
    if similarity >= 0.75:
        return (f"Names are similar but not identical (similarity {similarity:.2f}). "
                "Could be a nickname, typo or a different person - verify the patient's identity.")
    return "Names are different. The documents may belong to different patients."


def build_conflict(field, collected, explanation):
    distinct = sorted({normalized for _, _, normalized in collected})
    return {
        "conflict_id": f"{field}:" + "|".join(distinct),  # stable ID, used to remember review status
        "field": field,
        "values": [
            {"document": doc.get("filename"), "category": doc.get("category"), "value": raw}
            for doc, raw, _ in collected
        ],
        "explanation": explanation,
        "review_status": "open",
    }


def compare_field(documents, field, normalizer, categories=None, explanation=None):
    """Return a conflict dict if the field has more than one distinct value, else None."""
    collected = collect_values(documents, field, normalizer, categories)
    distinct = sorted({normalized for _, _, normalized in collected})
    if len(distinct) <= 1:
        return None

    if explanation is None:
        if normalizer is normalize_name:
            explanation = explain_name_difference(distinct)
        else:
            explanation = f"Documents show {len(distinct)} different values for {field}."
    return build_conflict(field, collected, explanation)


def find_dosage_conflicts(documents):
    """
    Same medication, different dosage across prescriptions.
    (Different medications on two prescriptions are reported separately.)
    """
    conflicts = []
    by_medication = {}
    for document in documents:
        if document.get("status") != "extracted" or document.get("category") != "prescription":
            continue
        medication = normalize_text(get_field_value(document, "medication_name"))
        if medication:
            by_medication.setdefault(medication, []).append(document)

    for medication, docs in by_medication.items():
        conflict = compare_field(
            docs, "dosage", normalize_text,
            explanation=f"Different dosages recorded for the same medication ({medication}).",
        )
        if conflict:
            conflicts.append(conflict)
    return conflicts


def detect_conflicts(documents):
    """Run every comparison and return a list of conflicts."""
    conflicts = []

    for field, normalizer in IDENTITY_FIELDS.items():
        conflict = compare_field(documents, field, normalizer)
        if conflict:
            conflicts.append(conflict)

    # The physician on the report should normally match the prescribing physician.
    physician_conflict = compare_field(
        documents, "physician_name", normalize_name, categories={"medical_report", "prescription"},
        explanation="Physician differs between the medical report and prescription(s). "
                    "This can be legitimate (referral) but should be checked.",
    )
    if physician_conflict:
        conflicts.append(physician_conflict)

    medication_conflict = compare_field(
        documents, "medication_name", normalize_text, categories={"prescription"},
        explanation="Prescriptions name different medications. Confirm which medication the request is for.",
    )
    if medication_conflict:
        conflicts.append(medication_conflict)

    conflicts.extend(find_dosage_conflicts(documents))
    return conflicts


def keep_previous_review_status(new_conflicts, old_conflicts):
    """
    When we re-run detection after a human edit, keep conflicts that were
    already marked "resolved" as resolved (matched by conflict_id).
    """
    old_status = {c["conflict_id"]: c.get("review_status", "open") for c in old_conflicts or []}
    for conflict in new_conflicts:
        if old_status.get(conflict["conflict_id"]) == "resolved":
            conflict["review_status"] = "resolved"
    return new_conflicts
