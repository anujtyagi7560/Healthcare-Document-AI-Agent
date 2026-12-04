"""
Build the "authorization preparation summary" for a case.

This is built with plain Python from the validated data - not written by the
LLM - so it can only contain information that was extracted and checked.

It is an ADMINISTRATIVE checklist. It does not approve, reject or judge
medical necessity.
"""

from datetime import datetime

from config import settings
from utils.doc_helpers import get_field_value, is_value_corrected

DISCLAIMER = (
    "Administrative preparation summary generated from uploaded documents. "
    "It does not make medical decisions and does not approve or reject any authorization. "
    "All values must be checked by a qualified staff member before submission."
)

# Which fields to show in the summary, per section.
SUMMARY_FIELDS = {
    "patient": ["patient_name", "patient_id", "date_of_birth"],
    "clinical": ["diagnosis", "symptoms", "medical_history", "previous_treatments", "physician_name", "report_date"],
    "medication": ["medication_name", "dosage", "frequency", "duration", "prescription_date"],
    "insurance": ["insurance_provider", "policy_number", "member_id", "coverage_details",
                  "policy_start_date", "policy_end_date"],
    "lab": ["test_name", "test_result", "reference_range", "test_date", "laboratory_name"],
}


def collect_field(documents, field):
    """All values for one field across documents, with where they came from."""
    values = []
    for document in documents:
        if document.get("status") != "extracted":
            continue
        value = get_field_value(document, field)
        if value is None:
            continue
        page = ((document.get("extracted") or {}).get(field) or {}).get("page")
        values.append({
            "value": value,
            "source_document": document.get("filename"),
            "page": page,
            "human_corrected": is_value_corrected(document, field),
        })
    return values


def readiness_status(completeness, issues, conflicts):
    open_conflicts = [c for c in conflicts if c.get("review_status") != "resolved"]
    if not completeness.get("is_complete"):
        return "incomplete - required documents missing"
    if open_conflicts:
        return "needs review - unresolved conflicts"
    if any(i["issue_type"] in ("missing_field", "unreadable", "invalid_value") for i in issues):
        return "needs review - missing or questionable information"
    return "ready for staff review"


def build_case_summary(case_id, documents, issues, conflicts, completeness):
    sections = {}
    for section, fields in SUMMARY_FIELDS.items():
        sections[section] = {field: collect_field(documents, field) for field in fields}

    return {
        "case_id": case_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "readiness": readiness_status(completeness, issues, conflicts),
        "documents": [
            {
                "filename": d.get("filename"),
                "category": settings.CATEGORY_LABELS.get(d.get("category") or "unknown", d.get("category")),
                "status": d.get("status"),
            }
            for d in documents
        ],
        **sections,
        "missing_documents": completeness.get("missing_required_documents", []),
        "issues": issues,
        "conflicts": conflicts,
    }
