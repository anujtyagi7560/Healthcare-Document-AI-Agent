"""
Rule-based checks inside each document.

Produces "issues" of three types:
  - "unreadable"     the document failed processing or OCR quality is low
  - "missing_field"  a required field is null
  - "invalid_value"  a value exists but looks wrong (bad date, or the value
                     cannot be found in the document text = possible hallucination)

(Missing DOCUMENTS are handled in completeness.py, conflicts in conflict_detection.py.)

All checks are plain Python - no LLM - so they are predictable and testable.
"""

from config import settings
from utils.doc_helpers import get_field_value, is_value_corrected
from utils.normalize import parse_date

DATE_FIELDS = {
    "date_of_birth", "report_date", "prescription_date", "test_date",
    "policy_start_date", "policy_end_date",
}


def make_issue(issue_type, document, field, message):
    return {
        "issue_type": issue_type,
        "document": document.get("filename"),
        "category": document.get("category"),
        "field": field,
        "message": message,
    }


def check_document_readable(document):
    """Return an 'unreadable' issue or None."""
    if document.get("status") == "failed":
        return make_issue("unreadable", document, None, document.get("error") or "Document could not be processed.")
    if document.get("status") == "needs_category":
        return make_issue("unreadable", document, None,
                          "Document type could not be determined. Choose the category in Document Review.")

    confidence = document.get("ocr_confidence")
    if confidence is not None and confidence < settings.LOW_OCR_CONFIDENCE:
        return make_issue(
            "unreadable", document, None,
            f"Low OCR confidence ({confidence:.2f}). Text may be misread - please check the extracted values.",
        )
    return None


def find_missing_required_fields(document, required_fields=None):
    """Return a list of 'missing_field' issues for one processed document."""
    category = document.get("category")
    required = (required_fields or settings.REQUIRED_FIELDS).get(category, [])
    issues = []

    for requirement in required:
        if isinstance(requirement, tuple):
            # "at least one of" rule, e.g. policy_number OR member_id
            if all(get_field_value(document, field) is None for field in requirement):
                label = " or ".join(requirement)
                issues.append(make_issue("missing_field", document, label, f"Required field missing: {label}"))
        elif get_field_value(document, requirement) is None:
            issues.append(make_issue("missing_field", document, requirement, f"Required field missing: {requirement}"))
    return issues


def find_invalid_values(document):
    """Return 'invalid_value' issues: unparseable dates and values not found in the text."""
    issues = []
    for field, details in (document.get("extracted") or {}).items():
        value = get_field_value(document, field)
        if value is None:
            continue

        if field in DATE_FIELDS and parse_date(value) is None:
            issues.append(make_issue("invalid_value", document, field, f"Unrecognised date format: '{value}'"))

        # A human-corrected value is trusted; only check the model's own values.
        if details.get("status") == "not_found_in_text" and not is_value_corrected(document, field):
            issues.append(make_issue(
                "invalid_value", document, field,
                f"Value '{value}' was not found in the document text. It may be misread or invented.",
            ))
    return issues


def find_missing_fields(documents, required_fields=None):
    """Run all per-document checks on every document and return one list of issues."""
    issues = []
    for document in documents:
        unreadable = check_document_readable(document)
        if unreadable:
            issues.append(unreadable)
        if document.get("status") != "extracted":
            continue  # nothing to check if extraction did not finish
        issues.extend(find_missing_required_fields(document, required_fields))
        issues.extend(find_invalid_values(document))
    return issues
