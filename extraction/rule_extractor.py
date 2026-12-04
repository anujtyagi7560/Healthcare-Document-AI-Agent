"""
A simple rule-based (regex) extractor used as a BASELINE.

Why have this?
  - In ML you should always compare against a simple baseline. If the LLM
    is not clearly better than regex on your data, that is worth knowing.
  - It lets you run the whole app and the evaluation without an API key.

How it works: it looks for lines like "Patient Name: John Smith" and maps the
label on the left to a schema field. It only works on documents that use
"Label: value" lines, so it will miss values written in free-form sentences.

It returns a JSON string in the SAME format as the LLM, so the rest of the
pipeline (Pydantic validation, checks, evaluation) treats both the same way.
"""

import json
import re

from extraction.schemas import get_field_names

# For each field, the labels that may appear before the colon (lowercase).
FIELD_LABELS = {
    "patient_name": ["patient name", "patient", "member name", "insured name", "name"],
    "patient_id": ["patient id", "mrn", "patient no"],
    "date_of_birth": ["date of birth", "dob"],
    "diagnosis": ["diagnosis"],
    "symptoms": ["symptoms", "presenting symptoms"],
    "medical_history": ["medical history", "past medical history"],
    "previous_treatments": ["previous treatments", "prior treatments"],
    "physician_name": ["physician", "physician name", "doctor", "prescriber", "attending physician"],
    "report_date": ["report date", "date of report"],
    "medication_name": ["medication", "medication name", "drug"],
    "dosage": ["dosage", "dose", "strength"],
    "frequency": ["frequency"],
    "duration": ["duration"],
    "prescription_date": ["prescription date", "date prescribed"],
    "insurance_provider": ["insurance provider", "insurer", "insurance company", "provider"],
    "policy_number": ["policy number", "policy no"],
    "member_id": ["member id"],
    "coverage_details": ["coverage", "coverage details", "plan"],
    "policy_start_date": ["policy start date", "effective date", "policy start"],
    "policy_end_date": ["policy end date", "expiry date", "policy end"],
    "test_name": ["test name", "test"],
    "test_result": ["test result", "result"],
    "reference_range": ["reference range", "normal range"],
    "test_date": ["test date", "collection date", "date collected"],
    "laboratory_name": ["laboratory name", "laboratory", "lab name"],
}

LINE_PATTERN = re.compile(r"^\s*([A-Za-z][A-Za-z /]*?)\s*:\s*(.+?)\s*$")
PAGE_MARKER = re.compile(r"^--- Page (\d+) ---$")


def extract_with_rules(document_text, category):
    """Return a JSON string with the same shape as the LLM output."""
    field_names = get_field_names(category)
    result = {name: {"value": None, "page": None, "evidence": None} for name in field_names}

    # Build a lookup: label -> field name (only for this category's fields)
    label_to_field = {}
    for name in field_names:
        for label in FIELD_LABELS.get(name, []):
            label_to_field[label] = name

    current_page = 1
    for line in document_text.splitlines():
        page_match = PAGE_MARKER.match(line.strip())
        if page_match:
            current_page = int(page_match.group(1))
            continue

        line_match = LINE_PATTERN.match(line)
        if not line_match:
            continue

        label = line_match.group(1).strip().lower()
        value = line_match.group(2).strip()
        field_name = label_to_field.get(label)

        # Keep the first value found for each field (do not overwrite).
        if field_name and result[field_name]["value"] is None:
            result[field_name] = {"value": value, "page": current_page, "evidence": line.strip()}

    return json.dumps(result)
