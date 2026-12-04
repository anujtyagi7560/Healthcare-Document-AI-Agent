"""
Pydantic schemas: the exact shape we expect the LLM to return.

Why Pydantic?
  An LLM returns text. Even when we ask for JSON, it can return a missing key,
  a number where we expect a string, "N/A" instead of null, or broken JSON.
  Pydantic turns that untrusted JSON into a checked Python object:
    - unknown or missing keys get safe defaults,
    - wrong types are converted or rejected with a clear error,
    - "N/A" / "" / "unknown" are cleaned to None (null).
  If validation fails, the workflow retries the extraction.

Every field is an ExtractedField:
    {"value": "John Smith", "page": 1, "evidence": "Patient Name: John Smith"}
  - value:    the extracted value, or null if the document does not contain it
  - page:     the page number where it was found
  - evidence: the exact text copied from the document that supports the value
The source document is stored once per document, not per field.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Strings the LLM sometimes uses to mean "not present". We store these as None.
EMPTY_MARKERS = {"", "null", "none", "n/a", "na", "not available", "not provided", "unknown", "-"}


def _clean_empty(value):
    if isinstance(value, str) and value.strip().lower() in EMPTY_MARKERS:
        return None
    return value


class ExtractedField(BaseModel):
    value: str | None = None
    page: int | None = None
    evidence: str | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_simple_values(cls, data):
        """
        Be forgiving about the LLM's format:
          "John Smith"          -> {"value": "John Smith"}
          {"value": 42}         -> {"value": "42"}
          {"value": "N/A"}      -> {"value": None}
        """
        if data is None:
            return {}
        if not isinstance(data, dict):
            data = {"value": data}
        data = dict(data)

        value = _clean_empty(data.get("value"))
        if isinstance(value, (int, float)):
            value = str(value)
        if isinstance(value, list):  # e.g. a list of symptoms -> one string
            value = ", ".join(str(v) for v in value) or None
        data["value"] = value
        data["evidence"] = _clean_empty(data.get("evidence"))

        # If there is no value, page/evidence make no sense.
        if value is None:
            data["page"] = None
            data["evidence"] = None
        return data


def _field(description):
    """Shortcut: every schema field defaults to an empty ExtractedField."""
    return Field(default_factory=ExtractedField, description=description)


class BaseDocument(BaseModel):
    # "ignore" = silently drop keys the LLM invents that are not in the schema
    model_config = ConfigDict(extra="ignore")


class MedicalReport(BaseDocument):
    patient_name: ExtractedField = _field("Full name of the patient")
    patient_id: ExtractedField = _field("Patient ID / MRN, if printed")
    date_of_birth: ExtractedField = _field("Patient date of birth, if printed")
    diagnosis: ExtractedField = _field("Diagnosis stated in the report")
    symptoms: ExtractedField = _field("Symptoms, as a comma-separated list")
    medical_history: ExtractedField = _field("Relevant medical history")
    previous_treatments: ExtractedField = _field("Previous treatments tried")
    physician_name: ExtractedField = _field("Name of the physician who wrote the report")
    report_date: ExtractedField = _field("Date of the report")


class Prescription(BaseDocument):
    patient_name: ExtractedField = _field("Full name of the patient")
    patient_id: ExtractedField = _field("Patient ID / MRN, if printed")
    date_of_birth: ExtractedField = _field("Patient date of birth, if printed")
    medication_name: ExtractedField = _field("Name of the prescribed medication")
    dosage: ExtractedField = _field("Dose / strength, e.g. '500 mg'")
    frequency: ExtractedField = _field("How often to take it, e.g. 'twice daily'")
    duration: ExtractedField = _field("How long to take it, e.g. '30 days'")
    physician_name: ExtractedField = _field("Name of the prescribing physician")
    prescription_date: ExtractedField = _field("Date of the prescription")


class InsuranceInfo(BaseDocument):
    patient_name: ExtractedField = _field("Full name of the insured patient / member")
    patient_id: ExtractedField = _field("Patient ID, if printed")
    date_of_birth: ExtractedField = _field("Member date of birth, if printed")
    insurance_provider: ExtractedField = _field("Name of the insurance company")
    policy_number: ExtractedField = _field("Policy number")
    member_id: ExtractedField = _field("Member ID")
    coverage_details: ExtractedField = _field("Coverage / plan details, if printed")
    policy_start_date: ExtractedField = _field("Policy start / effective date, if printed")
    policy_end_date: ExtractedField = _field("Policy end / expiry date, if printed")


class LabReport(BaseDocument):
    patient_name: ExtractedField = _field("Full name of the patient")
    patient_id: ExtractedField = _field("Patient ID / MRN, if printed")
    date_of_birth: ExtractedField = _field("Patient date of birth, if printed")
    test_name: ExtractedField = _field("Name of the main test performed")
    test_result: ExtractedField = _field("Result value of the test, with units")
    reference_range: ExtractedField = _field("Reference / normal range, if printed")
    test_date: ExtractedField = _field("Date the test was performed or collected")
    laboratory_name: ExtractedField = _field("Name of the laboratory")


SCHEMA_BY_CATEGORY = {
    "medical_report": MedicalReport,
    "prescription": Prescription,
    "insurance": InsuranceInfo,
    "lab_report": LabReport,
}


def get_field_names(category):
    """List of field names for a category, in schema order."""
    return list(SCHEMA_BY_CATEGORY[category].model_fields)
