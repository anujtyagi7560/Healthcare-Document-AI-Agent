"""Tests for missing-field detection, conflict detection, completeness and the summary."""

from utils.doc_helpers import compute_corrections, get_field_value
from utils.normalize import normalize_date, normalize_id, normalize_name, values_match
from utils.summary import build_case_summary
from validation.completeness import check_completeness, missing_document_issues
from validation.conflict_detection import detect_conflicts, keep_previous_review_status
from validation.missing_fields import find_missing_fields


def make_doc(filename, category, status="extracted", corrections=None, **values):
    """Build a processed document dict with the given field values."""
    extracted = {
        field: {"value": value, "page": 1 if value else None, "evidence": value,
                "status": "verified" if value else "missing"}
        for field, value in values.items()
    }
    return {"filename": filename, "category": category, "status": status,
            "extracted": extracted, "corrections": corrections or {}}


# ---------------------------------------------------------------- normalization
def test_normalizers():
    assert normalize_name("Dr.  Priya Sharma") == normalize_name("priya sharma")
    assert normalize_id("POL-123 45") == normalize_id("pol12345")
    assert normalize_date("05/03/1980") == "1980-03-05"
    assert normalize_date("5 March 1980") == "1980-03-05"
    assert values_match("increased thirst, frequent urination and fatigue",
                        "Increased thirst, frequent urination and fatigue.", "symptoms")
    assert not values_match("40 mg", "20 mg", "dosage")
    assert values_match(None, None, "dosage")


# ---------------------------------------------------------------- missing fields
def test_missing_required_field_is_detected():
    doc = make_doc("rx.pdf", "prescription", patient_name="A", medication_name="Drug", dosage=None,
                   physician_name="Dr. X")
    issues = find_missing_fields([doc])
    assert [(i["issue_type"], i["field"]) for i in issues] == [("missing_field", "dosage")]


def test_optional_field_missing_is_not_an_issue():
    doc = make_doc("mr.pdf", "medical_report", patient_name="A", patient_id=None, diagnosis="D",
                   physician_name="Dr. X")
    assert find_missing_fields([doc]) == []


def test_either_or_rule_for_policy_or_member_id():
    has_member = make_doc("ins.pdf", "insurance", patient_name="A", insurance_provider="P",
                          policy_number=None, member_id="M1")
    has_neither = make_doc("ins.pdf", "insurance", patient_name="A", insurance_provider="P",
                           policy_number=None, member_id=None)
    assert find_missing_fields([has_member]) == []
    assert find_missing_fields([has_neither])[0]["field"] == "policy_number or member_id"


def test_human_correction_fills_missing_field():
    doc = make_doc("rx.pdf", "prescription", corrections={"dosage": "1 mg"}, patient_name="A",
                   medication_name="Drug", dosage=None, physician_name="Dr. X")
    assert find_missing_fields([doc]) == []


def test_failed_document_and_low_ocr_confidence_are_unreadable():
    failed = {"filename": "bad.png", "category": None, "status": "failed", "error": "OCR failed"}
    blurry = make_doc("blurry.jpg", "lab_report", patient_name="A", test_name="T", test_result="R")
    blurry["ocr_confidence"] = 0.5
    issues = find_missing_fields([failed, blurry])
    assert [(i["issue_type"], i["document"]) for i in issues] == [("unreadable", "bad.png"), ("unreadable", "blurry.jpg")]


def test_invalid_date_and_unverified_value_are_flagged():
    doc = make_doc("lab.pdf", "lab_report", patient_name="A", test_name="T", test_result="R", test_date="sometime")
    doc["extracted"]["test_result"]["status"] = "not_found_in_text"
    issues = find_missing_fields([doc])
    assert {(i["issue_type"], i["field"]) for i in issues} == {("invalid_value", "test_date"),
                                                               ("invalid_value", "test_result")}


# ---------------------------------------------------------------- conflicts
def test_name_conflict_john_vs_jonathan():
    docs = [
        make_doc("mr.pdf", "medical_report", patient_name="John Smith"),
        make_doc("rx.pdf", "prescription", patient_name="John Smith"),
        make_doc("ins.pdf", "insurance", patient_name="Jonathan Smith"),
    ]
    conflicts = detect_conflicts(docs)
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict["field"] == "patient_name"
    assert {v["document"] for v in conflict["values"]} == {"mr.pdf", "rx.pdf", "ins.pdf"}
    assert "similar" in conflict["explanation"]
    assert conflict["review_status"] == "open"


def test_formatting_differences_are_not_conflicts():
    docs = [
        make_doc("a.pdf", "medical_report", patient_name="Dr. Ananya Rao", patient_id="PT-10045",
                 date_of_birth="14/02/1985"),
        make_doc("b.pdf", "insurance", patient_name="ananya  rao", patient_id="pt 10045",
                 date_of_birth="14 February 1985"),
    ]
    assert detect_conflicts(docs) == []


def test_id_dob_physician_and_dosage_conflicts():
    docs = [
        make_doc("mr.pdf", "medical_report", patient_id="PT-1", date_of_birth="01/01/1980",
                 physician_name="Dr. A Kumar"),
        make_doc("rx1.pdf", "prescription", patient_id="PT-2", date_of_birth="02/01/1980",
                 physician_name="Dr. B Singh", medication_name="Drug A", dosage="10 mg"),
        make_doc("rx2.pdf", "prescription", medication_name="Drug A", dosage="20 mg"),
    ]
    fields = sorted(c["field"] for c in detect_conflicts(docs))
    assert fields == ["date_of_birth", "dosage", "patient_id", "physician_name"]


def test_missing_values_and_failed_documents_are_ignored():
    docs = [
        make_doc("a.pdf", "medical_report", patient_name="John Smith", patient_id=None),
        make_doc("b.pdf", "insurance", patient_name="Someone Else", status="failed"),
    ]
    assert detect_conflicts(docs) == []


def test_resolved_conflicts_stay_resolved_after_rerun():
    docs = [make_doc("a.pdf", "medical_report", patient_name="John Smith"),
            make_doc("b.pdf", "insurance", patient_name="Jonathan Smith")]
    old = detect_conflicts(docs)
    old[0]["review_status"] = "resolved"
    assert keep_previous_review_status(detect_conflicts(docs), old)[0]["review_status"] == "resolved"


# ---------------------------------------------------------------- completeness
def test_completeness_lists_missing_required_documents():
    docs = [make_doc("mr.pdf", "medical_report"), make_doc("ins.pdf", "insurance", status="failed")]
    result = check_completeness(docs)
    assert result["missing_required_documents"] == ["prescription", "insurance"]
    assert result["missing_optional_documents"] == ["lab_report"]
    assert result["is_complete"] is False
    assert len(result["documents_failed"]) == 1
    assert [i["category"] for i in missing_document_issues(result)] == ["prescription", "insurance"]


def test_completeness_uses_configurable_requirements():
    docs = [make_doc("mr.pdf", "medical_report")]
    assert check_completeness(docs, {"medical_report": True, "lab_report": False})["is_complete"] is True


# ---------------------------------------------------------------- corrections and summary
def test_compute_corrections_keeps_only_changed_fields():
    doc = make_doc("rx.pdf", "prescription", medication_name="Drug A", dosage=None)
    edited = {"medication_name": "Drug A", "dosage": " 40 mg "}
    corrections = compute_corrections(doc, edited)
    assert corrections == {"dosage": "40 mg"}
    doc["corrections"] = corrections
    assert get_field_value(doc, "dosage") == "40 mg"
    assert doc["extracted"]["dosage"]["value"] is None  # original is preserved


def test_summary_marks_human_corrections_and_readiness():
    doc = make_doc("rx.pdf", "prescription", corrections={"dosage": "40 mg"}, medication_name="Drug A", dosage=None)
    completeness = {"is_complete": True, "missing_required_documents": []}
    summary = build_case_summary("C1", [doc], [], [], completeness)
    assert summary["medication"]["dosage"] == [
        {"value": "40 mg", "source_document": "rx.pdf", "page": None, "human_corrected": True}
    ]
    assert summary["readiness"] == "ready for staff review"
    assert "does not make medical decisions" in summary["disclaimer"]
