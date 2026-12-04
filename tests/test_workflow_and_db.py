"""Tests for the LangGraph workflow (with fake extractors), the database and the case runner."""

from pathlib import Path

import pytest

from config import settings
from database import db
from extraction.extractor import ExtractionError
from extraction.rule_extractor import extract_with_rules
from tests.conftest import fake_llm_response
from workflow import case_runner
from workflow.graph import build_graph, run_workflow


def case_b_documents(samples_dir):
    return [{"filename": p.name, "file_path": str(p)} for p in sorted((samples_dir / "case_b").glob("*.pdf"))]


# ---------------------------------------------------------------- LangGraph workflow
def test_graph_compiles_with_all_nodes():
    graph = build_graph(extract_with_rules)
    nodes = set(graph.get_graph().nodes)
    for name in ["load_documents", "extract_text", "classify_documents", "extract_information",
                 "validate_extraction", "detect_missing_fields", "detect_conflicts",
                 "check_completeness", "generate_summary", "human_review"]:
        assert name in nodes


def test_full_workflow_on_case_b_finds_planted_problems(samples_dir):
    state = run_workflow("T1", case_b_documents(samples_dir), extract_with_rules)

    assert all(d["status"] == "extracted" for d in state["documents"])
    assert {d["filename"]: d["category"] for d in state["documents"]} == {
        "B_insurance.pdf": "insurance", "B_lab_report.pdf": "lab_report",
        "B_medical_report.pdf": "medical_report", "B_prescription.pdf": "prescription",
    }
    missing = [(i["document"], i["field"]) for i in state["issues"] if i["issue_type"] == "missing_field"]
    assert missing == [("B_prescription.pdf", "dosage")]
    assert [c["field"] for c in state["conflicts"]] == ["patient_name"]
    assert state["completeness"]["is_complete"] is True
    assert state["status"] == "needs_review"
    assert state["trace"][-1] == "human_review: case status = needs_review"


def test_mocked_llm_output_flows_through_validation(samples_dir):
    """A fake LLM that returns a value NOT in the document gets flagged."""
    def fake_llm(text, category):
        return fake_llm_response(category, {"patient_name": "John Smith", "test_name": "HbA1c",
                                            "test_result": "9.9 %"})  # real document says 8.9 %
    docs = [{"filename": "lab.pdf", "file_path": str(samples_dir / "case_b" / "B_lab_report.pdf")}]
    state = run_workflow("T2", docs, fake_llm)

    extracted = state["documents"][0]["extracted"]
    assert extracted["test_name"]["status"] == "verified"
    assert extracted["test_result"]["status"] == "not_found_in_text"
    assert ("invalid_value", "test_result") in {(i["issue_type"], i["field"]) for i in state["issues"]}


def test_recoverable_failure_is_retried_then_succeeds(samples_dir):
    calls = []

    def flaky_llm(text, category):
        calls.append(category)
        if len(calls) == 1:
            return "this is not json"        # first attempt: malformed output
        return extract_with_rules(text, category)

    docs = [{"filename": "rx.pdf", "file_path": str(samples_dir / "case_b" / "B_prescription.pdf")}]
    state = run_workflow("T3", docs, flaky_llm)
    assert len(calls) == 2
    assert state["documents"][0]["status"] == "extracted"
    assert state["documents"][0]["extraction_attempts"] == 2


def test_retries_stop_at_the_limit(samples_dir):
    calls = []

    def always_broken(text, category):
        calls.append(1)
        raise ExtractionError("server error", recoverable=True)

    docs = [{"filename": "rx.pdf", "file_path": str(samples_dir / "case_b" / "B_prescription.pdf")}]
    state = run_workflow("T4", docs, always_broken)
    assert len(calls) == settings.MAX_EXTRACTION_ATTEMPTS
    assert state["documents"][0]["status"] == "failed"
    assert state["documents"][0]["failed_stage"] == "extraction"
    assert state["status"] == "failed"


def test_non_recoverable_failure_is_not_retried(samples_dir):
    calls = []

    def no_api_key(text, category):
        calls.append(1)
        raise ExtractionError("GEMINI_API_KEY is not set", recoverable=False)

    docs = [{"filename": "rx.pdf", "file_path": str(samples_dir / "case_b" / "B_prescription.pdf")}]
    state = run_workflow("T5", docs, no_api_key)
    assert len(calls) == 1
    assert state["documents"][0]["status"] == "failed"


def test_ocr_failure_routes_to_validation_and_reports_unreadable(samples_dir, monkeypatch):
    from document_processing import image_ocr

    def broken_engine():
        raise image_ocr.OCRError("OCR models not available")

    monkeypatch.setattr(image_ocr, "get_ocr_engine", broken_engine)
    docs = [{"filename": "lab.png", "file_path": str(samples_dir / "case_a" / "A_lab_report.png")}]
    state = run_workflow("T6", docs, extract_with_rules)

    assert state["documents"][0]["failed_stage"] == "text_extraction"
    assert not any(line.startswith("classify_documents") for line in state["trace"])  # skipped by routing
    assert state["issues"][0]["issue_type"] == "unreadable"
    assert state["status"] == "failed"


def test_image_document_processed_end_to_end_with_fake_ocr(samples_dir, fake_ocr):
    docs = [{"filename": "lab.png", "file_path": str(samples_dir / "case_a" / "A_lab_report.png")}]
    state = run_workflow("T7", docs, extract_with_rules)
    document = state["documents"][0]
    assert document["category"] == "lab_report"
    assert document["extraction_method"] == "ocr"
    assert document["extracted"]["test_name"]["value"] == "HbA1c"


def test_unsupported_and_missing_files_fail_at_loading(tmp_path):
    docs = [{"filename": "notes.txt", "file_path": str(tmp_path / "notes.txt")},
            {"filename": "gone.pdf", "file_path": str(tmp_path / "gone.pdf")}]
    state = run_workflow("T8", docs, extract_with_rules)
    assert [d["failed_stage"] for d in state["documents"]] == ["loading", "loading"]


# ---------------------------------------------------------------- database
def test_database_round_trip(temp_storage, samples_dir):
    db.create_case("C1", "demo")
    state = run_workflow("C1", case_b_documents(samples_dir), extract_with_rules)
    db.save_workflow_result("C1", state, "rule-baseline", None)

    case = db.load_case("C1")
    assert case["status"] == "needs_review"
    assert len(case["documents"]) == 4
    assert all(d["document_id"] for d in case["documents"])
    assert [c["field"] for c in case["conflicts"]] == ["patient_name"]
    assert case["summary"]["case_id"] == "C1"
    assert db.dashboard_counts() == {"total": 1, "completed": 0, "needs_review": 1, "failed": 0}
    assert any(a["action"] == "workflow_step" for a in db.get_audit_history("C1"))


def test_corrections_preserve_original_values(temp_storage, samples_dir):
    db.create_case("C2")
    state = run_workflow("C2", case_b_documents(samples_dir), extract_with_rules)
    db.save_workflow_result("C2", state, "rule-baseline", None)
    rx = next(d for d in db.load_case("C2")["documents"] if d["category"] == "prescription")

    db.save_corrections("C2", rx["document_id"], {"dosage": "1 mg"})
    rx = next(d for d in db.load_case("C2")["documents"] if d["category"] == "prescription")
    assert rx["corrections"] == {"dosage": "1 mg"}
    assert rx["extracted"]["dosage"]["value"] is None


def test_conflict_status_update(temp_storage, samples_dir):
    db.create_case("C3")
    state = run_workflow("C3", case_b_documents(samples_dir), extract_with_rules)
    db.save_workflow_result("C3", state, "rule-baseline", None)
    conflict_id = state["conflicts"][0]["conflict_id"]

    db.update_conflict_status("C3", conflict_id, "resolved")
    assert db.load_case("C3")["conflicts"][0]["review_status"] == "resolved"


def test_sql_values_are_parameterized(temp_storage):
    tricky = "x'); DROP TABLE cases; --"
    db.create_case("C4", tricky)
    assert db.load_case("C4")["patient_label"] == tricky


# ---------------------------------------------------------------- case runner (what the UI calls)
def test_create_case_rejects_bad_files_and_keeps_good_ones(temp_storage, samples_dir):
    files = [("B_lab_report.pdf", (samples_dir / "case_b" / "B_lab_report.pdf").read_bytes()),
             ("notes.docx", b"PK fake docx")]
    case_id, documents, errors = case_runner.create_case_with_files(files, "demo")
    assert case_id is not None
    assert [d["filename"] for d in documents] == ["B_lab_report.pdf"]
    assert len(errors) == 1 and "unsupported" in errors[0]
    assert Path(documents[0]["file_path"]).exists()


def test_correction_then_rerun_clears_issue_and_keeps_resolved_conflict(temp_storage, samples_dir):
    files = [(p.name, p.read_bytes()) for p in sorted((samples_dir / "case_b").glob("*.pdf"))]
    case_id, documents, _ = case_runner.create_case_with_files(files)
    steps = []
    case_runner.process_documents(case_id, documents, "rules", on_step=lambda node, state: steps.append(node))
    assert steps[0] == "load_documents" and steps[-1] == "human_review"

    case = db.load_case(case_id)
    rx = next(d for d in case["documents"] if d["category"] == "prescription")
    db.save_corrections(case_id, rx["document_id"], {"dosage": "0.25 mg"})
    db.update_conflict_status(case_id, case["conflicts"][0]["conflict_id"], "resolved")

    state = case_runner.rerun_case(case_id, "rules")
    assert [i for i in state["issues"] if i["issue_type"] == "missing_field"] == []
    assert state["conflicts"][0]["review_status"] == "resolved"
    assert state["status"] == "processed"
    assert state["summary"]["readiness"] == "ready for staff review"


def test_category_change_re_extracts_only_that_document(temp_storage, samples_dir):
    files = [(p.name, p.read_bytes()) for p in sorted((samples_dir / "case_b").glob("*.pdf"))]
    case_id, documents, _ = case_runner.create_case_with_files(files)
    case_runner.process_documents(case_id, documents, "rules")
    lab = next(d for d in db.load_case(case_id)["documents"] if d["category"] == "lab_report")

    db.update_document_category(case_id, lab["document_id"], "medical_report")
    state = case_runner.rerun_case(case_id, "rules")
    extraction_lines = [line for line in state["trace"] if line.startswith("extract_information")]
    assert extraction_lines == ["extract_information: B_lab_report.pdf attempt 1 -> raw_extracted"]
    changed = next(d for d in state["documents"] if d["filename"] == "B_lab_report.pdf")
    assert changed["category"] == "medical_report" and changed["category_confirmed"] is True


@pytest.mark.parametrize("backend", ["rules"])
def test_get_extractor_backends(backend):
    from extraction.extractor import get_extractor
    assert callable(get_extractor(backend))
