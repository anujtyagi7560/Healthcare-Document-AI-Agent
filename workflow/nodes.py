"""
The LangGraph nodes. Each node does ONE step for every document in the case.

Important design choice: each node only touches documents in the status it
expects (e.g. classification only looks at "text_extracted" documents).
This means:
  - a document that failed earlier is simply skipped by later steps,
  - re-running the graph after a human edit only re-processes what changed,
    because already-"extracted" documents are skipped by the processing nodes
    and only the validation nodes run again.
"""

import time
from pathlib import Path

from config import settings
from document_processing.classifier import classify_document
from document_processing.pdf_extractor import (
    TextExtractionError,
    average_ocr_confidence,
    extract_document_text,
    join_pages,
)
from extraction.extractor import ExtractionError, parse_extraction_output, verify_fields_in_text
from utils.summary import build_case_summary
from validation.completeness import check_completeness, missing_document_issues
from validation.conflict_detection import detect_conflicts, keep_previous_review_status
from validation.missing_fields import find_missing_fields


def add_trace(state, node_name, message):
    """Return the trace list with one new line added (we never mutate the old list)."""
    return state.get("trace", []) + [f"{node_name}: {message}"]


def mark_failed(document, stage, error_message):
    document["status"] = "failed"
    document["failed_stage"] = stage
    document["error"] = error_message


# ---------------------------------------------------------------------------
# 1. Load documents
# ---------------------------------------------------------------------------
def load_documents_node(state):
    """Check that every NEW document exists and has an allowed file type."""
    documents = []
    loaded = 0
    for original in state["documents"]:
        document = dict(original)  # copy, so we do not change the caller's data
        if document.get("status") is None:
            path = Path(document["file_path"])
            if path.suffix.lower() not in settings.ALLOWED_EXTENSIONS:
                mark_failed(document, "loading", f"Unsupported file type: {path.suffix}")
            elif not path.exists():
                mark_failed(document, "loading", "File not found.")
            else:
                document["status"] = "pending"
                loaded += 1
        documents.append(document)
    return {"documents": documents, "status": "processing",
            "trace": add_trace(state, "load_documents", f"{loaded} new document(s) ready")}


# ---------------------------------------------------------------------------
# 2. Text extraction (PyMuPDF, with OCR fallback)
# ---------------------------------------------------------------------------
def extraction_method(pages):
    methods = {p["method"] for p in pages}
    return methods.pop() if len(methods) == 1 else "mixed"


def extract_text_node(state):
    documents = []
    messages = []
    for original in state["documents"]:
        document = dict(original)
        if document.get("status") == "pending":
            try:
                pages = extract_document_text(document["file_path"])
                if not any(p["text"].strip() for p in pages):
                    mark_failed(document, "text_extraction", "No readable text found in the document.")
                else:
                    document["pages"] = pages
                    document["text"] = join_pages(pages)
                    document["extraction_method"] = extraction_method(pages)
                    document["ocr_confidence"] = average_ocr_confidence(pages)
                    document["status"] = "text_extracted"
            except TextExtractionError as error:
                mark_failed(document, "text_extraction", str(error))
            messages.append(f"{document['filename']} -> {document['status']}")
        documents.append(document)
    return {"documents": documents, "trace": add_trace(state, "extract_text", "; ".join(messages) or "nothing to do")}


def route_after_text_extraction(state):
    """
    Conditional edge. If no document has new text to classify (for example
    OCR failed for everything, or we are only re-validating), skip straight
    to the validation steps.
    """
    if any(d.get("status") == "text_extracted" for d in state["documents"]):
        return "classify_documents"
    return "detect_missing_fields"


# ---------------------------------------------------------------------------
# 3. Classification
# ---------------------------------------------------------------------------
def classify_documents_node(state):
    documents = []
    messages = []
    for original in state["documents"]:
        document = dict(original)
        if document.get("status") == "text_extracted":
            if document.get("category_confirmed") and document.get("category"):
                # A human already chose the category - do not overwrite it.
                document["needs_category_confirmation"] = False
            else:
                result = classify_document(document["text"])
                document["category"] = result["category"]
                document["category_confidence"] = result["confidence"]
                document["needs_category_confirmation"] = result["needs_confirmation"]

            if document["category"] == "unknown":
                document["status"] = "needs_category"
                document["error"] = "Document type could not be determined. Please choose it manually."
            else:
                document["status"] = "classified"
            messages.append(f"{document['filename']} -> {document['category']} "
                            f"(confidence {document.get('category_confidence')})")
        documents.append(document)
    return {"documents": documents, "trace": add_trace(state, "classify_documents", "; ".join(messages))}


# ---------------------------------------------------------------------------
# 4. Information extraction (LLM) and 5. Pydantic validation
# ---------------------------------------------------------------------------
def handle_extraction_failure(document, error):
    """Retry if the error is recoverable and we have attempts left, otherwise fail."""
    attempts = document.get("extraction_attempts", 0)
    recoverable = getattr(error, "recoverable", True)
    document["last_error"] = str(error)
    if recoverable and attempts < settings.MAX_EXTRACTION_ATTEMPTS:
        document["status"] = "retry"
    else:
        mark_failed(document, "extraction", f"Extraction failed after {attempts} attempt(s): {error}")


def extract_information_node(state, extractor_fn):
    """
    Call the extractor (Gemini, the rule baseline, or a fake in tests) for
    every classified document. The raw output is validated in the next node.
    """
    documents = []
    messages = []
    for original in state["documents"]:
        document = dict(original)
        if document.get("status") in ("classified", "retry"):
            document["extraction_attempts"] = document.get("extraction_attempts", 0) + 1
            started = time.perf_counter()
            try:
                document["raw_output"] = extractor_fn(document["text"], document["category"])
                document["status"] = "raw_extracted"
            except Exception as error:  # ExtractionError or anything unexpected
                handle_extraction_failure(document, error)
            document["extraction_seconds"] = round(time.perf_counter() - started, 3)
            messages.append(f"{document['filename']} attempt {document['extraction_attempts']} -> {document['status']}")
        documents.append(document)
    return {"documents": documents, "trace": add_trace(state, "extract_information", "; ".join(messages))}


def validate_extraction_node(state):
    """Parse the raw output with Pydantic and check values against the document text."""
    documents = []
    messages = []
    for original in state["documents"]:
        document = dict(original)
        if document.get("status") == "raw_extracted":
            try:
                fields = parse_extraction_output(document["raw_output"], document["category"])
                document["extracted"] = verify_fields_in_text(fields, document["text"])
                document["corrections"] = document.get("corrections") or {}
                document["status"] = "extracted"
                document.pop("error", None)
            except ExtractionError as error:
                handle_extraction_failure(document, error)
            messages.append(f"{document['filename']} -> {document['status']}")
        documents.append(document)
    return {"documents": documents, "trace": add_trace(state, "validate_extraction", "; ".join(messages))}


def route_after_validation(state):
    """Conditional edge: loop back to extraction if any document should be retried."""
    if any(d.get("status") == "retry" for d in state["documents"]):
        return "extract_information"
    return "detect_missing_fields"


# ---------------------------------------------------------------------------
# 6-8. Validation steps (pure Python rules)
# ---------------------------------------------------------------------------
def detect_missing_fields_node(state):
    issues = find_missing_fields(state["documents"])
    return {"issues": issues, "trace": add_trace(state, "detect_missing_fields", f"{len(issues)} issue(s)")}


def detect_conflicts_node(state):
    conflicts = detect_conflicts(state["documents"])
    conflicts = keep_previous_review_status(conflicts, state.get("conflicts"))
    return {"conflicts": conflicts, "trace": add_trace(state, "detect_conflicts", f"{len(conflicts)} conflict(s)")}


def check_completeness_node(state):
    completeness = check_completeness(state["documents"])
    issues = state["issues"] + missing_document_issues(completeness)
    missing = completeness["missing_required_documents"]
    return {"completeness": completeness, "issues": issues,
            "trace": add_trace(state, "check_completeness", f"missing required: {missing or 'none'}")}


# ---------------------------------------------------------------------------
# 9. Summary and 10. Human review hand-off
# ---------------------------------------------------------------------------
def generate_summary_node(state):
    summary = build_case_summary(
        state["case_id"], state["documents"], state["issues"], state["conflicts"], state["completeness"],
    )
    return {"summary": summary, "trace": add_trace(state, "generate_summary", summary["readiness"])}


def human_review_node(state):
    """
    Decide the case status and hand the case to a human.
    The actual review (editing values, resolving conflicts) happens in the
    Streamlit "Document Review" and "Case Analysis" pages. Nothing is ever
    submitted automatically.
    """
    documents = state["documents"]
    open_conflicts = [c for c in state["conflicts"] if c.get("review_status") != "resolved"]

    if not any(d.get("status") == "extracted" for d in documents):
        status = "failed"
    elif state["issues"] or open_conflicts or any(d.get("needs_category_confirmation") for d in documents):
        status = "needs_review"
    else:
        status = "processed"
    return {"status": status, "trace": add_trace(state, "human_review", f"case status = {status}")}
