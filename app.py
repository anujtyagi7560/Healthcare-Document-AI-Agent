"""
Streamlit user interface.

Run with:   streamlit run app.py

Pages:
  Dashboard        - counts and list of cases
  Create New Case  - upload documents and run the workflow
  Document Review  - view documents, confirm categories, correct extracted values
  Case Analysis    - missing documents/fields, conflicts, completeness, audit history
  Final Summary    - authorization preparation summary + JSON download

All processing logic lives in workflow/ and validation/. This file only
displays data and calls those functions.
"""

import json
from pathlib import Path

import pymupdf
import streamlit as st

from config import settings
from database import db
from extraction.schemas import get_field_names
from utils.doc_helpers import compute_corrections, get_field_value, is_value_corrected
from workflow.case_runner import add_documents_to_case, create_case_with_files, process_documents, rerun_case

st.set_page_config(page_title="Prior Authorization Document Agent", layout="wide")
db.init_db()

PAGES = ["Dashboard", "Create New Case", "Document Review", "Case Analysis", "Final Summary"]
STEP_LABELS = {
    "load_documents": "Loading documents",
    "extract_text": "Extracting text (PDF text / OCR)",
    "classify_documents": "Classifying documents",
    "extract_information": "Extracting information",
    "validate_extraction": "Validating extraction (Pydantic)",
    "detect_missing_fields": "Checking required fields",
    "detect_conflicts": "Comparing documents for conflicts",
    "check_completeness": "Checking case completeness",
    "generate_summary": "Generating summary",
    "human_review": "Preparing for human review",
}


def label(category):
    return settings.CATEGORY_LABELS.get(category or "unknown", category)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar():
    st.sidebar.title("PA Document Agent")
    st.sidebar.caption("Prepares and checks administrative information only. "
                       "It does not make medical decisions or approve/deny requests.")
    page = st.sidebar.radio("Page", PAGES, key="page")

    backends = ["groq", "rules"]
    default_index = backends.index(settings.EXTRACTOR_BACKEND) if settings.EXTRACTOR_BACKEND in backends else 0
    backend = st.sidebar.selectbox(
        "Extractor", backends, index=default_index,
        help="groq = LLM extraction (needs GROQ_API_KEY). rules = regex baseline, no API key.",
    )
    if backend == "groq" and not settings.GROQ_API_KEY:
        st.sidebar.warning("GROQ_API_KEY is not set. Add it to .env or choose the 'rules' extractor.")

    cases = db.list_cases()
    case_ids = [c["case_id"] for c in cases]
    if case_ids:
        current = st.session_state.get("case_id")
        index = case_ids.index(current) if current in case_ids else 0
        st.session_state["case_id"] = st.sidebar.selectbox("Selected case", case_ids, index=index)
    return page, backend


def run_with_progress(action, title):
    """Run a workflow function and show each LangGraph node as it finishes."""
    with st.status(title, expanded=True) as status:
        def on_step(node_name, state):
            st.write(f"✓ {STEP_LABELS.get(node_name, node_name)}")
        state = action(on_step)
        status.update(label=f"Finished - case status: {state['status']}", state="complete", expanded=False)
    return state


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def dashboard_page():
    st.header("Dashboard")
    counts = db.dashboard_counts()
    columns = st.columns(4)
    columns[0].metric("Total cases", counts["total"])
    columns[1].metric("Completed", counts["completed"])
    columns[2].metric("Requiring review", counts["needs_review"])
    columns[3].metric("Failed processing", counts["failed"])

    cases = db.list_cases()
    if cases:
        st.dataframe(cases, width="stretch", hide_index=True)
    else:
        st.info("No cases yet. Go to 'Create New Case' to upload documents.")


def create_case_page(backend):
    st.header("Create New Case")
    st.caption("Use only synthetic / test documents. Sample files are in the sample_documents folder.")

    patient_label = st.text_input("Case label (optional)", placeholder="e.g. Demo case A")
    uploads = st.file_uploader(
        "Upload documents (PDF, JPG, JPEG, PNG)", accept_multiple_files=True,
        type=["pdf", "jpg", "jpeg", "png"],
    )

    if st.button("Create case and process documents", type="primary", disabled=not uploads):
        files = [(upload.name, upload.getvalue()) for upload in uploads]
        case_id, documents, errors = create_case_with_files(files, patient_label)
        for error in errors:
            st.error(error)
        if case_id is None:
            return

        st.session_state["case_id"] = case_id
        try:
            state = run_with_progress(
                lambda on_step: process_documents(case_id, documents, backend, on_step=on_step),
                f"Processing {len(documents)} document(s) for {case_id}",
            )
        except Exception as error:  # unexpected crash - keep the case, show the error
            db.update_case_status(case_id, "failed")
            st.error(f"Processing failed: {error}")
            return

        st.success(f"Case {case_id} processed. Status: {state['status']}. "
                   "Open 'Document Review' in the sidebar to check the results.")
        for document in state["documents"]:
            st.write(f"- **{document['filename']}** → {label(document.get('category'))} ({document['status']})"
                     + (f" - {document['error']}" if document.get("error") else ""))


def show_document_preview(document):
    path = Path(document["file_path"])
    if not path.exists():
        st.warning("Original file not found on disk.")
        return
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            page_number = 1
            if pdf.page_count > 1:
                page_number = st.number_input("Page", 1, pdf.page_count, 1, key=f"page_{document['document_id']}")
            pixmap = pdf[page_number - 1].get_pixmap(dpi=90)
            st.image(pixmap.tobytes("png"), width="stretch")
    else:
        st.image(str(path), width="stretch")


def category_controls(case_id, document, backend):
    """Let the human confirm or change the document category."""
    options = settings.DOCUMENT_CATEGORIES
    current = document.get("category")
    index = options.index(current) if current in options else 0
    key = f"category_{document['document_id']}"
    chosen = st.selectbox("Document category", options, index=index, format_func=label, key=key)

    if document.get("needs_category_confirmation") and not document.get("category_confirmed"):
        st.warning(f"Low classification confidence ({document.get('category_confidence')}). Please confirm.")

    if chosen == current:
        if not document.get("category_confirmed") and st.button("Confirm category", key=f"confirm_{key}"):
            db.confirm_document_category(case_id, document["document_id"])
            rerun_case(case_id, backend)
            st.rerun()
    elif st.button("Change category and re-extract", key=f"change_{key}"):
        db.update_document_category(case_id, document["document_id"], chosen)
        run_with_progress(lambda on_step: rerun_case(case_id, backend, on_step), "Re-extracting document")
        st.rerun()


def field_editor(case_id, document, backend):
    """A form with one text box per field. Shows the original value and evidence."""
    extracted = document.get("extracted") or {}
    field_names = get_field_names(document["category"]) if document.get("category") in settings.DOCUMENT_CATEGORIES \
        else list(extracted)

    with st.form(key=f"form_{document['document_id']}"):
        edited = {}
        for field in field_names:
            details = extracted.get(field) or {}
            current_value = get_field_value(document, field) or ""
            edited[field] = st.text_input(field, value=current_value, key=f"{document['document_id']}_{field}")

            notes = [f"status: {details.get('status', 'missing')}"]
            if details.get("page"):
                notes.append(f"page {details['page']}")
            if is_value_corrected(document, field):
                notes.append(f"✏️ corrected by human (original: {details.get('value')!r})")
            if details.get("evidence"):
                notes.append(f"evidence: \"{details['evidence']}\"")
            st.caption(" | ".join(notes))

        if st.form_submit_button("Save corrections"):
            corrections = compute_corrections(document, edited)
            db.save_corrections(case_id, document["document_id"], corrections)
            rerun_case(case_id, backend)  # re-run validation with the corrected values
            st.success(f"Saved {len(corrections)} corrected field(s) and re-checked the case.")
            st.rerun()


def document_review_page(backend):
    st.header("Document Review")
    case = selected_case()
    if not case:
        return

    for document in case["documents"]:
        title = f"{document['filename']} - {label(document.get('category'))} - {document['status']}"
        with st.expander(title, expanded=document["status"] != "extracted"):
            left, right = st.columns([1, 1])
            with left:
                show_document_preview(document)
                st.caption(f"Text method: {document.get('extraction_method')} | "
                           f"OCR confidence: {document.get('ocr_confidence')} | "
                           f"Extraction attempts: {document.get('extraction_attempts')}")
                if document.get("text"):
                    with st.popover("Show extracted text"):
                        st.text(document["text"])
            with right:
                if document.get("error"):
                    st.error(document["error"])
                if document["status"] == "failed" and document.get("failed_stage") in ("text_extraction", "loading"):
                    st.info("No text could be read from this file, so there is nothing to review.")
                    continue
                if document["status"] == "failed" and document.get("failed_stage") == "extraction":
                    if st.button("Retry extraction", key=f"retry_{document['document_id']}"):
                        # Resetting the category to the same value puts the document back in the queue.
                        db.update_document_category(case["case_id"], document["document_id"], document["category"])
                        run_with_progress(lambda on_step: rerun_case(case["case_id"], backend, on_step),
                                          "Retrying extraction")
                        st.rerun()
                category_controls(case["case_id"], document, backend)
                if document["status"] == "extracted":
                    field_editor(case["case_id"], document, backend)


def add_documents_section(case, backend):
    """Upload more files into an existing case (e.g. the missing ones)."""
    with st.expander("➕ Add documents to this case", expanded=not case["completeness"].get("is_complete")):
        # Changing the key empties the uploader after a successful upload.
        uploader_key = f"add_files_{case['case_id']}_{st.session_state.get('upload_round', 0)}"
        uploads = st.file_uploader(
            "Upload more documents (PDF, JPG, JPEG, PNG)", accept_multiple_files=True,
            type=["pdf", "jpg", "jpeg", "png"], key=uploader_key,
        )
        if st.button("Add and process", disabled=not uploads, key=f"add_btn_{case['case_id']}"):
            files = [(upload.name, upload.getvalue()) for upload in uploads]
            result = {}

            def action(on_step):
                result["state"], result["errors"] = add_documents_to_case(case["case_id"], files, backend, on_step)
                return result["state"] or {"status": "nothing added"}

            run_with_progress(action, f"Adding {len(files)} document(s)")
            for error in result["errors"]:
                st.error(error)
            if result["state"]:
                st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
                st.rerun()

def case_analysis_page(backend):
    st.header("Case Analysis")

    case = selected_case()
    if not case:
        return

    completeness = case["completeness"]

    columns = st.columns(4)
    columns[0].metric(
        "Documents received",
        len(completeness.get("documents_received", []))
    )
    columns[1].metric(
        "Processed",
        len(completeness.get("documents_processed", []))
    )
    columns[2].metric(
        "Failed / pending",
        len(completeness.get("documents_failed", []))
    )
    columns[3].metric(
        "Complete?",
        "Yes" if completeness.get("is_complete") else "No"
    )

    st.subheader("Missing documents")

    missing_docs = completeness.get("missing_required_documents", [])

    if missing_docs:
        for category in missing_docs:
            st.error(f"Required: {label(category)}")
    else:
        st.success("All required documents were received and processed.")

    for category in completeness.get("missing_optional_documents", []):
        st.caption(f"Optional, not provided: {label(category)}")

    # Upload additional documents to the existing case
    add_documents_section(case, backend)

    if completeness.get("documents_failed"):
        st.write("Documents that failed or need attention:")
        st.dataframe(
            completeness["documents_failed"],
            hide_index=True,
            width="stretch"
        )

    st.subheader("Missing, unreadable or invalid information")

    issues = [
        i for i in case["issues"]
        if i["issue_type"] != "missing_document"
    ]

    if issues:
        st.dataframe(
            [
                {
                    "type": i["issue_type"],
                    "document": i["document"],
                    "field": i["field"],
                    "message": i["message"]
                }
                for i in issues
            ],
            hide_index=True,
            width="stretch"
        )
    else:
        st.success("No missing or invalid fields.")

    st.subheader("Conflicting information")

    if not case["conflicts"]:
        st.success("No conflicts between documents.")

    for conflict in case["conflicts"]:
        resolved = conflict["review_status"] == "resolved"

        with st.container(border=True):
            st.markdown(
                f"**{conflict['field']}** - "
                f"{'✅ resolved' if resolved else '⚠️ open'}"
            )

            st.write(conflict["explanation"])

            st.dataframe(
                conflict["values"],
                hide_index=True,
                width="stretch"
            )

            new_status = "open" if resolved else "resolved"

            if st.button(
                "Reopen" if resolved else "Mark as resolved",
                key=f"conflict_{conflict['conflict_id']}"
            ):
                db.update_conflict_status(
                    case["case_id"],
                    conflict["conflict_id"],
                    new_status
                )

                rerun_case(case["case_id"], backend)
                st.rerun()

    with st.expander("Audit history"):
        st.dataframe(
            db.get_audit_history(case["case_id"]),
            hide_index=True,
            width="stretch"
        )
def final_summary_page():
    st.header("Final Summary")
    case = selected_case()
    if not case:
        return

    summary = case["summary"]
    st.info(summary.get("disclaimer", ""))
    st.metric("Readiness", summary.get("readiness", "unknown"))
    st.json(summary, expanded=False)

    st.download_button(
        "Download summary (JSON)",
        data=json.dumps(summary, indent=2),
        file_name=f"{case['case_id']}_summary.json",
        mime="application/json",
    )

    st.divider()
    open_conflicts = [c for c in case["conflicts"] if c["review_status"] != "resolved"]
    if case["status"] == "completed":
        st.success("This case has been reviewed and marked as completed.")
    else:
        if open_conflicts or case["issues"]:
            st.warning("There are still open issues or conflicts. You can still mark the case reviewed "
                       "if you have checked them.")
        if st.button("Mark case as reviewed (completed)", type="primary"):
            db.update_case_status(case["case_id"], "completed", review_status="reviewed")
            st.rerun()


def selected_case():
    case_id = st.session_state.get("case_id")
    if not case_id:
        st.info("No case selected. Create a case first.")
        return None
    case = db.load_case(case_id)
    if case is None:
        st.warning("Selected case not found.")
        return None
    st.caption(f"Case {case['case_id']} | {case['patient_label'] or 'no label'} | status: {case['status']}")
    return case


def main():
    page, backend = sidebar()
    if page == "Dashboard":
        dashboard_page()
    elif page == "Create New Case":
        create_case_page(backend)
    elif page == "Document Review":
        document_review_page(backend)
    elif page == "Case Analysis":
        case_analysis_page(backend)
    else:
        final_summary_page()


main()
