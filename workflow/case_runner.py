"""
Glue between the UI, the workflow and the database.

Keeping this outside app.py means the same functions can be tested with
pytest without starting Streamlit.
"""

import uuid
from datetime import datetime

from config import settings
from database import db
from extraction.extractor import get_extractor
from extraction.prompts import PROMPT_VERSION
from utils.file_utils import safe_filename, save_upload, validate_upload
from workflow.graph import stream_workflow


def model_name_for(backend):
    return settings.GEMINI_MODEL if backend == "gemini" else "rule-baseline"


def prompt_version_for(backend):
    return PROMPT_VERSION if backend == "gemini" else None


def new_case_id():
    return f"CASE-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def create_case_with_files(uploaded_files, patient_label=""):
    """
    uploaded_files: list of (filename, file_bytes)
    Validates every file, creates the case, saves valid files.
    Returns (case_id or None, documents, errors).
    """
    errors, valid_files = [], []
    for filename, file_bytes in uploaded_files:
        ok, message = validate_upload(filename, file_bytes)
        if ok:
            valid_files.append((filename, file_bytes))
        else:
            errors.append(message)

    if not valid_files:
        return None, [], errors or ["No files uploaded."]

    case_id = new_case_id()
    db.create_case(case_id, patient_label)
    documents = []
    for filename, file_bytes in valid_files:
        path = save_upload(case_id, filename, file_bytes)
        documents.append({"filename": path.name, "file_path": str(path)})
    return case_id, documents, errors


def process_documents(case_id, documents, backend, previous_conflicts=None, on_step=None):
    """
    Run the LangGraph workflow and save the result.
    on_step(node_name, state) is called after every node (used for UI progress).
    """
    extractor_fn = get_extractor(backend)
    state = None
    for node_name, state in stream_workflow(case_id, documents, extractor_fn, previous_conflicts):
        if on_step:
            on_step(node_name, state)
    db.save_workflow_result(case_id, state, model_name_for(backend), prompt_version_for(backend))
    return state

def add_documents_to_case(case_id, uploaded_files, backend, on_step=None):
    """
    Add more files to an existing case and re-run the workflow.
    New documents have no status yet, so the graph processes only them;
    existing documents are skipped and only validation runs again for them.
    Returns (state or None, errors).
    """
    case = db.load_case(case_id)
    existing_names = {d["filename"] for d in case["documents"]}
    errors, new_documents = [], []

    for filename, file_bytes in uploaded_files:
        ok, message = validate_upload(filename, file_bytes)
        if not ok:
            errors.append(message)
            continue
        if safe_filename(filename) in existing_names:  # check BEFORE saving, so we never overwrite
            errors.append(f"'{filename}' is already in this case.")
            continue
        path = save_upload(case_id, filename, file_bytes)
        existing_names.add(path.name)
        new_documents.append({"filename": path.name, "file_path": str(path)})

    if not new_documents:
        return None, errors or ["No new files to add."]

    documents = case["documents"] + new_documents
    state = process_documents(case_id, documents, backend, case["conflicts"], on_step)
    return state, errors

def rerun_case(case_id, backend, on_step=None):
    """
    Re-run the workflow for a saved case, e.g. after a human correction.
    Already-extracted documents are skipped by the processing nodes, so only
    documents whose category changed are re-extracted; all validation runs again.
    """
    case = db.load_case(case_id)
    return process_documents(case_id, case["documents"], backend, case["conflicts"], on_step)
