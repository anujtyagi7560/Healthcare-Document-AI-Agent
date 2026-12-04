"""
SQLite storage using Python's built-in sqlite3 module (no ORM).

Tables and how they relate:

    cases (1) ──< documents (many)
                     │
                     └── (1) extracted_information   original JSON + human-corrected JSON
    cases (1) ──< validation_issues (many)           missing docs/fields, invalid values, conflicts
    cases (1) ──< audit_history (many)               every processing step and human action

"──<" means one-to-many: one case has many documents, etc.
All queries use "?" placeholders (parameterized SQL) so values are never
pasted into the SQL string - this prevents SQL injection.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id           TEXT PRIMARY KEY,
    patient_label     TEXT,
    created_at        TEXT NOT NULL,
    status            TEXT NOT NULL,          -- processing / needs_review / processed / completed / failed
    review_status     TEXT NOT NULL DEFAULT 'pending',
    completeness_json TEXT,
    summary_json      TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    document_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id                     TEXT NOT NULL REFERENCES cases(case_id),
    filename                    TEXT NOT NULL,
    file_path                   TEXT NOT NULL,
    category                    TEXT,
    category_confidence         REAL,
    category_confirmed          INTEGER NOT NULL DEFAULT 0,
    needs_category_confirmation INTEGER NOT NULL DEFAULT 0,
    status                      TEXT,
    error                       TEXT,
    failed_stage                TEXT,
    extraction_method           TEXT,
    ocr_confidence              REAL,
    extraction_attempts         INTEGER DEFAULT 0,
    text                        TEXT,
    pages_json                  TEXT,
    created_at                  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS extracted_information (
    document_id     INTEGER PRIMARY KEY REFERENCES documents(document_id),
    raw_output      TEXT,
    extracted_json  TEXT,      -- original model output after validation (never edited)
    corrected_json  TEXT,      -- only the fields a human changed
    model_name      TEXT,
    prompt_version  TEXT,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS validation_issues (
    issue_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id        TEXT NOT NULL REFERENCES cases(case_id),
    issue_type     TEXT NOT NULL,   -- missing_document / missing_field / unreadable / invalid_value / conflict
    document_name  TEXT,
    field_name     TEXT,
    details_json   TEXT NOT NULL,
    review_status  TEXT NOT NULL DEFAULT 'open'
);

CREATE TABLE IF NOT EXISTS audit_history (
    audit_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id      TEXT NOT NULL REFERENCES cases(case_id),
    document_id  INTEGER,
    action       TEXT NOT NULL,
    details      TEXT,
    created_at   TEXT NOT NULL
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect(db_path=None):
    """
    Open a connection, commit if everything worked, roll back on error,
    and always close it (open connections lock the file on Windows).
    Usage:  with connect() as connection: ...
    """
    db_path = db_path or settings.DATABASE_PATH
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row  # rows behave like dicts: row["case_id"]
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path=None):
    db_path = db_path or settings.DATABASE_PATH
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as connection:
        connection.executescript(SCHEMA)


def to_json(value):
    return json.dumps(value) if value is not None else None


def from_json(text, default=None):
    return json.loads(text) if text else default


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def add_audit(connection, case_id, action, details=None, document_id=None):
    connection.execute(
        "INSERT INTO audit_history (case_id, document_id, action, details, created_at) VALUES (?, ?, ?, ?, ?)",
        (case_id, document_id, action, details, now()),
    )


def create_case(case_id, patient_label="", db_path=None):
    with connect(db_path) as connection:
        connection.execute(
            "INSERT INTO cases (case_id, patient_label, created_at, status) VALUES (?, ?, ?, ?)",
            (case_id, patient_label, now(), "processing"),
        )
        add_audit(connection, case_id, "case_created", patient_label)


def save_document(connection, case_id, document):
    """Insert a new document row or update an existing one. Returns document_id."""
    values = (
        document.get("category"), document.get("category_confidence"),
        int(bool(document.get("category_confirmed"))), int(bool(document.get("needs_category_confirmation"))),
        document.get("status"), document.get("error"), document.get("failed_stage"),
        document.get("extraction_method"), document.get("ocr_confidence"),
        document.get("extraction_attempts", 0), document.get("text"), to_json(document.get("pages")),
    )
    if document.get("document_id"):
        connection.execute(
            """UPDATE documents SET category=?, category_confidence=?, category_confirmed=?,
               needs_category_confirmation=?, status=?, error=?, failed_stage=?, extraction_method=?,
               ocr_confidence=?, extraction_attempts=?, text=?, pages_json=? WHERE document_id=?""",
            values + (document["document_id"],),
        )
        return document["document_id"]

    cursor = connection.execute(
        """INSERT INTO documents (category, category_confidence, category_confirmed,
           needs_category_confirmation, status, error, failed_stage, extraction_method,
           ocr_confidence, extraction_attempts, text, pages_json, case_id, filename, file_path, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        values + (case_id, document["filename"], str(document["file_path"]), now()),
    )
    return cursor.lastrowid


def save_extraction(connection, document_id, document, model_name, prompt_version):
    connection.execute(
        """INSERT INTO extracted_information
               (document_id, raw_output, extracted_json, corrected_json, model_name, prompt_version, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(document_id) DO UPDATE SET
               raw_output=excluded.raw_output, extracted_json=excluded.extracted_json,
               corrected_json=excluded.corrected_json, model_name=excluded.model_name,
               prompt_version=excluded.prompt_version, updated_at=excluded.updated_at""",
        (document_id, document.get("raw_output"), to_json(document.get("extracted")),
         to_json(document.get("corrections") or {}), model_name, prompt_version, now()),
    )


def replace_issues(connection, case_id, issues, conflicts):
    """Validation results are recomputed on every run, so we replace them."""
    connection.execute("DELETE FROM validation_issues WHERE case_id = ?", (case_id,))
    for issue in issues:
        connection.execute(
            """INSERT INTO validation_issues (case_id, issue_type, document_name, field_name, details_json)
               VALUES (?, ?, ?, ?, ?)""",
            (case_id, issue["issue_type"], issue.get("document"), issue.get("field"), to_json(issue)),
        )
    for conflict in conflicts:
        connection.execute(
            """INSERT INTO validation_issues
                   (case_id, issue_type, document_name, field_name, details_json, review_status)
               VALUES (?, 'conflict', NULL, ?, ?, ?)""",
            (case_id, conflict["field"], to_json(conflict), conflict.get("review_status", "open")),
        )


def save_workflow_result(case_id, state, model_name, prompt_version, db_path=None):
    """
    Save everything the workflow produced. Updates each document dict in
    state["documents"] with its document_id so later saves update, not insert.
    """
    with connect(db_path) as connection:
        for document in state["documents"]:
            document_id = save_document(connection, case_id, document)
            document["document_id"] = document_id
            if document.get("extracted") is not None:
                save_extraction(connection, document_id, document, model_name, prompt_version)

        replace_issues(connection, case_id, state["issues"], state["conflicts"])
        connection.execute(
            "UPDATE cases SET status=?, completeness_json=?, summary_json=? WHERE case_id=?",
            (state["status"], to_json(state["completeness"]), to_json(state["summary"]), case_id),
        )
        for line in state.get("trace", []):
            add_audit(connection, case_id, "workflow_step", line)


def save_corrections(case_id, document_id, corrections, db_path=None):
    """Store human corrections. The original extracted_json is never changed."""
    with connect(db_path) as connection:
        connection.execute(
            "UPDATE extracted_information SET corrected_json=?, updated_at=? WHERE document_id=?",
            (to_json(corrections), now(), document_id),
        )
        add_audit(connection, case_id, "fields_corrected", to_json(corrections), document_id)


def update_document_category(case_id, document_id, category, db_path=None):
    """A human confirmed or changed the category. The document must be re-extracted."""
    with connect(db_path) as connection:
        connection.execute(
            """UPDATE documents SET category=?, category_confirmed=1, needs_category_confirmation=0,
               status='text_extracted', extraction_attempts=0, error=NULL WHERE document_id=?""",
            (category, document_id),
        )
        connection.execute("DELETE FROM extracted_information WHERE document_id=?", (document_id,))
        add_audit(connection, case_id, "category_changed", category, document_id)


def confirm_document_category(case_id, document_id, db_path=None):
    """A human agrees with the predicted category - no re-extraction needed."""
    with connect(db_path) as connection:
        connection.execute(
            "UPDATE documents SET category_confirmed=1, needs_category_confirmation=0 WHERE document_id=?",
            (document_id,),
        )
        add_audit(connection, case_id, "category_confirmed", None, document_id)


def update_conflict_status(case_id, conflict_id, review_status, db_path=None):
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT issue_id, details_json FROM validation_issues WHERE case_id=? AND issue_type='conflict'",
            (case_id,),
        ).fetchall()
        for row in rows:
            details = from_json(row["details_json"])
            if details["conflict_id"] == conflict_id:
                details["review_status"] = review_status
                connection.execute(
                    "UPDATE validation_issues SET review_status=?, details_json=? WHERE issue_id=?",
                    (review_status, to_json(details), row["issue_id"]),
                )
        add_audit(connection, case_id, f"conflict_{review_status}", conflict_id)


def update_case_status(case_id, status, review_status=None, db_path=None):
    with connect(db_path) as connection:
        if review_status:
            connection.execute("UPDATE cases SET status=?, review_status=? WHERE case_id=?",
                               (status, review_status, case_id))
        else:
            connection.execute("UPDATE cases SET status=? WHERE case_id=?", (status, case_id))
        add_audit(connection, case_id, "case_status_changed", status)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def list_cases(db_path=None):
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT c.case_id, c.patient_label, c.created_at, c.status, c.review_status,
                      COUNT(d.document_id) AS document_count
               FROM cases c LEFT JOIN documents d ON d.case_id = c.case_id
               GROUP BY c.case_id ORDER BY c.created_at DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def dashboard_counts(db_path=None):
    with connect(db_path) as connection:
        rows = connection.execute("SELECT status, COUNT(*) AS n FROM cases GROUP BY status").fetchall()
    by_status = {row["status"]: row["n"] for row in rows}
    return {
        "total": sum(by_status.values()),
        "completed": by_status.get("completed", 0),
        "needs_review": by_status.get("needs_review", 0) + by_status.get("processed", 0),
        "failed": by_status.get("failed", 0),
    }


def document_from_row(row, extraction_row):
    document = {
        "document_id": row["document_id"],
        "filename": row["filename"],
        "file_path": row["file_path"],
        "category": row["category"],
        "category_confidence": row["category_confidence"],
        "category_confirmed": bool(row["category_confirmed"]),
        "needs_category_confirmation": bool(row["needs_category_confirmation"]),
        "status": row["status"],
        "error": row["error"],
        "failed_stage": row["failed_stage"],
        "extraction_method": row["extraction_method"],
        "ocr_confidence": row["ocr_confidence"],
        "extraction_attempts": row["extraction_attempts"],
        "text": row["text"],
        "pages": from_json(row["pages_json"], []),
    }
    if extraction_row is not None:
        document["raw_output"] = extraction_row["raw_output"]
        document["extracted"] = from_json(extraction_row["extracted_json"])
        document["corrections"] = from_json(extraction_row["corrected_json"], {})
        document["model_name"] = extraction_row["model_name"]
        document["prompt_version"] = extraction_row["prompt_version"]
    return document


def load_case(case_id, db_path=None):
    """Load a case with its documents, issues and conflicts. Returns None if not found."""
    with connect(db_path) as connection:
        case_row = connection.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if case_row is None:
            return None

        documents = []
        document_rows = connection.execute(
            "SELECT * FROM documents WHERE case_id=? ORDER BY document_id", (case_id,)
        ).fetchall()
        for row in document_rows:
            extraction_row = connection.execute(
                "SELECT * FROM extracted_information WHERE document_id=?", (row["document_id"],)
            ).fetchone()
            documents.append(document_from_row(row, extraction_row))

        issue_rows = connection.execute(
            "SELECT issue_type, details_json FROM validation_issues WHERE case_id=? ORDER BY issue_id", (case_id,)
        ).fetchall()

    issues = [from_json(r["details_json"]) for r in issue_rows if r["issue_type"] != "conflict"]
    conflicts = [from_json(r["details_json"]) for r in issue_rows if r["issue_type"] == "conflict"]
    return {
        "case_id": case_row["case_id"],
        "patient_label": case_row["patient_label"],
        "created_at": case_row["created_at"],
        "status": case_row["status"],
        "review_status": case_row["review_status"],
        "completeness": from_json(case_row["completeness_json"], {}),
        "summary": from_json(case_row["summary_json"], {}),
        "documents": documents,
        "issues": issues,
        "conflicts": conflicts,
    }


def get_audit_history(case_id, db_path=None):
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT created_at, document_id, action, details FROM audit_history WHERE case_id=? ORDER BY audit_id",
            (case_id,),
        ).fetchall()
    return [dict(row) for row in rows]
