"""
Case completeness: did we receive (and successfully process) every required document?

Which documents are required comes from config/settings.py -> REQUIRED_DOCUMENTS.
These are demo rules for this project, not real insurance requirements.
"""

from config import settings


def check_completeness(documents, required_documents=None):
    required_documents = required_documents or settings.REQUIRED_DOCUMENTS

    received = [{"document": d.get("filename"), "category": d.get("category")} for d in documents]
    processed = [d for d in documents if d.get("status") == "extracted"]
    failed = [d for d in documents if d.get("status") != "extracted"]

    processed_categories = {d.get("category") for d in processed}

    missing_required = [
        category for category, is_required in required_documents.items()
        if is_required and category not in processed_categories
    ]
    missing_optional = [
        category for category, is_required in required_documents.items()
        if not is_required and category not in processed_categories
    ]

    return {
        "documents_received": received,
        "documents_processed": [{"document": d.get("filename"), "category": d.get("category")} for d in processed],
        "documents_failed": [
            {"document": d.get("filename"), "status": d.get("status"), "error": d.get("error")} for d in failed
        ],
        "missing_required_documents": missing_required,
        "missing_optional_documents": missing_optional,
        "is_complete": not missing_required,
    }


def missing_document_issues(completeness):
    """Turn missing required documents into issues (same format as missing_fields.py)."""
    return [
        {
            "issue_type": "missing_document",
            "document": None,
            "category": category,
            "field": None,
            "message": f"Required document missing: {settings.CATEGORY_LABELS.get(category, category)}",
        }
        for category in completeness["missing_required_documents"]
    ]
