"""
The workflow state: one dict that is passed from node to node.

LangGraph works like this:
  - Each node is a normal Python function: it receives the current state
    and returns a dict with ONLY the keys it wants to update.
  - LangGraph merges that update into the state and calls the next node.

CaseState describes the keys. TypedDict is only a type hint - at runtime the
state is a plain dict, which keeps things easy to print and debug.
"""

from typing import TypedDict


class CaseState(TypedDict):
    case_id: str

    # One dict per uploaded document. Main keys:
    #   filename, file_path          - where the file is
    #   status                       - pending / text_extracted / classified / raw_extracted /
    #                                  retry / extracted / needs_category / failed
    #   error, failed_stage          - why and where it failed (if it failed)
    #   pages, text                  - extracted text (per page, and joined)
    #   extraction_method            - "pdf_text", "ocr" or "mixed"
    #   ocr_confidence               - average OCR confidence (None if no OCR)
    #   category, category_confidence, needs_category_confirmation, category_confirmed
    #   extraction_attempts          - how many times we called the extractor
    #   raw_output                   - raw text returned by the LLM / extractor
    #   extracted                    - validated fields {field: {value, page, evidence, status}}
    #   corrections                  - human-corrected values {field: value}
    documents: list[dict]

    issues: list[dict]       # missing documents / missing fields / unreadable / invalid values
    conflicts: list[dict]    # cross-document conflicts
    completeness: dict       # which documents were received / processed / missing
    summary: dict            # final authorization preparation summary
    status: str              # overall case status
    trace: list[str]         # "node_name: what happened" - for debugging and the audit log
