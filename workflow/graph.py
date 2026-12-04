"""
Builds the LangGraph workflow.

    START
      -> load_documents
      -> extract_text
      -> (if there is new text) classify_documents     (else skip to detect_missing_fields)
      -> extract_information  <------------------+
      -> validate_extraction                     |  retry loop (max MAX_EXTRACTION_ATTEMPTS)
      -> (any document to retry?) ---- yes ------+
      -> detect_missing_fields
      -> detect_conflicts
      -> check_completeness
      -> generate_summary
      -> human_review
    END
"""

from langgraph.graph import END, START, StateGraph

from workflow import nodes
from workflow.state import CaseState


def build_graph(extractor_fn):
    """
    extractor_fn(document_text, category) -> raw JSON string.
    Passing it in (instead of importing Gemini here) lets us use the rule
    baseline or a fake extractor in tests without changing the graph.
    """

    def extract_information(state):
        return nodes.extract_information_node(state, extractor_fn)

    builder = StateGraph(CaseState)

    builder.add_node("load_documents", nodes.load_documents_node)
    builder.add_node("extract_text", nodes.extract_text_node)
    builder.add_node("classify_documents", nodes.classify_documents_node)
    builder.add_node("extract_information", extract_information)
    builder.add_node("validate_extraction", nodes.validate_extraction_node)
    builder.add_node("detect_missing_fields", nodes.detect_missing_fields_node)
    builder.add_node("detect_conflicts", nodes.detect_conflicts_node)
    builder.add_node("check_completeness", nodes.check_completeness_node)
    builder.add_node("generate_summary", nodes.generate_summary_node)
    builder.add_node("human_review", nodes.human_review_node)

    builder.add_edge(START, "load_documents")
    builder.add_edge("load_documents", "extract_text")
    builder.add_conditional_edges(
        "extract_text",
        nodes.route_after_text_extraction,
        {"classify_documents": "classify_documents", "detect_missing_fields": "detect_missing_fields"},
    )
    builder.add_edge("classify_documents", "extract_information")
    builder.add_edge("extract_information", "validate_extraction")
    builder.add_conditional_edges(
        "validate_extraction",
        nodes.route_after_validation,
        {"extract_information": "extract_information", "detect_missing_fields": "detect_missing_fields"},
    )
    builder.add_edge("detect_missing_fields", "detect_conflicts")
    builder.add_edge("detect_conflicts", "check_completeness")
    builder.add_edge("check_completeness", "generate_summary")
    builder.add_edge("generate_summary", "human_review")
    builder.add_edge("human_review", END)

    return builder.compile()


def stream_workflow(case_id, documents, extractor_fn, previous_conflicts=None):
    """
    Run the pipeline step by step. After every node it yields
        (node_name, current_state)
    so the UI can show progress ("classify_documents finished...").

    documents: list of dicts with at least "filename" and "file_path".
               Documents that were already processed (status "extracted")
               are not re-processed - only the validation steps run again.
    previous_conflicts: conflicts from an earlier run, so conflicts a human
               already marked "resolved" stay resolved.
    """
    graph = build_graph(extractor_fn)
    state = {
        "case_id": case_id,
        "documents": documents,
        "issues": [],
        "conflicts": previous_conflicts or [],
        "completeness": {},
        "summary": {},
        "status": "processing",
        "trace": [],
    }
    # stream_mode="updates" gives us {node_name: the dict that node returned}.
    # Our state has no special merge rules, so merging is a plain dict.update().
    # recursion_limit caps the number of steps, a safety net on top of the retry limit.
    for chunk in graph.stream(dict(state), config={"recursion_limit": 60}, stream_mode="updates"):
        for node_name, update in chunk.items():
            state.update(update)
            yield node_name, state


def run_workflow(case_id, documents, extractor_fn, previous_conflicts=None):
    """Run the whole pipeline and return only the final state."""
    state = None
    for _, state in stream_workflow(case_id, documents, extractor_fn, previous_conflicts):
        pass
    return state
