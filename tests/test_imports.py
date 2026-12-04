import importlib

import pytest

MODULES = [
    "config.settings",
    "document_processing.pdf_extractor",
    "document_processing.image_ocr",
    "document_processing.classifier",
    "extraction.schemas",
    "extraction.prompts",
    "extraction.extractor",
    "extraction.rule_extractor",
    "workflow.state",
    "workflow.nodes",
    "workflow.graph",
    "workflow.case_runner",
    "validation.missing_fields",
    "validation.conflict_detection",
    "validation.completeness",
    "database.db",
    "evaluation.metrics",
    "evaluation.evaluate",
    "evaluation.compare_runs",
    "utils.normalize",
    "utils.file_utils",
    "utils.doc_helpers",
    "utils.summary",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
