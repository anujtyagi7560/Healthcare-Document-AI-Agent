"""Tests for evaluation metrics, the evaluation pipeline (rule baseline) and Streamlit startup."""

from pathlib import Path

from evaluation import compare_runs
from evaluation.evaluate import evaluate
from evaluation.metrics import compare_fields, precision_recall_f1, set_metrics, summarize_outcomes

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


# ---------------------------------------------------------------- metrics
def test_precision_recall_f1():
    assert precision_recall_f1(8, 2, 2) == {"precision": 0.8, "recall": 0.8, "f1": 0.8}
    assert precision_recall_f1(0, 0, 0) == {"precision": None, "recall": None, "f1": None}
    assert precision_recall_f1(0, 3, 0)["f1"] == 0.0


def test_field_comparison_counts_wrong_value_as_fp_and_fn():
    predicted = {"name": "John Smith", "dosage": "20 mg", "duration": None, "frequency": "daily"}
    expected = {"name": "john smith", "dosage": "40 mg", "duration": "30 days", "frequency": None}
    summary = summarize_outcomes(compare_fields(predicted, expected))
    # name: TP | dosage: FP+FN | duration: FN | frequency: FP (invented)
    assert (summary["tp"], summary["fp"], summary["fn"]) == (1, 2, 2)
    assert summary["accuracy"] == 0.25


def test_set_metrics():
    result = set_metrics({("c", "patient_name"), ("c", "dosage")}, {("c", "patient_name")})
    assert (result["tp"], result["fp"], result["fn"], result["precision"], result["recall"]) == (1, 1, 0, 0.5, 1.0)


# ---------------------------------------------------------------- evaluation pipeline
def test_evaluation_runs_on_dataset_with_rule_baseline(fake_ocr):
    """
    Uses the rule baseline and a FAKE OCR engine, so the OCR'd documents get
    wrong text on purpose. We only check that the pipeline runs and reports
    sensible structure, not the exact scores.
    """
    results = evaluate("rules")
    assert results["run_info"]["documents"] == 9
    assert results["run_info"]["dataset_version"] == "v1"
    metrics = results["metrics"]
    for key in ["classification_accuracy", "extraction", "missing_information_detection", "conflict_detection"]:
        assert key in metrics
    # Planted conflict in case B is found on the digital PDFs.
    assert metrics["conflict_detection"]["tp"] == 1
    assert results["errors"], "fake OCR text should cause visible errors"


def test_compare_runs_flags_regression(tmp_path, capsys):
    def result(f1):
        return {"run_info": {"timestamp": "t", "extractor": "x", "model_name": "m", "prompt_version": "v1",
                             "dataset_version": "v1"},
                "metrics": {"extraction": {"f1": f1}}, "per_field": {}, "errors": []}

    regressions = compare_runs.compare(result(0.90), result(0.80), threshold=0.02)
    assert regressions == ["extraction_f1"]
    assert compare_runs.compare(result(0.90), result(0.89), threshold=0.02) == []


# ---------------------------------------------------------------- Streamlit
def test_streamlit_app_starts_without_errors(temp_storage):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()
    assert not app.exception
    assert app.header[0].value == "Dashboard"


def test_streamlit_pages_render_for_a_processed_case(temp_storage, samples_dir):
    from streamlit.testing.v1 import AppTest
    from workflow import case_runner

    files = [(p.name, p.read_bytes()) for p in sorted((samples_dir / "case_b").glob("*.pdf"))]
    case_id, documents, _ = case_runner.create_case_with_files(files, "demo")
    case_runner.process_documents(case_id, documents, "rules")

    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()
    for page in ["Document Review", "Case Analysis", "Final Summary", "Create New Case"]:
        app.sidebar.radio(key="page").set_value(page).run()
        assert not app.exception, f"{page} raised {app.exception}"
        if page == "Case Analysis":
            assert any("patient_name" in m.value for m in app.markdown)  # the conflict is shown
