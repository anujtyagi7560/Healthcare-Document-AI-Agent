"""
Run the full workflow on the labelled synthetic dataset and measure it.

Usage (from the project root):
    python -m evaluation.evaluate --extractor gemini     # real LLM (needs GEMINI_API_KEY)
    python -m evaluation.evaluate --extractor rules      # regex baseline, no API key

Results are saved to evaluation/results/<timestamp>_<extractor>.json together
with the model name, prompt version and dataset version, so two runs can be
compared with:  python -m evaluation.compare_runs
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from config import settings
from evaluation.metrics import compare_fields, per_field_metrics, safe_divide, set_metrics, summarize_outcomes
from extraction.extractor import get_extractor
from extraction.prompts import PROMPT_VERSION
from utils.doc_helpers import get_field_value
from workflow.graph import run_workflow

EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVALUATION_DIR / "ground_truth" / "dataset.json"
SAMPLES_DIR = settings.PROJECT_ROOT / "sample_documents"
RESULTS_DIR = EVALUATION_DIR / "results"


def load_dataset(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def run_case(case_name, labelled_documents, extractor_fn):
    """Run the workflow on one case and time it."""
    documents = [
        {"filename": Path(item["file"]).name, "file_path": str(SAMPLES_DIR / item["file"])}
        for item in labelled_documents
    ]
    started = time.perf_counter()
    state = run_workflow(f"eval_{case_name}", documents, extractor_fn)
    return state, round(time.perf_counter() - started, 3)


def evaluate_documents(state, labelled_documents):
    """Classification and field-level outcomes for every document in one case."""
    by_filename = {d["filename"]: d for d in state["documents"]}
    classification, field_outcomes = [], []

    for item in labelled_documents:
        filename = Path(item["file"]).name
        document = by_filename[filename]

        classification.append({
            "file": item["file"], "expected": item["category"], "predicted": document.get("category"),
            "correct": document.get("category") == item["category"],
        })

        # A document that failed gets an all-null prediction, so its fields count as misses.
        predicted = {}
        if document.get("status") == "extracted":
            predicted = {field: get_field_value(document, field) for field in item["fields"]}
        for outcome in compare_fields(predicted, item["fields"]):
            outcome["file"] = item["file"]
            field_outcomes.append(outcome)

    return classification, field_outcomes


def detected_case_items(state):
    """What the system reported for a case: missing fields, missing docs, conflict fields."""
    missing_fields = {(i["document"], i["field"]) for i in state["issues"] if i["issue_type"] == "missing_field"}
    missing_documents = set(state["completeness"].get("missing_required_documents", []))
    conflict_fields = {c["field"] for c in state["conflicts"]}
    return missing_fields, missing_documents, conflict_fields


def failure_counts(documents):
    return {
        "documents": len(documents),
        "ocr_or_text_failures": sum(1 for d in documents if d.get("failed_stage") == "text_extraction"),
        "llm_extraction_failures": sum(1 for d in documents if d.get("failed_stage") == "extraction"),
        "extraction_retries": sum(max(d.get("extraction_attempts", 0) - 1, 0) for d in documents),
        "failure_messages": {d["filename"]: d.get("error") for d in documents if d.get("status") == "failed"},
    }


def evaluate(extractor_name, dataset_path=DEFAULT_DATASET):
    dataset = load_dataset(dataset_path)
    extractor_fn = get_extractor(extractor_name)

    # Group labelled documents by case.
    cases = {}
    for item in dataset["documents"]:
        cases.setdefault(item["case"], []).append(item)

    classification, field_outcomes, all_documents = [], [], []
    predicted_missing, expected_missing = set(), set()
    predicted_conflicts, expected_conflicts = set(), set()
    case_latencies, extraction_latencies = {}, []

    for case_name, labelled_documents in cases.items():
        print(f"Running {case_name} ({len(labelled_documents)} documents)...")
        state, seconds = run_case(case_name, labelled_documents, extractor_fn)
        case_latencies[case_name] = seconds
        all_documents.extend(state["documents"])
        extraction_latencies.extend(d["extraction_seconds"] for d in state["documents"] if "extraction_seconds" in d)

        case_classification, case_outcomes = evaluate_documents(state, labelled_documents)
        classification.extend(case_classification)
        field_outcomes.extend(case_outcomes)

        expectations = dataset["cases"][case_name]
        if expectations.get("evaluate_case_level", True):
            missing_fields, missing_documents, conflict_fields = detected_case_items(state)
            predicted_missing |= {(case_name, doc, field) for doc, field in missing_fields}
            predicted_missing |= {(case_name, "document", cat) for cat in missing_documents}
            expected_missing |= {(case_name, doc, field) for doc, field in expectations["expected_missing_fields"]}
            expected_missing |= {(case_name, "document", cat) for cat in expectations["expected_missing_documents"]}
            predicted_conflicts |= {(case_name, field) for field in conflict_fields}
            expected_conflicts |= {(case_name, field) for field in expectations["expected_conflict_fields"]}

    errors = [o for o in field_outcomes if not o["correct"]]
    return {
        "run_info": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "extractor": extractor_name,
            "model_name": settings.GEMINI_MODEL if extractor_name == "gemini" else "rule-baseline",
            "prompt_version": PROMPT_VERSION if extractor_name == "gemini" else None,
            "dataset_version": dataset["dataset_version"],
            "documents": len(classification),
        },
        "metrics": {
            "classification_accuracy": safe_divide(sum(c["correct"] for c in classification), len(classification)),
            "extraction": summarize_outcomes(field_outcomes),
            "missing_information_detection": set_metrics(predicted_missing, expected_missing),
            "conflict_detection": set_metrics(predicted_conflicts, expected_conflicts),
        },
        "latency_seconds": {
            "per_case": case_latencies,
            "mean_extraction_call": safe_divide(sum(extraction_latencies), len(extraction_latencies)),
        },
        "failures": failure_counts(all_documents),
        "per_field": per_field_metrics(field_outcomes),
        "classification": classification,
        "errors": errors,  # every wrong field - read these, not just the averages
    }


def print_report(results):
    info, metrics = results["run_info"], results["metrics"]
    print("\n" + "=" * 70)
    print(f"Extractor: {info['extractor']} | model: {info['model_name']} | prompt: {info['prompt_version']} "
          f"| dataset: {info['dataset_version']} | documents: {info['documents']}")
    print("=" * 70)
    print(f"Classification accuracy:   {metrics['classification_accuracy']}")
    e = metrics["extraction"]
    print(f"Field extraction:          precision={e['precision']} recall={e['recall']} f1={e['f1']} "
          f"accuracy={e['accuracy']}  (TP={e['tp']} FP={e['fp']} FN={e['fn']}, {e['fields']} fields)")
    m = metrics["missing_information_detection"]
    print(f"Missing-info detection:    precision={m['precision']} recall={m['recall']} f1={m['f1']}")
    c = metrics["conflict_detection"]
    print(f"Conflict detection:        precision={c['precision']} recall={c['recall']} f1={c['f1']}")
    print(f"Latency (s):               {results['latency_seconds']}")
    failures = {k: v for k, v in results["failures"].items() if k != "failure_messages"}
    print(f"Failures:                  {failures}")
    for name, message in results["failures"]["failure_messages"].items():
        print(f"   - {name}: {message[:150]}")

    print(f"\nWrong fields ({len(results['errors'])}):")
    for error in results["errors"]:
        print(f"   {error['file']:<38} {error['field']:<20} expected={error['expected']!r:<32} "
              f"got={error['predicted']!r}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate extraction and validation on the synthetic dataset.")
    parser.add_argument("--extractor", choices=["gemini", "rules"], default=settings.EXTRACTOR_BACKEND)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()

    results = evaluate(args.extractor, args.dataset)
    print_report(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"{stamp}_{args.extractor}.json"
    output_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
