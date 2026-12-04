"""
Compare two evaluation runs and flag regressions.

Usage (from the project root):
    python -m evaluation.compare_runs                        # compare the two most recent runs
    python -m evaluation.compare_runs OLD.json NEW.json      # compare specific runs
    python -m evaluation.compare_runs --threshold 0.05

A metric "regresses" if it drops by more than --threshold (default 0.02).
The script exits with code 1 when there is a regression, so it can be used
as a check before merging a prompt or model change.
"""

import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# (label, path inside the results JSON)
HEADLINE_METRICS = [
    ("classification_accuracy", ["metrics", "classification_accuracy"]),
    ("extraction_precision", ["metrics", "extraction", "precision"]),
    ("extraction_recall", ["metrics", "extraction", "recall"]),
    ("extraction_f1", ["metrics", "extraction", "f1"]),
    ("extraction_accuracy", ["metrics", "extraction", "accuracy"]),
    ("missing_info_f1", ["metrics", "missing_information_detection", "f1"]),
    ("conflict_f1", ["metrics", "conflict_detection", "f1"]),
]


def get_nested(data, path):
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def latest_two_runs():
    runs = sorted(RESULTS_DIR.glob("*.json"))
    if len(runs) < 2:
        sys.exit("Need at least two result files in evaluation/results/. Run the evaluation twice first.")
    return runs[-2], runs[-1]


def format_delta(old, new):
    if old is None or new is None:
        return "n/a"
    return f"{new - old:+.4f}"


def compare(old_results, new_results, threshold):
    regressions = []
    print(f"{'metric':<28}{'old':>10}{'new':>10}{'change':>10}")
    print("-" * 58)
    for label, path in HEADLINE_METRICS:
        old, new = get_nested(old_results, path), get_nested(new_results, path)
        flag = ""
        if old is not None and new is not None and old - new > threshold:
            flag = "  <-- REGRESSION"
            regressions.append(label)
        print(f"{label:<28}{str(old):>10}{str(new):>10}{format_delta(old, new):>10}{flag}")

    print("\nPer-field F1 changes:")
    old_fields, new_fields = old_results.get("per_field", {}), new_results.get("per_field", {})
    for field in sorted(set(old_fields) | set(new_fields)):
        old = (old_fields.get(field) or {}).get("f1")
        new = (new_fields.get(field) or {}).get("f1")
        if old != new:
            flag = "  <-- worse" if old is not None and new is not None and old - new > threshold else ""
            print(f"   {field:<25}{str(old):>10}{str(new):>10}{format_delta(old, new):>10}{flag}")

    # Show errors that are NEW in this run - the most useful thing to look at.
    old_errors = {(e["file"], e["field"]) for e in old_results.get("errors", [])}
    new_errors = [e for e in new_results.get("errors", []) if (e["file"], e["field"]) not in old_errors]
    if new_errors:
        print("\nNew errors in this run:")
        for e in new_errors:
            print(f"   {e['file']}  {e['field']}: expected={e['expected']!r} got={e['predicted']!r}")
    return regressions


def main():
    parser = argparse.ArgumentParser(description="Compare two evaluation runs.")
    parser.add_argument("runs", nargs="*", help="OLD.json NEW.json (default: two most recent runs)")
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()

    if len(args.runs) == 2:
        old_path, new_path = Path(args.runs[0]), Path(args.runs[1])
    elif not args.runs:
        old_path, new_path = latest_two_runs()
    else:
        sys.exit("Give either zero or two result files.")

    old_results = json.loads(old_path.read_text(encoding="utf-8"))
    new_results = json.loads(new_path.read_text(encoding="utf-8"))

    for name, results in (("OLD", old_results), ("NEW", new_results)):
        info = results["run_info"]
        print(f"{name}: {info['timestamp']}  extractor={info['extractor']}  model={info['model_name']}  "
              f"prompt={info['prompt_version']}  dataset={info['dataset_version']}")
    if old_results["run_info"]["dataset_version"] != new_results["run_info"]["dataset_version"]:
        print("WARNING: different dataset versions - the numbers are not directly comparable.")
    print()

    regressions = compare(old_results, new_results, args.threshold)
    if regressions:
        print(f"\nRegressions found: {', '.join(regressions)}")
        sys.exit(1)
    print("\nNo regressions above the threshold.")


if __name__ == "__main__":
    main()
