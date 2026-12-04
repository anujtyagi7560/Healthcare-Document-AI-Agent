# Healthcare Prior Authorization Document Intelligence Agent

A portfolio project that reads the documents behind a prior authorization request (medical
report, prescription, insurance details, lab report), extracts the key administrative
information into a validated structure, and checks the case for **missing documents, missing
fields, unreadable files and conflicting information across documents** before a human reviews it.

> **Scope:** this system only prepares and checks administrative information. It does **not**
> make medical decisions and does **not** approve or reject insurance requests.
>
> **Data:** every document in `sample_documents/` is synthetic. All names, IDs and results are fictional.

---

## 1. Problem statement

Before a prior authorization request can be submitted, admin staff collect several documents,
copy patient, medication and insurance details out of them, check nothing required is missing,
and notice when documents disagree (for example "John Smith" on the prescription but
"Jonathan Smith" on the insurance card). This is slow and error-prone.

This project automates the *preparation and checking* part:

| Step | How |
|---|---|
| Read digital PDFs | PyMuPDF text extraction |
| Read scanned PDFs and photos | PaddleOCR (automatic fallback when a PDF page has no text) |
| Identify the document type | Weighted keyword classifier with a confidence score |
| Extract structured fields | Google Gemini → JSON → validated with Pydantic |
| Catch invented values | Every value is checked against the document text |
| Missing fields / documents | Deterministic rules from `config/settings.py` |
| Cross-document conflicts | Deterministic comparison after normalization |
| Human review | Streamlit pages to correct values, confirm categories and resolve conflicts |
| Storage | SQLite (cases, documents, extractions, issues, audit history) |
| Evaluation | Labelled synthetic dataset, precision/recall/F1, run comparison |

## 2. Architecture

```
Streamlit UI (app.py)
   │  create case / upload / review / resolve
   ▼
workflow/case_runner.py ──► database/db.py (SQLite)
   │
   ▼
LangGraph workflow (workflow/graph.py)

 START
   → load_documents          check file exists + allowed type
   → extract_text            PyMuPDF; OCR fallback for scanned pages and images
   → [route] any new text?  ── no ──────────────────────────────┐
   → classify_documents      keyword scores → category + confidence│
   → extract_information  ◄──┐  Gemini (or rule baseline)          │
   → validate_extraction     │  Pydantic + "is the value in the text?"
   → [route] retry needed? ──┘  (max MAX_EXTRACTION_ATTEMPTS)       │
   → detect_missing_fields  ◄──────────────────────────────────────┘
   → detect_conflicts
   → check_completeness
   → generate_summary
   → human_review            sets case status; humans review in the UI
 END
```

Each node handles only the documents in the status it expects. So a failed document is skipped
by later steps. And re-running the graph after a human edit re-extracts only the documents whose
category changed, then re-runs all validation.

## 3. Technology stack

Python 3.11 · Streamlit · PyMuPDF · PaddleOCR 3.x · Google Gen AI SDK (`google-genai`) ·
Pydantic v2 · LangGraph · SQLite (`sqlite3`) · Pytest

There is no vector database: this project is about extraction and validation, not retrieval.

## 4. Folder structure

```
healthcare_document_agent/
├── app.py                         Streamlit UI (5 pages)
├── requirements.txt / .env.example / pytest.ini
├── config/settings.py             API key, model, thresholds, required docs & fields
├── document_processing/
│   ├── pdf_extractor.py           PDF text + OCR fallback, page markers
│   ├── image_ocr.py               PaddleOCR wrapper, groups OCR boxes into lines
│   └── classifier.py              keyword-based document classifier
├── extraction/
│   ├── schemas.py                 Pydantic models for the 4 document types
│   ├── prompts.py                 extraction prompt + PROMPT_VERSION
│   ├── extractor.py               Gemini call, JSON parsing, validation, evidence check
│   └── rule_extractor.py          regex baseline (no API key needed)
├── workflow/
│   ├── state.py                   CaseState TypedDict
│   ├── nodes.py                   one function per LangGraph node
│   ├── graph.py                   builds and runs the StateGraph
│   └── case_runner.py             glue: UI ↔ workflow ↔ database
├── validation/
│   ├── missing_fields.py          missing / unreadable / invalid values
│   ├── conflict_detection.py      cross-document comparison
│   └── completeness.py            required documents check
├── database/db.py                 SQLite schema and queries
├── utils/                         normalization, file checks, summary, helpers
├── evaluation/
│   ├── evaluate.py                runs the dataset, saves metrics JSON
│   ├── metrics.py                 precision / recall / F1 / accuracy
│   ├── compare_runs.py            finds regressions between two runs
│   ├── ground_truth/dataset.json  labels for every sample document
│   └── results/                   saved evaluation runs
├── sample_documents/              synthetic documents + generate_samples.py
├── tests/                         pytest suite (no API calls, no OCR downloads)
├── README.md
└── LEARNING_GUIDE.md              detailed explanation for interview preparation
```

## 5. Installation (Windows 10/11)

Use **Python 3.11** (64-bit). PaddlePaddle publishes Windows wheels for 3.9–3.13, and 3.11 is the
safest choice. Run these in PowerShell from the project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activate script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from cmd.

If `pip install paddlepaddle` fails on your machine, install it with the command for your system
from the official PaddlePaddle install page, then run `pip install -r requirements.txt` again.

**OCR models:** the first time a scanned page or image is processed, PaddleOCR downloads its models
(roughly 100 MB, needs internet once). The first OCR call is therefore slow, and later calls are faster.

## 6. API key setup

```powershell
copy .env.example .env
```

Open `.env` and set `GEMINI_API_KEY` (get one from Google AI Studio). You can change
`GEMINI_MODEL` without touching code. Never commit `.env`.

No key? Choose the **rules** extractor in the app's sidebar, or set `EXTRACTOR_BACKEND=rules`.
Everything still works, using the regex baseline instead of the LLM.

## 7. Run the application

```powershell
streamlit run app.py
```

Then open http://localhost:8501:

1. **Create New Case**: upload the files from `sample_documents/case_b/` and click *Create case and process documents*.
2. **Document Review**: open each document, confirm its category, and fix values (e.g. type the missing dosage).
3. **Case Analysis**: see missing documents/fields and the *John Smith vs Jonathan Smith* conflict, and mark it resolved.
4. **Final Summary**: download the JSON summary and mark the case reviewed.

To regenerate the sample documents: `python sample_documents/generate_samples.py`

## 8. Run the tests

```powershell
python -m pytest -q
```

The tests never call Gemini and never download OCR models. The LLM is replaced by fake functions
that return fixed JSON, and PaddleOCR is replaced by a fake engine with the same `predict()` output
format.

## 9. Run the evaluation

```powershell
python -m evaluation.evaluate --extractor gemini     # needs GEMINI_API_KEY
python -m evaluation.evaluate --extractor rules      # baseline, no key
python -m evaluation.compare_runs                    # compares the two most recent runs
```

Each run prints the metrics and **every wrong field** (expected vs. predicted). It also saves
`evaluation/results/<timestamp>_<extractor>.json` with the model name, prompt version, dataset
version, metrics, per-field metrics, latency and failure counts. `compare_runs` flags any metric
that dropped by more than 0.02 and exits with code 1, so you can use it as a check after changing
the prompt (bump `PROMPT_VERSION` in `extraction/prompts.py`) or the model.

Metrics reported: classification accuracy, field-level precision / recall / F1 / accuracy,
missing-information detection P/R/F1, conflict detection P/R/F1, latency, OCR/text failures,
LLM failures and retries.

## 10. Example workflow (case B, rule extractor)

```
load_documents: 4 new document(s) ready
extract_text: B_insurance.pdf -> text_extracted; ...
classify_documents: B_insurance.pdf -> insurance (confidence 0.67); B_lab_report.pdf -> lab_report (confidence 1.0); ...
extract_information: ... attempt 1 -> raw_extracted
validate_extraction: ... -> extracted
detect_missing_fields: 1 issue(s)            # dosage missing on the prescription
detect_conflicts: 1 conflict(s)              # John Smith vs Jonathan Smith
check_completeness: missing required: none
generate_summary: needs review - unresolved conflicts
human_review: case status = needs_review
```

## 11. What was tested, and what was not

Tested in the development environment (Linux, Python 3.13):

- `pytest`: **101 tests pass**. They cover imports, file validation, PDF extraction (digital, scanned
  fallback, multi-page, corrupted), the OCR integration (with a fake PaddleOCR engine),
  classification, Pydantic validation, malformed JSON, the mocked Gemini call including retry and
  no-retry errors, missing-field rules, conflict detection, completeness, the LangGraph workflow
  (retries, retry limit, OCR-failure routing, re-running after corrections), SQLite operations,
  metrics, and Streamlit startup and page rendering (`streamlit.testing`).
- The Streamlit app was started as a real server and used in a browser: uploading case files,
  correcting a field (the missing-dosage issue disappeared), and viewing the conflict.
- The evaluation pipeline ran end to end with the rule baseline.

**Not tested** in the development environment:

- **Real Gemini calls.** There was no API key or network access to Google. The Gemini code follows the
  current `google-genai` SDK (`client.models.generate_content` with `response_mime_type="application/json"`)
  and is unit-tested with a fake client, but it has not been run against the live API.
  No Gemini accuracy numbers are reported, because none were measured.
- **Real PaddleOCR inference.** The model download servers were not reachable. The OCR wrapper targets the
  PaddleOCR 3.x `predict()` output (`rec_texts`, `rec_scores`, `rec_boxes`) and is tested with a fake
  engine. Run `python -m evaluation.evaluate --extractor rules` on your machine to see real OCR
  results on the scanned PDF, the PNG and the low-quality JPG.
- **Windows.** The code uses `pathlib` and closes every SQLite connection, so it should run on Windows,
  but it was not executed on Windows.

## 12. Known limitations

- **Tiny synthetic dataset.** There are 9 documents in 3 cases, so the metrics show whether the pipeline
  works, not real-world accuracy. The samples use clean "Label: value" layouts, which makes them
  much easier than real faxes. That is also why the regex baseline scores well on the digital PDFs.
- The rule baseline only reads "Label: value" lines and misses facts written in sentences
  (e.g. symptoms in case B).
- One value per field: a lab report with many tests, or a prescription with several drugs, is
  reduced to the first one.
- The keyword classifier depends on the vocabulary in `classifier.py`. Unusual layouts will get low
  confidence, and the user is then asked to confirm the category.
- The "value appears in the text" check uses exact matching after normalization. A correct value that
  the LLM reformatted (e.g. a date) is flagged as `not_found_in_text` for a human to check.
- Day-first dates (`03/07/1972` = 3 July) are assumed when parsing.
- No authentication, encryption or PHI compliance controls. Do not use with real patient data.

## 13. Future improvements

- A larger, more varied labelled dataset (handwriting, multi-page faxes, real layouts) and per-category metrics.
- Fuzzy evidence matching, and returning OCR word boxes so the UI can highlight where a value came from.
- Lists of medications and lab tests instead of a single value.
- An LLM fallback for classification when keyword confidence is low.
- Gemini's native `response_schema` with the Pydantic models, compared against the current prompt-only approach.
- Cost tracking per document (token counts from the API response).
