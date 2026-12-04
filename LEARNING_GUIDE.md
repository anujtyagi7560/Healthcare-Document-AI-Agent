# Learning Guide

This guide explains how every part of the project works, so you can explain it, debug it and
extend it yourself, and answer interview questions about it. Read it alongside the code: every
function named here exists in the repository.

---

## 1. The big picture: how data moves through the system

Follow one file, `B_prescription.pdf`, from upload to summary:

```
1. Upload (app.py → case_runner.create_case_with_files)
   validate_upload() checks: allowed extension? not empty? not too big? opens without error?
   save_upload() writes it to data/uploads/<case_id>/B_prescription.pdf
   The document is now a dict:  {"filename": "B_prescription.pdf", "file_path": "..."}

2. LangGraph workflow (case_runner.process_documents → graph.stream_workflow)
   load_documents      status: None → "pending"
   extract_text        PyMuPDF finds text on page 1 → status "text_extracted"
                       doc["text"] = "--- Page 1 ---\nGREENFIELD ... Medication: Semaglutide ..."
   classify_documents  keyword scores → "prescription", confidence 0.89 → status "classified"
   extract_information Gemini returns a JSON string → doc["raw_output"], status "raw_extracted"
   validate_extraction Pydantic parses it, then each value is looked up in the text
                       doc["extracted"] = {"medication_name": {"value": "Semaglutide", "page": 1,
                                           "evidence": "Medication: Semaglutide", "status": "verified"},
                                           "dosage": {"value": null, ..., "status": "missing"}, ...}
                       status "extracted"
   detect_missing_fields  dosage is required for prescriptions → issue "missing_field"
   detect_conflicts       patient_name differs from the insurance document → conflict
   check_completeness     all required document types present → is_complete = True
   generate_summary       builds the JSON summary
   human_review           issues exist → case status "needs_review"

3. Save (db.save_workflow_result) → rows in documents, extracted_information,
   validation_issues, audit_history; cases.status updated.

4. Human review (app.py)
   The user types "0.25 mg" into dosage → compute_corrections() → {"dosage": "0.25 mg"}
   db.save_corrections() stores it in corrected_json (the original stays in extracted_json)
   case_runner.rerun_case() runs the graph again: every document is already "extracted",
   so only the validation nodes do any work → the missing-dosage issue disappears.
```

Remember one rule: **documents are plain dicts, and their `status` decides which node works on them.**

---

## 2. How a PDF is processed (`document_processing/pdf_extractor.py`)

A PDF can hold two very different things:

- **Digital PDF** (exported from Word or an EHR): the characters are stored as text objects.
  `page.get_text("text")` returns them exactly, instantly, with no errors.
- **Scanned PDF**: each page is just a photo. `get_text()` returns an empty string.

`extract_pdf_text(file_path)` goes page by page:

1. `text = page.get_text("text").strip()`
2. If `len(text) >= MIN_TEXT_CHARS_PER_PAGE` (30), keep it, with `method = "pdf_text"`.
3. Otherwise `render_page_to_image(page)` draws the page as a 200-DPI image
   (`page.get_pixmap(dpi=200)` → PIL image) and `run_ocr(image)` reads it, with `method = "ocr"`.

Why per page rather than per file? A real fax packet can mix typed pages with scanned pages.

`join_pages(pages)` combines the pages with markers:

```
--- Page 1 ---
...text...
--- Page 2 ---
...text...
```

The LLM is told to report the page number from the nearest marker, which is how each extracted
value can point back to its page.

`extract_document_text(file_path)` is the single entry point the workflow calls. It picks PDF or
image handling by file extension and turns every low-level error into one exception type,
`TextExtractionError`, so the workflow only has one thing to catch.

**Interview angle:** *"Why not OCR everything?"* OCR is slower, needs models, and can misread
characters (O vs 0, l vs 1). Selectable text is exact, so use it whenever it exists.

---

## 3. How OCR works (`document_processing/image_ocr.py`)

PaddleOCR runs two neural networks:

1. **Text detection** finds a box around every region of text in the image.
2. **Text recognition** reads the characters inside each box and gives a **confidence score**
   between 0 and 1.

In PaddleOCR 3.x, `engine.predict(image)` returns a list of result objects, each with:

- `rec_texts`: the recognised strings, e.g. `["Patient Name:", "John Smith"]`
- `rec_scores`: one confidence per string
- `rec_boxes`: `[x_min, y_min, x_max, y_max]` for each string

Important details in the code:

- **`get_ocr_engine()`** creates the engine once and reuses it (loading models is slow). It is
  created only when OCR is first needed, so digital PDFs work even if PaddleOCR is not installed.
  If the import or model loading fails, it raises `OCRError` with a readable message.
- **`pil_to_bgr_array()`**: PaddleOCR follows the OpenCV convention of BGR colour order, while PIL
  uses RGB. `rgb[:, :, ::-1]` reverses the last axis to swap the channels.
- **`group_boxes_into_lines()`**: OCR boxes come back without a guaranteed reading order, and
  "Patient Name:      John Smith" may be two boxes. The function sorts boxes by vertical centre,
  puts boxes whose centres are within half a box-height on the same line, sorts each line by `x`,
  and joins it. Result: `"Patient Name: John Smith"`. Without this, the LLM (and certainly the regex
  baseline) would see labels and values on separate lines.
- **Confidence**: `run_ocr` returns the mean of `rec_scores`. If it is below `LOW_OCR_CONFIDENCE`
  (0.80), `missing_fields.check_document_readable()` reports an `"unreadable"` issue, so a human
  checks that document.

---

## 4. How documents are classified (`document_processing/classifier.py`)

`CATEGORY_KEYWORDS` maps each category to weighted keywords. Titles such as "prescription" or
"laboratory report" weigh 3, and ordinary words such as "dosage" weigh 1.

`score_categories(text)` adds up the weights of the keywords found. It uses the regex `\b` word
boundary, so "rx" does not match inside "proxy".

`classify_document(text)`:

- best category = highest score
- **confidence = best score / sum of all scores**
- `needs_confirmation = confidence < 0.60` (`CLASSIFICATION_CONFIDENCE_THRESHOLD`)
- if nothing matches at all → `"unknown"`, the document is set to `needs_category`, and it is not sent to the LLM.

Example: the insurance document in case B mentions "Outpatient **prescription** drugs", so the
prescription category also scores, and the confidence is only 0.67. That is exactly the kind of
ambiguity the confidence score is for.

**Why not use the LLM to classify?** Keywords are deterministic, free, instant and testable, and
admin documents usually state what they are. The obvious next step would be an LLM fallback only
when keyword confidence is low (listed in Future improvements).

---

## 5. How the LLM extracts structured information (`extraction/`)

### The prompt (`prompts.py`)
`build_extraction_prompt(category, document_text)` contains:

1. The document type.
2. **Rules**: extract only what is written, use `null` when absent, copy the exact evidence
   text, report the page, never decide between conflicting values, make no medical judgements,
   return only JSON.
3. The field list, **generated from the Pydantic schema descriptions** (`describe_fields`), so the
   prompt and the schema can never drift apart.
4. An example JSON with every field set to null (`example_output`), showing the exact shape.
5. The document text between `<<<DOCUMENT` and `DOCUMENT>>>` delimiters.

`PROMPT_VERSION = "v1"` is saved with every evaluation run. Change it whenever you edit the prompt.

### The call (`extractor.py`)
`call_gemini(prompt)` uses the Google Gen AI SDK:

```python
client = genai.Client(api_key=...)
client.models.generate_content(
    model=settings.GEMINI_MODEL,
    contents=prompt,
    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
)
```

- `temperature=0` makes the output as repeatable as possible.
- `response_mime_type="application/json"` tells Gemini to return JSON only ("JSON mode").

**Errors are sorted into recoverable or not** (`ExtractionError.recoverable`):

| Error | Recoverable? | Why |
|---|---|---|
| 429 rate limit | yes | waiting and retrying can succeed |
| 5xx server error, network error, empty response | yes | temporary |
| Malformed JSON, schema mismatch | yes | the model may answer correctly next time |
| Missing API key, other 4xx (bad key, unknown model) | **no** | retrying cannot fix it |

### The "extractor" interface
Every extractor has the same signature, `extractor(document_text, category) -> raw JSON string`:

- `extract_with_gemini` (real LLM)
- `extract_with_rules` (regex baseline in `rule_extractor.py`)
- fake functions in the tests

`build_graph(extractor_fn)` receives the function as a parameter. This is **dependency
injection** in its simplest form: the graph does not care where the JSON comes from, so tests run
without an API key.

### The rule-based baseline (`rule_extractor.py`)
It reads lines like `Patient Name: John Smith`, maps the label to a field through `FIELD_LABELS`,
and records the page from the `--- Page N ---` markers. In ML, you always compare against a simple
baseline: if an LLM is not clearly better than regex on your data, that is important to know.

---

## 6. How Pydantic validates the output (`extraction/schemas.py`)

An LLM returns text. Even in JSON mode you can get missing keys, numbers instead of strings, extra
keys, `"N/A"` instead of null, or an answer wrapped in ```` ```json ```` fences.

**Pydantic** turns untrusted data into a checked Python object, or raises a `ValidationError` that
explains exactly what is wrong.

```python
class ExtractedField(BaseModel):
    value: str | None = None
    page: int | None = None
    evidence: str | None = None
```

Every document schema (`MedicalReport`, `Prescription`, `InsuranceInfo`, `LabReport`) is a set of
`ExtractedField`s with `default_factory=ExtractedField`, so a **missing key becomes an empty field**
instead of an error.

`accept_simple_values` is a `@model_validator(mode="before")`. It runs on the raw input *before*
type checking and normalizes the LLM's quirks:

- `"John"` → `{"value": "John"}` (plain value instead of an object)
- `{"value": 42}` → `"42"` (number → string)
- `["fever", "cough"]` → `"fever, cough"` (list → string)
- `"N/A"`, `"unknown"`, `""` → `None` (see `EMPTY_MARKERS`)
- if there is no value, `page` and `evidence` are cleared

`ConfigDict(extra="ignore")` drops keys the LLM invents. A wrong type that cannot be converted
(e.g. `"page": "not a number"`) still raises `ValidationError`, which `parse_extraction_output()`
turns into a recoverable `ExtractionError`, which triggers a retry.

`parse_extraction_output(raw, category)`: strip code fences → `json.loads` → check it is an object →
`schema.model_validate(data)` → `model_dump()` back to a plain dict.

### The anti-hallucination check
`verify_fields_in_text(fields, document_text)` normalizes the value and the document text
(lowercase, collapse spaces) and checks `value in document_text`:

- `"verified"`: found in the document
- `"not_found_in_text"`: **not found**, so it may be misread or invented, and becomes an `invalid_value` issue
- `"missing"`: the value is null

This is cheap, deterministic, and catches the most dangerous LLM failure: a confident, invented value.

---

## 7. How LangGraph coordinates the workflow (`workflow/`)

### The state (`state.py`)
`CaseState` is a `TypedDict`, a type hint describing the keys of one dict that flows through
the graph: `case_id`, `documents`, `issues`, `conflicts`, `completeness`, `summary`, `status`,
`trace`.

### Nodes (`nodes.py`)
A node is a normal function: it receives the state and **returns only the keys it changes**.
LangGraph merges that into the state. Example:

```python
def detect_conflicts_node(state):
    conflicts = detect_conflicts(state["documents"])
    return {"conflicts": conflicts, "trace": add_trace(state, "detect_conflicts", ...)}
```

Nodes copy each document (`dict(original)`) before changing it, and `add_trace` returns a new
list. Never mutating the input avoids confusing bugs.

### The graph (`graph.py`)
`StateGraph(CaseState)`, then `add_node` for each step, `add_edge` for fixed transitions, and
`add_conditional_edges` for decisions:

- **`route_after_text_extraction`**: if no document has new text (everything failed OCR, or we are
  only re-validating), skip classification and extraction and go straight to `detect_missing_fields`.
  Failed documents are then reported as `"unreadable"`.
- **`route_after_validation`**: if any document has status `"retry"`, go back to
  `extract_information`. This is the **retry loop**.

### Retries without infinite loops
`handle_extraction_failure()` in `nodes.py`:

```
attempts < MAX_EXTRACTION_ATTEMPTS and error.recoverable  → status "retry"   (loop again)
otherwise                                                  → status "failed"  (stop)
```

The attempt counter is stored on each document, so the loop always ends. `recursion_limit=60` in
`stream_workflow` is a second safety net.

### Progress and tracing
`stream_workflow()` uses `graph.stream(..., stream_mode="updates")`, which yields
`{node_name: update}` after each node. The UI uses it to show a ✓ per step. Every node also appends
a line to `state["trace"]` ("classify_documents: B_lab_report.pdf -> lab_report (confidence 1.0)"),
and the trace is saved into `audit_history`. That makes it easy to see which node produced which result.

### Why one graph and not "multi-agent"?
The steps are a fixed pipeline with two decisions (skip and retry). One graph is easier to test,
trace and explain. Adding agents would add complexity without a benefit here.

### Human in the loop
`human_review_node` only sets the case status (`failed`, `needs_review` or `processed`). The review
itself happens in the UI. After any human change, `case_runner.rerun_case()` runs the same graph
again. Processing nodes skip documents that are already `"extracted"`, so only validation re-runs,
except for a document whose category the human changed: `db.update_document_category()` resets it to
`"text_extracted"` so it is classified (kept as the human's choice) and re-extracted.

---

## 8. How missing information is detected (`validation/missing_fields.py`, `completeness.py`)

The project distinguishes **four kinds of problems**:

| Issue type | Meaning | Where |
|---|---|---|
| `missing_document` | a required document type was not received / not processed | `completeness.py` |
| `missing_field` | a required field is null in an uploaded document | `missing_fields.py` |
| `unreadable` / `invalid_value` | the file failed, OCR confidence is low, a date cannot be parsed, or a value is not in the text | `missing_fields.py` |
| `conflict` | documents disagree | `conflict_detection.py` |

Required fields come from `settings.REQUIRED_FIELDS`. A **tuple means "at least one of"**:
`("policy_number", "member_id")` is satisfied by either one.

All checks use **effective values** (`utils/doc_helpers.get_field_value`): a human correction wins
over the extracted value. That is why correcting a field makes its issue disappear.

`check_completeness()` compares the processed categories with `settings.REQUIRED_DOCUMENTS`
(`True` = required, `False` = optional). A document that was uploaded but failed is listed under
`documents_failed` and does **not** satisfy the requirement, because its information is not usable.

These requirements are demo configuration, not real insurance rules. Change them in one place.

---

## 9. How cross-document conflicts are detected (`validation/conflict_detection.py`)

Steps for one field:

1. `collect_values()`: take the value from every processed document that has one (nulls are
   ignored, since a missing value is not a conflict).
2. **Normalize** each value with a field-specific function from `utils/normalize.py`:
   - names: `normalize_name("Dr. Priya  Sharma")` → `"priya sharma"` (lowercase, letters only, titles removed)
   - IDs: `normalize_id("POL-123 45")` → `"pol12345"` (no spaces, dashes or case)
   - dates: `normalize_date("5 March 1980")` → `"1980-03-05"`
3. If more than one **distinct normalized value** remains, it is a conflict.

Which fields are compared:

- `patient_name`, `patient_id`, `date_of_birth` across **all** documents
- `physician_name` between medical reports and prescriptions
- `medication_name` across prescriptions
- `dosage` across prescriptions **for the same medication** (`find_dosage_conflicts`)

For names, `difflib.SequenceMatcher(...).ratio()` measures how similar they are. "john smith" vs
"jonathan smith" scores 0.83, so the explanation says *"similar but not identical: could be a
nickname, typo or a different person"*, which is more useful than "different".

The system **never chooses the correct value**. A conflict has `review_status = "open"` until a
human marks it `"resolved"`. `conflict_id` (field + sorted normalized values) is stable, so
`keep_previous_review_status()` keeps resolved conflicts resolved when the graph re-runs.

**Why plain Python instead of asking the LLM "do these documents conflict?"** Python comparisons are
deterministic, explainable, free, and can be unit-tested. The LLM's job is only to read; deciding
consistency is done by rules.

---

## 10. How SQLite stores information (`database/db.py`)

```
cases (1) ──< documents (many) ── (1) extracted_information
cases (1) ──< validation_issues (many)
cases (1) ──< audit_history (many)
```

- **cases**: one row per case: status, review status, completeness and summary as JSON.
- **documents**: one row per file: category, confidence, status, error, OCR confidence, text, pages.
  `case_id` is a foreign key to `cases`.
- **extracted_information**: one row per document. **`extracted_json` is the original model
  output and is never edited. `corrected_json` holds only the fields a human changed.** Keeping them
  separate means you can always answer "what did the model say vs. what did the human change?", and
  that comparison is also useful training or evaluation data later.
- **validation_issues**: all issues and conflicts for a case, recomputed on every run
  (`replace_issues`), with `review_status` for conflicts.
- **audit_history**: every workflow step and every human action, with a timestamp.

Practical details:

- `connect()` is a context manager: it commits on success, rolls back on error, and **always closes**
  the connection (an open SQLite connection locks the file on Windows).
- Every query uses `?` placeholders, i.e. **parameterized SQL**, so user input is never pasted into
  the SQL string. The test `test_sql_values_are_parameterized` stores `x'); DROP TABLE cases; --` as a label
  and reads it back unchanged.
- `row_factory = sqlite3.Row` lets you write `row["case_id"]` instead of `row[0]`.
- JSON columns keep the schema simple: nested data (extracted fields) is stored as text.

---

## 11. How the evaluation metrics are calculated (`evaluation/`)

### The dataset
`ground_truth/dataset.json` lists, for each sample document, its true category and the true value
of every field (`null` if the document does not contain it). Case-level expectations list the
missing fields and conflicting fields a perfect system should report.

### Field-level outcomes (`metrics.compare_fields`)
For each field:

| Prediction | Ground truth | Counted as |
|---|---|---|
| correct value | value | **TP** |
| null | value | **FN** (missed) |
| wrong value | value | **FP and FN** (said something false *and* missed the truth) |
| a value | null | **FP** (invented) |
| null | null | correct, no TP/FP/FN |

```
precision = TP / (TP + FP)   when the system gives a value, how often is it right?
recall    = TP / (TP + FN)   of the values that exist, how many did it get?
F1        = 2·P·R / (P + R)  balance of the two
accuracy  = fields where prediction == truth (null == null counts) / all fields
```

**Worked example:** 10 true values; the model gets 7 right, returns 1 wrong value and 2 nulls, and
invents 1 value for a field that should be null.
TP = 7, FP = 1 (wrong) + 1 (invented) = 2, FN = 1 (wrong) + 2 (nulls) = 3.
Precision = 7/9 = 0.78, recall = 7/10 = 0.70, F1 = 0.74.

**Which matters more here?** For prior authorization paperwork, an invented member ID (an FP) is
worse than a blank (an FN), because a human notices the blank. So watch **precision** closely, and
the `not_found_in_text` check exists to protect it.

**Matching values** (`utils/normalize.values_match`): dates are compared as dates, IDs without
punctuation, and names without titles. For long free-text fields (symptoms, history), an exact match is
unfair, because the LLM may copy a few extra words. So a **word-overlap F1 ≥ 0.8** counts as a match (`token_f1`).

### Set-based metrics
Missing-information detection and conflict detection compare sets, e.g.
predicted `{(case_b, B_prescription.pdf, dosage)}` vs. expected. The same P/R/F1 formulas apply.

### What else is recorded
Classification accuracy, latency per case and per extraction call, OCR/text failures, LLM
failures, retries, model name, prompt version, dataset version, a timestamp, per-field metrics,
and **the full list of wrong fields**. Aggregates can hide problems, and the error list shows you
*which* field on *which* document failed and what the model said.

### Regression tracking (`compare_runs.py`)
Compare two saved runs: any headline metric that drops by more than the threshold is flagged, the
per-field F1 changes are listed, and **errors that are new in the latest run** are printed. The exit code is 1
on regression, so it can gate a prompt or model change.

### Honest limitations of this evaluation
Nine synthetic documents with clean layouts can show that the pipeline works and catch regressions.
They cannot tell you real-world accuracy. Never quote these numbers as "the model is X% accurate".

---

## 12. File and function reference

| File | Key functions | Purpose |
|---|---|---|
| `config/settings.py` | constants | all configuration in one place, read from `.env` |
| `utils/file_utils.py` | `validate_upload`, `save_upload`, `safe_filename` | reject wrong/empty/corrupted files, save uploads safely |
| `utils/normalize.py` | `normalize_name/id/date`, `parse_date`, `values_match`, `token_f1` | make values comparable |
| `utils/doc_helpers.py` | `get_field_value`, `compute_corrections` | effective values (corrections win), diff of human edits |
| `utils/summary.py` | `build_case_summary`, `readiness_status` | the final JSON summary, built by code not by the LLM |
| `document_processing/pdf_extractor.py` | `extract_document_text`, `extract_pdf_text`, `join_pages` | text per page with OCR fallback |
| `document_processing/image_ocr.py` | `get_ocr_engine`, `run_ocr`, `group_boxes_into_lines` | PaddleOCR wrapper |
| `document_processing/classifier.py` | `classify_document`, `score_categories` | category + confidence |
| `extraction/schemas.py` | `ExtractedField`, 4 document models, `SCHEMA_BY_CATEGORY` | output contract |
| `extraction/prompts.py` | `build_extraction_prompt`, `PROMPT_VERSION` | the prompt |
| `extraction/extractor.py` | `call_gemini`, `parse_extraction_output`, `verify_fields_in_text`, `get_extractor` | LLM call and validation |
| `extraction/rule_extractor.py` | `extract_with_rules` | baseline |
| `workflow/nodes.py` | one `*_node` per step, two `route_*` functions | the steps |
| `workflow/graph.py` | `build_graph`, `stream_workflow`, `run_workflow` | wiring and running |
| `workflow/case_runner.py` | `create_case_with_files`, `process_documents`, `rerun_case` | used by the UI, testable without it |
| `validation/*.py` | `find_missing_fields`, `detect_conflicts`, `check_completeness` | rules |
| `database/db.py` | `init_db`, `save_workflow_result`, `load_case`, `save_corrections`, ... | storage |
| `evaluation/*.py` | `evaluate`, `compare_fields`, `set_metrics`, `compare` | measurement |
| `app.py` | one function per page | UI only, no business logic |

---

## 13. Practice interview questions

1. **Walk me through what happens when a scanned PDF is uploaded.** (Sections 1–3, 7.)
2. **How do you stop the LLM from making up values?** Prompt rules (null if absent, copy evidence),
   temperature 0, JSON mode, Pydantic validation, the `verify_fields_in_text` check, and a human
   review of anything flagged.
3. **Why Pydantic if Gemini already returns JSON?** JSON mode guarantees syntax, not meaning: keys,
   types and "N/A" values still vary. Pydantic gives a typed contract and a clear error that triggers a retry.
4. **Why are conflicts detected in Python and not by the LLM?** Deterministic, testable, free,
   explainable. The LLM reads, and the rules decide.
5. **How do retries work, and how do you avoid infinite loops?** Recoverable vs. non-recoverable
   errors, a per-document attempt counter, a conditional edge, and the recursion limit.
6. **Precision or recall: which matters more here, and why?** (Section 11.)
7. **Your dataset is 9 documents. What would you do with real data?** Collect and label a few
   hundred real (de-identified) documents, stratify by type and source (fax vs. digital), read the
   errors by category, add failing examples to the eval set, and track per-field metrics across prompt versions.
8. **How would you compare two Gemini models?** Run `evaluate` with each `GEMINI_MODEL`, compare F1,
   precision, latency and failures with `compare_runs`, look at the new errors, and add cost per document.
9. **What happens if OCR confidence is low?** The document is still processed, but an `unreadable`
   issue tells the reviewer to check it, and the case status becomes `needs_review`.
10. **How are human corrections stored without losing the original?** `extracted_json` vs.
    `corrected_json`, the audit trail, and effective values.
11. **What would you improve first?** A bigger labelled dataset; then lists of tests and medications;
    then fuzzy evidence matching with highlighted source boxes.

---

## 14. Debugging tips

- **See what the workflow did:** print `state["trace"]`, or open *Case Analysis → Audit history*.
- **See exactly what the LLM returned:** `document["raw_output"]` (stored in `extracted_information.raw_output`).
- **Run the pipeline on one file from Python:**
  ```python
  from workflow.graph import run_workflow
  from extraction.rule_extractor import extract_with_rules
  state = run_workflow("debug", [{"filename": "x.pdf", "file_path": "sample_documents/case_b/B_prescription.pdf"}], extract_with_rules)
  print(state["documents"][0]["extracted"])
  ```
- **Run one test file:** `python -m pytest tests/test_validation.py -q`
- **Start from a clean database:** delete `data/cases.db`. It is recreated on the next start.
