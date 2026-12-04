"""
LLM extraction with Google Gemini, plus parsing and validation of the result.

The flow for one document:
  1. build_extraction_prompt()  -> prompt text
  2. call_gemini()              -> raw text from the model (should be JSON)
  3. parse_extraction_output()  -> Pydantic-validated dict
  4. verify_fields_in_text()    -> mark each value "verified" if it really
                                   appears in the document text

Every "extractor" in this project is a function with the same signature:
    extractor(document_text, category) -> raw JSON string
That makes it easy to swap the real Gemini extractor for the rule-based
baseline or for a fake one in tests.
"""

import json
import re

from pydantic import ValidationError

from config import settings
from extraction.prompts import build_extraction_prompt
from extraction.schemas import SCHEMA_BY_CATEGORY
from utils.normalize import normalize_text


class ExtractionError(Exception):
    """
    Raised when extraction fails.
    recoverable=True means trying again might work (e.g. rate limit, bad JSON).
    """

    def __init__(self, message, recoverable=True):
        super().__init__(message)
        self.recoverable = recoverable


# ---------------------------------------------------------------------------
# Calling Groq
# ---------------------------------------------------------------------------

_groq_client = None


def get_groq_client():
    global _groq_client

    if not settings.GROQ_API_KEY:
        raise ExtractionError(
            "GROQ_API_KEY is not set. Add it to your .env file.",
            recoverable=False
        )

    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=settings.GROQ_API_KEY)

    return _groq_client


def call_groq(prompt):
    """Send the prompt to Groq and return the response text."""

    client = get_groq_client()

    try:
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            response_format={"type": "json_object"}
        )

    except Exception as error:
        status_code = getattr(error, "status_code", None)

        recoverable = (
            status_code is None or
            status_code == 429 or
            status_code >= 500
        )

        raise ExtractionError(
            f"Groq request failed: {error}",
            recoverable=recoverable
        ) from error

    result = response.choices[0].message.content

    if not result:
        raise ExtractionError(
            "Groq returned an empty response.",
            recoverable=True
        )

    return result


def extract_with_groq(document_text, category):
    """The real Groq extractor."""

    prompt = build_extraction_prompt(category, document_text)

    return call_groq(prompt)
# ---------------------------------------------------------------------------
# Parsing and validating the model output
# ---------------------------------------------------------------------------
def strip_code_fences(text):
    """Models sometimes wrap JSON in ```json ... ``` - remove that."""
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return match.group(1) if match else text


def parse_extraction_output(raw_output, category):
    """
    Turn the raw model output into a validated dict:
        {"patient_name": {"value": ..., "page": ..., "evidence": ...}, ...}
    Raises ExtractionError (recoverable) if the JSON is broken or invalid.
    """
    try:
        data = json.loads(strip_code_fences(raw_output))
    except (json.JSONDecodeError, TypeError) as error:
        raise ExtractionError(f"Model did not return valid JSON: {error}", recoverable=True) from error

    if not isinstance(data, dict):
        raise ExtractionError("Model returned JSON that is not an object.", recoverable=True)

    schema = SCHEMA_BY_CATEGORY[category]
    try:
        validated = schema.model_validate(data)
    except ValidationError as error:
        raise ExtractionError(f"Model output does not match the schema: {error}", recoverable=True) from error

    return validated.model_dump()


def verify_fields_in_text(fields, document_text):
    """
    A simple anti-hallucination check.
    For each non-null value, check that it really appears in the document text.

    Adds a "status" to each field:
        "verified"          value found in the text
        "not_found_in_text" value NOT found -> may be invented; needs human review
        "missing"           value is null
    """
    normalized_document = normalize_text(document_text) or ""
    checked = {}
    for name, field in fields.items():
        field = dict(field)
        value = normalize_text(field.get("value"))
        if value is None:
            field["status"] = "missing"
        elif value in normalized_document:
            field["status"] = "verified"
        else:
            field["status"] = "not_found_in_text"
        checked[name] = field
    return checked


def get_extractor(backend=None):
    """Return the extractor function for 'groq' or 'rules'."""

    backend = backend or settings.EXTRACTOR_BACKEND

    if backend == "groq":
        return extract_with_groq

    if backend == "rules":
        from extraction.rule_extractor import extract_with_rules
        return extract_with_rules

    raise ValueError(f"Unknown extractor backend: {backend}")