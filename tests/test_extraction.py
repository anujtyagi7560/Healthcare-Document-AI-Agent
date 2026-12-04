"""Tests for Pydantic validation, output parsing, the rule baseline and the (mocked) Gemini call."""

import json
from types import SimpleNamespace

import pytest

from config import settings
from extraction import extractor
from extraction.extractor import ExtractionError, parse_extraction_output, verify_fields_in_text
from extraction.prompts import build_extraction_prompt
from extraction.rule_extractor import extract_with_rules
from extraction.schemas import ExtractedField, Prescription


# ---------------------------------------------------------------- Pydantic schemas
def test_extracted_field_accepts_plain_values_and_cleans_empty_markers():
    assert ExtractedField.model_validate("John").value == "John"
    assert ExtractedField.model_validate({"value": 42}).value == "42"
    assert ExtractedField.model_validate({"value": "N/A", "page": 1, "evidence": "x"}).model_dump() == \
        {"value": None, "page": None, "evidence": None}
    assert ExtractedField.model_validate(None).value is None


def test_missing_keys_default_to_null_and_extra_keys_are_ignored():
    model = Prescription.model_validate({"medication_name": {"value": "Drug A"}, "invented_field": "x"})
    dumped = model.model_dump()
    assert dumped["medication_name"]["value"] == "Drug A"
    assert dumped["dosage"]["value"] is None
    assert "invented_field" not in dumped


# ---------------------------------------------------------------- parsing model output
def test_parse_valid_output_with_code_fences():
    raw = '```json\n{"patient_name": {"value": "Ananya Rao", "page": 1, "evidence": "Patient Name: Ananya Rao"}}\n```'
    fields = parse_extraction_output(raw, "lab_report")
    assert fields["patient_name"]["value"] == "Ananya Rao"
    assert fields["test_name"]["value"] is None


@pytest.mark.parametrize("raw", ["not json at all", "{broken", "[1, 2, 3]", ""])
def test_malformed_output_raises_recoverable_error(raw):
    with pytest.raises(ExtractionError) as error:
        parse_extraction_output(raw, "insurance")
    assert error.value.recoverable is True


def test_wrong_type_raises_recoverable_error():
    with pytest.raises(ExtractionError):
        parse_extraction_output('{"patient_name": {"value": "x", "page": "not a number"}}', "insurance")


def test_verify_fields_flags_values_not_in_text():
    fields = {
        "patient_name": {"value": "John Smith", "page": 1, "evidence": None},
        "dosage": {"value": "500 mg", "page": 1, "evidence": None},  # not in the text -> invented?
        "duration": {"value": None, "page": None, "evidence": None},
    }
    checked = verify_fields_in_text(fields, "Patient Name: JOHN  SMITH\nMedication: Drug A")
    assert checked["patient_name"]["status"] == "verified"
    assert checked["dosage"]["status"] == "not_found_in_text"
    assert checked["duration"]["status"] == "missing"


# ---------------------------------------------------------------- prompt
def test_prompt_contains_fields_rules_and_document():
    prompt = build_extraction_prompt("prescription", "--- Page 1 ---\nMedication: Drug A")
    assert '"medication_name"' in prompt and '"dosage"' in prompt
    assert "Never guess" in prompt
    assert "Medication: Drug A" in prompt


# ---------------------------------------------------------------- rule baseline
def test_rule_extractor_reads_label_value_lines():
    text = "--- Page 1 ---\nPatient Name: John Smith\nMedication: Semaglutide\n--- Page 2 ---\nFrequency: Once weekly"
    fields = parse_extraction_output(extract_with_rules(text, "prescription"), "prescription")
    assert fields["patient_name"]["value"] == "John Smith"
    assert fields["frequency"] == {"value": "Once weekly", "page": 2, "evidence": "Frequency: Once weekly"}
    assert fields["dosage"]["value"] is None


# ---------------------------------------------------------------- Gemini (mocked - no network)
class FakeModels:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def use_fake_gemini(monkeypatch, models):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "_gemini_client", SimpleNamespace(models=models))


def test_gemini_call_returns_text_and_uses_json_mode(monkeypatch):
    response = json.dumps({"medication_name": {"value": "Drug A", "page": 1, "evidence": "Medication: Drug A"}})
    models = FakeModels(text=response)
    use_fake_gemini(monkeypatch, models)

    raw = extractor.extract_with_gemini("--- Page 1 ---\nMedication: Drug A", "prescription")
    assert parse_extraction_output(raw, "prescription")["medication_name"]["value"] == "Drug A"
    call = models.calls[0]
    assert call["model"] == settings.GEMINI_MODEL
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].temperature == 0


def test_missing_api_key_is_not_recoverable(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    with pytest.raises(ExtractionError) as error:
        extractor.extract_with_gemini("text", "insurance")
    assert error.value.recoverable is False


def test_rate_limit_is_recoverable_but_bad_request_is_not(monkeypatch):
    from google.genai import errors

    use_fake_gemini(monkeypatch, FakeModels(error=errors.ClientError(429, {"error": {"message": "rate limit"}})))
    with pytest.raises(ExtractionError) as error:
        extractor.call_gemini("prompt")
    assert error.value.recoverable is True

    use_fake_gemini(monkeypatch, FakeModels(error=errors.ClientError(400, {"error": {"message": "bad key"}})))
    with pytest.raises(ExtractionError) as error:
        extractor.call_gemini("prompt")
    assert error.value.recoverable is False


def test_empty_gemini_response_is_recoverable(monkeypatch):
    use_fake_gemini(monkeypatch, FakeModels(text=""))
    with pytest.raises(ExtractionError) as error:
        extractor.call_gemini("prompt")
    assert error.value.recoverable is True
