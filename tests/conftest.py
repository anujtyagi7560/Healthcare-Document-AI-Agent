"""
Shared test fixtures.

No test calls the real Gemini API or downloads OCR models:
  - fake_ocr replaces the PaddleOCR engine with a fake that returns fixed text
  - LLM responses are fake functions that return fixed JSON
  - the database and uploads go to a temporary folder
"""

import json
from pathlib import Path

import pytest

from config import settings
from document_processing import image_ocr

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


class FakeOCREngine:
    """Mimics PaddleOCR 3.x: predict() returns a list of dict-like results."""

    def __init__(self, lines, score=0.95):
        self.lines = lines
        self.score = score
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        boxes = [[10, 40 * i, 400, 40 * i + 30] for i in range(len(self.lines))]
        return [{"rec_texts": list(self.lines), "rec_scores": [self.score] * len(self.lines), "rec_boxes": boxes}]


@pytest.fixture
def samples_dir():
    return SAMPLES_DIR


@pytest.fixture
def fake_ocr(monkeypatch):
    """Install a fake OCR engine. Returns a function to set the text it 'reads'."""
    engine = FakeOCREngine(["LABORATORY REPORT", "Patient Name: Test Person", "Test Name: HbA1c", "Result: 6.1 %"])
    monkeypatch.setattr(image_ocr, "get_ocr_engine", lambda: engine)
    return engine


@pytest.fixture
def temp_storage(tmp_path, monkeypatch):
    """Point the database and uploads at a temporary folder and create the tables."""
    from database import db

    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    db.init_db()
    return tmp_path


def fake_llm_response(category, values):
    """Build the JSON an LLM would return, from a simple {field: value} dict."""
    from extraction.schemas import get_field_names

    data = {}
    for field in get_field_names(category):
        value = values.get(field)
        data[field] = {"value": value, "page": 1 if value else None, "evidence": value}
    return json.dumps(data)
