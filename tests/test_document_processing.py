"""Tests for file validation, PDF text extraction, OCR integration and classification."""

import io

import pymupdf
import pytest
from PIL import Image

from document_processing import image_ocr
from document_processing.classifier import classify_document
from document_processing.image_ocr import OCRError, group_boxes_into_lines
from document_processing.pdf_extractor import (
    TextExtractionError,
    average_ocr_confidence,
    extract_document_text,
    join_pages,
)
from utils.file_utils import safe_filename, validate_upload


# ---------------------------------------------------------------- file validation
def make_png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_valid_pdf_and_image_are_accepted(samples_dir):
    pdf_bytes = (samples_dir / "case_b" / "B_lab_report.pdf").read_bytes()
    assert validate_upload("report.pdf", pdf_bytes) == (True, "")
    assert validate_upload("scan.PNG", make_png_bytes()) == (True, "")


@pytest.mark.parametrize("filename", ["notes.docx", "data.txt", "archive.zip", "noextension"])
def test_unsupported_types_are_rejected(filename):
    ok, message = validate_upload(filename, b"some bytes")
    assert not ok
    assert "unsupported file type" in message


def test_empty_and_corrupted_files_are_rejected():
    assert validate_upload("empty.pdf", b"")[0] is False
    ok, message = validate_upload("broken.pdf", b"this is not a pdf")
    assert not ok and "corrupted" in message
    ok, message = validate_upload("broken.jpg", b"\xff\xd8 not really a jpeg")
    assert not ok and "corrupted" in message


def test_safe_filename_removes_unsafe_characters():
    assert safe_filename("../my report (final)?.pdf") == "my_report__final__.pdf"


# ---------------------------------------------------------------- PDF extraction
def test_digital_pdf_uses_pdf_text(samples_dir):
    pages = extract_document_text(samples_dir / "case_b" / "B_prescription.pdf")
    assert len(pages) == 1
    assert pages[0]["method"] == "pdf_text"
    assert pages[0]["ocr_confidence"] is None
    assert "Semaglutide" in pages[0]["text"]


def test_scanned_pdf_falls_back_to_ocr(samples_dir, fake_ocr):
    pages = extract_document_text(samples_dir / "case_a" / "A_insurance_card.pdf")
    assert pages[0]["method"] == "ocr"
    assert pages[0]["ocr_confidence"] == 0.95
    assert "Patient Name: Test Person" in pages[0]["text"]
    assert fake_ocr.calls == 1


def test_multi_page_pdf_keeps_page_numbers(tmp_path):
    pdf = pymupdf.open()
    for number in (1, 2):
        page = pdf.new_page()
        page.insert_text((60, 72), f"This is page number {number} with enough text to skip OCR.", fontsize=11)
    path = tmp_path / "two_pages.pdf"
    pdf.save(str(path))
    pdf.close()

    pages = extract_document_text(path)
    assert [p["page"] for p in pages] == [1, 2]
    joined = join_pages(pages)
    assert "--- Page 1 ---" in joined and "--- Page 2 ---" in joined


def test_corrupted_pdf_raises_readable_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf at all")
    with pytest.raises(TextExtractionError):
        extract_document_text(path)


def test_average_ocr_confidence():
    pages = [{"ocr_confidence": 0.9}, {"ocr_confidence": None}, {"ocr_confidence": 0.7}]
    assert average_ocr_confidence(pages) == 0.8
    assert average_ocr_confidence([{"ocr_confidence": None}]) is None


# ---------------------------------------------------------------- OCR
def test_image_ocr_with_fake_engine(samples_dir, fake_ocr):
    pages = extract_document_text(samples_dir / "case_a" / "A_lab_report.png")
    assert pages == [{
        "page": 1,
        "text": "LABORATORY REPORT\nPatient Name: Test Person\nTest Name: HbA1c\nResult: 6.1 %",
        "method": "ocr",
        "ocr_confidence": 0.95,
    }]


def test_ocr_boxes_on_same_line_are_joined_left_to_right():
    texts = ["John Smith", "Patient Name:", "Policy Number:", "POL-1"]
    scores = [0.9, 0.9, 0.9, 0.9]
    boxes = [[300, 10, 450, 40], [10, 12, 200, 42], [10, 60, 200, 90], [300, 61, 400, 91]]
    assert group_boxes_into_lines(texts, scores, boxes) == ["Patient Name: John Smith", "Policy Number: POL-1"]


def test_ocr_engine_failure_becomes_text_extraction_error(samples_dir, monkeypatch):
    def broken_engine():
        raise OCRError("models not downloaded")

    monkeypatch.setattr(image_ocr, "get_ocr_engine", broken_engine)
    with pytest.raises(TextExtractionError, match="models not downloaded"):
        extract_document_text(samples_dir / "case_a" / "A_lab_report.png")


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("filename, expected", [
    ("case_a/A_medical_report.pdf", "medical_report"),
    ("case_a/A_prescription.pdf", "prescription"),
    ("case_b/B_medical_report.pdf", "medical_report"),
    ("case_b/B_prescription.pdf", "prescription"),
    ("case_b/B_insurance.pdf", "insurance"),
    ("case_b/B_lab_report.pdf", "lab_report"),
])
def test_classifier_on_digital_samples(samples_dir, filename, expected):
    text = extract_document_text(samples_dir / filename)[0]["text"]
    assert classify_document(text)["category"] == expected


def test_classifier_unknown_text_needs_confirmation():
    result = classify_document("Hello, this is a shopping list: apples, bread.")
    assert result["category"] == "unknown"
    assert result["needs_confirmation"] is True


def test_classifier_ambiguous_text_has_low_confidence():
    # Mentions both an insurance policy and a prescription equally.
    result = classify_document("Insurance policy number 123. Prescription for the patient.")
    assert result["confidence"] < 0.6
    assert result["needs_confirmation"] is True
