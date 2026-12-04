"""
Text extraction for PDFs and images.

Strategy for PDFs, page by page:
  1. Ask PyMuPDF for the page's selectable text (fast and exact).
  2. If the page has almost no text, it is probably a scanned image.
     Render the page to an image and run OCR on it instead.

Each page keeps its page number so extracted fields can point back to
where they came from.
"""

from pathlib import Path

import pymupdf  # PyMuPDF
from PIL import Image

from config import settings
from document_processing.image_ocr import OCRError, extract_image_text, run_ocr


class TextExtractionError(Exception):
    """Raised when a document cannot be read at all."""


def render_page_to_image(page, dpi=settings.OCR_RENDER_DPI):
    """Turn one PDF page into a PIL image so it can be OCR'd."""
    pixmap = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def extract_pdf_text(file_path):
    """
    Extract text from every page of a PDF.

    Returns a list of page dicts:
        {"page": 1, "text": "...", "method": "pdf_text" or "ocr", "ocr_confidence": float or None}
    """
    try:
        pdf = pymupdf.open(file_path)
    except Exception as error:
        raise TextExtractionError(f"Cannot open PDF: {error}") from error

    pages = []
    with pdf:
        if pdf.needs_pass:
            raise TextExtractionError("PDF is password-protected.")
        if pdf.page_count == 0:
            raise TextExtractionError("PDF has no pages.")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if len(text) >= settings.MIN_TEXT_CHARS_PER_PAGE:
                pages.append({"page": page_number, "text": text, "method": "pdf_text", "ocr_confidence": None})
                continue

            # Not enough selectable text -> treat the page as a scan.
            ocr_result = run_ocr(render_page_to_image(page))
            pages.append({
                "page": page_number,
                "text": ocr_result["text"],
                "method": "ocr",
                "ocr_confidence": ocr_result["confidence"],
            })
    return pages


def extract_document_text(file_path):
    """
    Entry point used by the workflow: pick the right extractor by file type.
    Raises TextExtractionError with a readable message on failure.
    """
    extension = Path(file_path).suffix.lower()
    try:
        if extension == ".pdf":
            return extract_pdf_text(file_path)
        if extension in (".jpg", ".jpeg", ".png"):
            return extract_image_text(file_path)
    except OCRError as error:
        raise TextExtractionError(str(error)) from error
    raise TextExtractionError(f"Unsupported file type: {extension}")


def join_pages(pages):
    """
    Combine pages into one string with page markers, e.g.
        --- Page 1 ---
        ...text...
    The markers let the LLM report which page a value came from.
    """
    return "\n\n".join(f"--- Page {p['page']} ---\n{p['text']}" for p in pages)


def average_ocr_confidence(pages):
    """Average OCR confidence over OCR'd pages, or None if no page needed OCR."""
    scores = [p["ocr_confidence"] for p in pages if p.get("ocr_confidence") is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 3)
