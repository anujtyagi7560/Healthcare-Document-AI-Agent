"""
OCR (Optical Character Recognition) with PaddleOCR.

How PaddleOCR works, in short:
  1. A DETECTION model finds boxes around every piece of text in the image.
  2. A RECOGNITION model reads the characters inside each box and returns
     the text plus a confidence score between 0 and 1.

PaddleOCR returns boxes in no guaranteed reading order, and one printed line
like "Patient Name:      John Smith" may come back as two boxes. So after OCR
we group boxes that sit at the same height into lines and sort them
left-to-right. That gives text that reads like the original document.

This file targets PaddleOCR 3.x (the `.predict()` API).
The first run downloads the OCR models (needs internet once).
"""

import numpy as np
from PIL import Image


class OCRError(Exception):
    """Raised when OCR cannot run or the image cannot be read."""


# The OCR engine is slow to create (it loads neural network models), so we
# create it once and reuse it. It is only created the first time OCR is needed,
# which means digital PDFs work even if PaddleOCR is not installed.
_ocr_engine = None


def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise OCRError(
                "PaddleOCR is not installed. Install 'paddlepaddle' and 'paddleocr' to read scanned documents."
            ) from error
        try:
            # We switch off the optional document orientation / unwarping models
            # to keep OCR fast; our documents are upright scans or photos.
            _ocr_engine = PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        except Exception as error:
            raise OCRError(f"Could not start PaddleOCR (models may not be downloaded): {error}") from error
    return _ocr_engine


def pil_to_bgr_array(image):
    """PaddleOCR expects a numpy array in BGR colour order (the OpenCV convention)."""
    rgb = np.array(image.convert("RGB"))
    return rgb[:, :, ::-1].copy()


def group_boxes_into_lines(texts, scores, boxes):
    """
    Turn OCR boxes into reading-order lines.

    texts:  ["Patient Name:", "John Smith", ...]
    scores: [0.98, 0.95, ...]
    boxes:  [[x_min, y_min, x_max, y_max], ...]

    Two boxes are on the same line if their vertical centres are closer than
    half the box height.
    """
    items = []
    for text, score, box in zip(texts, scores, boxes):
        x_min, y_min, x_max, y_max = [float(v) for v in box]
        items.append({
            "text": text,
            "score": float(score),
            "x": x_min,
            "y_center": (y_min + y_max) / 2,
            "height": max(y_max - y_min, 1.0),
        })

    items.sort(key=lambda item: item["y_center"])

    lines = []
    for item in items:
        if lines:
            last_line = lines[-1]
            same_line = abs(item["y_center"] - last_line[0]["y_center"]) < last_line[0]["height"] / 2
            if same_line:
                last_line.append(item)
                continue
        lines.append([item])

    return [" ".join(i["text"] for i in sorted(line, key=lambda i: i["x"])) for line in lines]


def run_ocr(image):
    """
    Run OCR on a PIL image.

    Returns:
        {"text": "...", "confidence": 0.93 or None, "line_count": 12}
    """
    engine = get_ocr_engine()
    try:
        results = engine.predict(pil_to_bgr_array(image))
    except Exception as error:
        raise OCRError(f"OCR failed: {error}") from error

    texts, scores, boxes = [], [], []
    for result in results:
        texts.extend(result.get("rec_texts", []))
        scores.extend(result.get("rec_scores", []))
        boxes.extend(result.get("rec_boxes", []))

    if boxes is not None and len(boxes) == len(texts):
        lines = group_boxes_into_lines(texts, scores, boxes)
    else:
        lines = list(texts)  # fall back to PaddleOCR's own order

    confidence = round(float(np.mean(scores)), 3) if len(scores) else None
    return {"text": "\n".join(lines), "confidence": confidence, "line_count": len(lines)}


def extract_image_text(file_path):
    """
    OCR one image file (JPG/JPEG/PNG).
    Returns a list with one "page" dict so it looks the same as PDF output.
    """
    try:
        with Image.open(file_path) as image:
            image.load()
            ocr_result = run_ocr(image)
    except OCRError:
        raise
    except Exception as error:
        raise OCRError(f"Could not open image '{file_path}': {error}") from error

    return [{
        "page": 1,
        "text": ocr_result["text"],
        "method": "ocr",
        "ocr_confidence": ocr_result["confidence"],
    }]
