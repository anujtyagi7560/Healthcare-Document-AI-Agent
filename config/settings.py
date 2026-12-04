"""
Central configuration for the project.

Everything that you might want to change without touching the logic lives here:
- API key and model name (read from environment variables / .env file)
- Which documents a case requires
- Which fields each document type requires
- Thresholds for OCR and classification

NOTE: The required documents and required fields below are rules defined
for THIS demo project. They are NOT universal insurance requirements.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file in the project root (if it exists).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

EXTRACTOR_BACKEND = os.getenv("EXTRACTOR_BACKEND", "groq")

# How many times we retry a failed LLM extraction for one document.
MAX_EXTRACTION_ATTEMPTS = int(os.getenv("MAX_EXTRACTION_ATTEMPTS", "3"))

# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_MB = 20

DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "cases.db")))

# ---------------------------------------------------------------------------
# Text extraction / OCR
# ---------------------------------------------------------------------------
# If a PDF page has fewer than this many characters of selectable text,
# we treat it as scanned and run OCR on it instead.
MIN_TEXT_CHARS_PER_PAGE = 30

# Resolution used when turning a PDF page into an image for OCR.
OCR_RENDER_DPI = 200

# Average OCR confidence below this is reported as "low quality / possibly unreadable".
LOW_OCR_CONFIDENCE = 0.80

# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
DOCUMENT_CATEGORIES = [
    "medical_report",
    "prescription",
    "insurance",
    "lab_report",
]

CATEGORY_LABELS = {
    "medical_report": "Medical Report",
    "prescription": "Doctor Prescription",
    "insurance": "Insurance Information",
    "lab_report": "Laboratory Report",
    "unknown": "Unknown",
}

# If the classifier's confidence is below this, the UI asks a human to confirm.
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.60

# ---------------------------------------------------------------------------
# Case completeness rules (demo configuration - change freely)
# True = required, False = optional
# ---------------------------------------------------------------------------
REQUIRED_DOCUMENTS = {
    "medical_report": True,
    "prescription": True,
    "insurance": True,
    "lab_report": False,
}

# ---------------------------------------------------------------------------
# Required fields per document type (demo configuration)
# A tuple means "at least ONE of these fields must be present".
# ---------------------------------------------------------------------------
REQUIRED_FIELDS = {
    "medical_report": ["patient_name", "diagnosis", "physician_name"],
    "prescription": ["patient_name", "medication_name", "dosage", "physician_name"],
    "insurance": ["patient_name", "insurance_provider", ("policy_number", "member_id")],
    "lab_report": ["patient_name", "test_name", "test_result"],
}
