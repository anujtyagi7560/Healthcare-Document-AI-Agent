"""
Upload validation and saving.

We only accept PDF, JPG, JPEG and PNG. We also check that the file is not
empty, not too large, and can actually be opened (not corrupted).
"""

import io
import re
from pathlib import Path

import pymupdf  # PyMuPDF
from PIL import Image

from config import settings


def validate_upload(filename, file_bytes):
    """
    Check one uploaded file.
    Returns (True, "") if the file is OK, otherwise (False, "reason").
    """
    extension = Path(filename).suffix.lower()

    if extension not in settings.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(settings.ALLOWED_EXTENSIONS))
        return False, f"'{filename}': unsupported file type '{extension or 'none'}'. Allowed types: {allowed}."

    if not file_bytes:
        return False, f"'{filename}': the file is empty."

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        return False, f"'{filename}': file is {size_mb:.1f} MB, the limit is {settings.MAX_FILE_SIZE_MB} MB."

    if extension == ".pdf":
        return _check_pdf_opens(filename, file_bytes)
    return _check_image_opens(filename, file_bytes)


def _check_pdf_opens(filename, file_bytes):
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
            if pdf.needs_pass:
                return False, f"'{filename}': the PDF is password-protected."
            if pdf.page_count == 0:
                return False, f"'{filename}': the PDF has no pages."
    except Exception:
        return False, f"'{filename}': the PDF is corrupted or cannot be opened."
    return True, ""


def _check_image_opens(filename, file_bytes):
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            image.verify()  # raises if the file is broken
    except Exception:
        return False, f"'{filename}': the image is corrupted or cannot be opened."
    return True, ""


def safe_filename(filename):
    """Remove characters that are unsafe in file paths (works on Windows too)."""
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def save_upload(case_id, filename, file_bytes):
    """Save an uploaded file under data/uploads/<case_id>/ and return its path."""
    case_folder = settings.UPLOAD_DIR / case_id
    case_folder.mkdir(parents=True, exist_ok=True)
    file_path = case_folder / safe_filename(filename)
    file_path.write_bytes(file_bytes)
    return file_path
