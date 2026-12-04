"""
Generates the SYNTHETIC sample documents used for demos and evaluation.

ALL PEOPLE, IDS, POLICIES AND RESULTS BELOW ARE FICTIONAL.
They are not real patient records.

Run from the project root:
    python sample_documents/generate_samples.py

Creates:
  case_a/  a clean, complete case (Ananya Rao)
           - medical report and prescription: digital PDFs (selectable text)
           - insurance card: SCANNED PDF (image only -> needs OCR)
           - lab report: PNG image (needs OCR)
  case_b/  a case with deliberate problems (John Smith)
           - medical report: no patient ID, symptoms written as a sentence
           - prescription: dosage missing (missing required field)
           - insurance: name "Jonathan Smith" (conflicting patient name)
           - lab report: digital PDF
  case_c/  one deliberately low-quality, blurry JPG of a lab report
"""

import io
import random
from pathlib import Path

import pymupdf  # PyMuPDF
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT_DIR = Path(__file__).resolve().parent
FOOTER = "SYNTHETIC SAMPLE - FICTIONAL DATA - NOT A REAL PATIENT RECORD"

DOCUMENTS = {
    "case_a/A_medical_report.pdf": [
        "CITY CARE MULTISPECIALITY CLINIC",
        "MEDICAL REPORT",
        "",
        "Patient Name: Ananya Rao",
        "Patient ID: PT-10045",
        "Date of Birth: 14/02/1985",
        "Report Date: 10/09/2026",
        "",
        "Symptoms: Joint pain, morning stiffness, swelling in both wrists",
        "Medical History: Hypertension since 2018",
        "Diagnosis: Rheumatoid arthritis",
        "Previous Treatments: Methotrexate 15 mg weekly for 6 months",
        "",
        "Clinical findings: Symmetric synovitis of both wrists. Inadequate response",
        "to conventional therapy documented over two follow-up visits.",
        "",
        "Physician: Dr. Vikram Nair",
    ],
    "case_a/A_prescription.pdf": [
        "CITY CARE MULTISPECIALITY CLINIC",
        "PRESCRIPTION (Rx)",
        "",
        "Patient Name: Ananya Rao",
        "Patient ID: PT-10045",
        "Prescription Date: 12/09/2026",
        "",
        "Medication: Adalimumab",
        "Dosage: 40 mg",
        "Frequency: Every 2 weeks",
        "Duration: 6 months",
        "Refills: 2",
        "",
        "Physician: Dr. Vikram Nair",
    ],
    "case_a/A_insurance_card.pdf": [  # rendered as a scanned (image-only) PDF
        "SUNRISE HEALTH ASSURANCE - INSURANCE CARD",
        "",
        "Member Name: Ananya Rao",
        "Patient ID: PT-10045",
        "Date of Birth: 14/02/1985",
        "Insurance Provider: Sunrise Health Assurance",
        "Policy Number: SHA-2291-7730",
        "Member ID: MBR-558201",
        "Coverage: Specialty drugs, 80% after deductible",
        "Policy Start Date: 01/01/2026",
        "Policy End Date: 31/12/2026",
    ],
    "case_a/A_lab_report.png": [  # rendered as an image
        "LAKESIDE DIAGNOSTICS LAB",
        "LABORATORY REPORT",
        "",
        "Patient Name: Ananya Rao",
        "Patient ID: PT-10045",
        "Test Name: C-Reactive Protein",
        "Result: 18.4 mg/L",
        "Reference Range: 0.0 - 5.0 mg/L",
        "Test Date: 08/09/2026",
        "Laboratory: Lakeside Diagnostics Lab",
    ],
    "case_b/B_medical_report.pdf": [
        "GREENFIELD FAMILY HEALTH CENTRE",
        "MEDICAL REPORT",
        "",
        "Patient Name: John Smith",
        "Date of Birth: 03/07/1972",
        "Report Date: 02/10/2026",
        "",
        "History of present illness: Mr. Smith presents with increased thirst,",
        "frequent urination and fatigue over the past three months.",
        "",
        "Medical History: Obesity, hyperlipidaemia",
        "Previous Treatments: Metformin 1000 mg twice daily for 12 months",
        "Diagnosis: Type 2 diabetes mellitus with poor glycaemic control",
        "",
        "Physician: Dr. Meera Kapoor",
    ],
    "case_b/B_prescription.pdf": [
        "GREENFIELD FAMILY HEALTH CENTRE",
        "PRESCRIPTION (Rx)",
        "",
        "Patient Name: John Smith",
        "Patient ID: PT-20871",
        "Prescription Date: 03/10/2026",
        "",
        "Medication: Semaglutide",
        "Frequency: Once weekly",
        "Duration: 3 months",
        "",
        "Physician: Dr. Meera Kapoor",
    ],
    "case_b/B_insurance.pdf": [
        "NORTHSTAR MUTUAL INSURANCE",
        "INSURANCE COVERAGE DETAILS",
        "",
        "Member Name: Jonathan Smith",
        "Patient ID: PT-20871",
        "Date of Birth: 03/07/1972",
        "Insurance Provider: Northstar Mutual Insurance",
        "Policy Number: NMI-4471-0098",
        "Member ID: NM-993310",
        "Coverage: Outpatient prescription drugs, prior authorization required",
        "Policy Start Date: 01/04/2026",
        "Policy End Date: 31/03/2027",
    ],
    "case_b/B_lab_report.pdf": [
        "METRO PATH LABORATORIES",
        "LABORATORY REPORT",
        "",
        "Patient Name: John Smith",
        "Patient ID: PT-20871",
        "Specimen: Whole blood",
        "Test Name: HbA1c",
        "Result: 8.9 %",
        "Reference Range: 4.0 - 5.6 %",
        "Test Date: 28/09/2026",
        "Laboratory: Metro Path Laboratories",
    ],
    "case_c/C_lab_report_low_quality.jpg": [  # deliberately blurry and noisy
        "METRO PATH LABORATORIES",
        "LABORATORY REPORT",
        "Patient Name: John Smith",
        "Patient ID: PT-20871",
        "Test Name: Serum Creatinine",
        "Result: 1.1 mg/dL",
        "Reference Range: 0.7 - 1.3 mg/dL",
        "Test Date: 28/09/2026",
        "Laboratory: Metro Path Laboratories",
    ],
}


def load_font(size):
    """Use a TrueType font if one is available, else Pillow's built-in font."""
    for name in ("DejaVuSans.ttf", "arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_text_image(lines, width=1240, font_size=30):
    """Draw lines of text on a white A4-ish image."""
    line_height = int(font_size * 1.6)
    height = max(900, 120 + line_height * (len(lines) + 3))
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = load_font(font_size)
    y = 80
    for line in lines:
        draw.text((80, y), line, fill="black", font=font)
        y += line_height
    draw.text((80, height - 70), FOOTER, fill="gray", font=load_font(18))
    return image


def write_digital_pdf(path, lines):
    pdf = pymupdf.open()
    page = pdf.new_page()  # A4-ish default size
    y = 72
    for line in lines:
        page.insert_text((60, y), line, fontsize=11)
        y += 18
    page.insert_text((60, 800), FOOTER, fontsize=8, color=(0.4, 0.4, 0.4))
    pdf.save(str(path))
    pdf.close()


def write_scanned_pdf(path, lines):
    """A PDF whose page is only a picture - there is no selectable text."""
    image = draw_text_image(lines).rotate(0.6, fillcolor="white")  # slight tilt like a scan
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)  # JPEG keeps the file small
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(page.rect, stream=buffer.getvalue())
    pdf.save(str(path), deflate=True)
    pdf.close()


def write_low_quality_image(path, lines):
    random.seed(7)  # same noise every time
    image = draw_text_image(lines, font_size=26)
    image = image.resize((image.width // 3, image.height // 3))  # low resolution
    image = image.filter(ImageFilter.GaussianBlur(1.2))
    pixels = image.load()
    for _ in range(image.width * image.height // 12):  # salt-and-pepper noise
        x, y = random.randrange(image.width), random.randrange(image.height)
        pixels[x, y] = (random.randint(90, 255),) * 3
    image.save(path, quality=35)


def main():
    for relative_path, lines in DOCUMENTS.items():
        path = OUTPUT_DIR / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if "low_quality" in path.name:
            write_low_quality_image(path, lines)
        elif path.name == "A_insurance_card.pdf":
            write_scanned_pdf(path, lines)
        elif path.suffix == ".pdf":
            write_digital_pdf(path, lines)
        else:
            draw_text_image(lines).save(path)
        print("created", path.relative_to(OUTPUT_DIR))


if __name__ == "__main__":
    main()
